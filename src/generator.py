import re
from typing import Dict, Any, List, Optional, Set

from src.llm_client import LLMClient
from src import messages
from src.dates import format_long


# Maximum number of retrieved chunks forwarded to the LLM as context
# (clauses the verifier marks as required are added on top of this).
MAX_CONTEXT_CHUNKS: int = 3

# Numbers, money and percentages: "$1,225", "14", "15%", "0.5"
_NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def extract_figures(text: str) -> Set[str]:
    """Normalised figures in text: '$1,225' -> '1225', '15%' -> '15'."""
    figures = set()
    for raw in _NUMBER_RE.findall(text):
        norm = raw.strip("$%").replace(",", "")
        if norm.endswith(".0"):
            norm = norm[:-2]
        if norm:
            figures.add(norm)
    return figures


def find_ungrounded_figures(answer: str, source: str) -> List[str]:
    """Figures in the answer that appear nowhere in the source text."""
    return sorted(extract_figures(answer) - extract_figures(source))


class GroundedAnswerGenerator:
    """
    Stage 3 Decision & Answer Generation Engine.

    - Sends the top MAX_CONTEXT_CHUNKS clauses, plus any clauses the verifier
      marks as required (e.g. the amendment that resolves a conflict).
    - Cites exactly the clauses that were sent to the LLM.
    - Checks every figure in the LLM's answer against those clauses; retries
      once, then refuses with REFUSE_UNGROUNDED.
    - Labels offline output as EXTRACTIVE_FALLBACK, never as ANSWER.
    """

    SYSTEM_INSTRUCTION = (
        "You are an expert policy assistant answering questions about the Calder County "
        "Policy Manual using ONLY the retrieved clauses provided.\n"
        "1. Give a brief, plain-language answer in 1-3 sentences.\n"
        "2. Do NOT include clause numbers (§x.y.z) in the answer — they are listed separately.\n"
        "3. If a specific claim date is given, apply ONLY the rules in effect for that date. "
        "An amendment clause replaces the base clause it amends from the amendment's effective date.\n"
        "4. Only state figures (amounts, days, percentages) exactly as they appear in the clauses. "
        "Do not calculate new figures, invent facts or extrapolate beyond the retrieved text."
    )

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, query: str, verification: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns:
        {
            "query": str,
            "decision": "ANSWER" | "EXTRACTIVE_FALLBACK" | "REFUSE_CONTRADICTION"
                        | "REFUSE_DANGLING" | "REFUSE_OUT_OF_SCOPE"
                        | "REFUSE_AMBIGUOUS" | "REFUSE_UNGROUNDED",
            "claim_date": str or None,
            "answer_text": str,
            "citations": List[str],
            "citation_scores": Dict[str, float],
            "routing": str,
            "reasons": List[str]
        }
        """
        status = verification.get("status")
        claim_date = verification.get("claim_date")
        reasons = list(verification.get("reasons", []))

        def refuse(decision, default_text, default_routing, chunks=None):
            return self._refuse(
                query, claim_date,
                decision=decision,
                answer_text=verification.get("message") or default_text,
                routing=verification.get("routing") or default_routing,
                chunks=chunks,
                reasons=reasons,
            )

        if status == "ambiguous":
            return refuse("REFUSE_AMBIGUOUS", messages.REFUSAL_AMBIGUOUS, messages.ROUTE_SENIOR_SUPERVISOR)
        if status == "contradiction":
            return refuse("REFUSE_CONTRADICTION", messages.REFUSAL_CONTRADICTION,
                          messages.ROUTE_APPEALS, verification.get("conflicting_chunks", []))
        if status == "dangling_reference":
            return refuse("REFUSE_DANGLING", messages.REFUSAL_DANGLING,
                          messages.ROUTE_DANGLING, verification.get("supporting_chunks", []))
        if status == "out_of_scope":
            return refuse("REFUSE_OUT_OF_SCOPE", messages.REFUSAL_OUT_OF_SCOPE, messages.ROUTE_OUT_OF_SCOPE)

        # --- Grounded Answer Generation ---
        selected = self._select_context(
            verification.get("required_chunks", []),
            verification.get("supporting_chunks", []),
            claim_date,
            verification.get("amending_chunks", []),
        )
        if not selected:
            return self._refuse(
                query, claim_date,
                decision="REFUSE_OUT_OF_SCOPE",
                answer_text=messages.REFUSAL_NO_CLAUSES,
                routing=messages.ROUTE_SENIOR_SUPERVISOR,
                reasons=reasons,
            )

        citations, citation_scores = self._build_citations(selected)
        prompt = self._build_prompt(query, selected, claim_date, verification.get("resolution_note"))

        answer = self.llm_client.generate_answer(prompt, self.SYSTEM_INSTRUCTION)
        base = {
            "query": query,
            "claim_date": claim_date,
            "citations": citations,
            "citation_scores": citation_scores,
            "reasons": reasons,
        }

        if getattr(self.llm_client, "last_used_fallback", False):
            return {
                **base,
                "decision": "EXTRACTIVE_FALLBACK",
                "answer_text": f"{messages.FALLBACK_NOTICE}\n\n{answer}",
                "routing": messages.ROUTE_FALLBACK,
            }

        # Grounding check: every figure in the answer must appear in the prompt
        ungrounded = find_ungrounded_figures(answer, prompt)
        if ungrounded:
            reasons.append(f"first answer used figures not in the clauses: {ungrounded}")
            retry_prompt = (
                f"{prompt}\n\nYour previous answer used figures that do not appear in the "
                f"clauses above ({', '.join(ungrounded)}). Answer again using only figures "
                "that appear in the clauses, exactly as written."
            )
            answer = self.llm_client.generate_answer(retry_prompt, self.SYSTEM_INSTRUCTION)
            ungrounded = (
                [] if self.llm_client.last_used_fallback
                else find_ungrounded_figures(answer, prompt)
            )
            if self.llm_client.last_used_fallback or ungrounded:
                reasons.append(
                    "retry failed" if self.llm_client.last_used_fallback
                    else f"retry still used figures not in the clauses: {ungrounded}"
                )
                return {
                    **base,
                    "decision": "REFUSE_UNGROUNDED",
                    "answer_text": messages.REFUSAL_UNGROUNDED.format(
                        figures=", ".join(ungrounded) or "model unavailable on retry"
                    ),
                    "routing": messages.ROUTE_UNGROUNDED,
                }
            reasons.append("retry passed the grounding check")

        return {
            **base,
            "decision": "ANSWER",
            "answer_text": answer,
            "routing": verification.get("routing") or messages.ROUTE_STANDARD,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _select_context(
        required: List[Dict[str, Any]],
        supporting: List[Dict[str, Any]],
        claim_date: Optional[str],
        amending: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Required clauses first, then the top MAX_CONTEXT_CHUNKS retrieved ones,
        then related versions: with no claim date, the other version of each
        amended clause, so the LLM can state the rule before and after.
        Versions are distinct entries (deduplicated by version_id).
        """
        selected: List[Dict[str, Any]] = []
        seen = set()
        for chunk in list(required) + list(supporting[:MAX_CONTEXT_CHUNKS]) + list(amending or []):
            key = chunk.get("version_id") or chunk.get("clause_id")
            if key not in seen:
                selected.append(chunk)
                seen.add(key)
        return selected

    @staticmethod
    def _build_prompt(
        query: str,
        selected: List[Dict[str, Any]],
        claim_date: Optional[str],
        resolution_note: Optional[str],
    ) -> str:
        if claim_date:
            date_instruction = f"Applicable Claim Date: {claim_date}"
        else:
            amend_dates = sorted(
                {c["valid_from"] for c in selected if c.get("valid_from")}
                | {c["valid_to"] for c in selected if c.get("valid_to")}
            )
            if amend_dates:
                when = format_long(amend_dates[0])
                date_instruction = (
                    "Applicable Claim Date: Unspecified "
                    f"(state the rule before {when} and the rule from {when} if they differ)"
                )
            else:
                date_instruction = "Applicable Claim Date: Unspecified"

        context = "\n\n".join(
            f"• {c.get('display_id') or '§' + c.get('clause_id', '')} ({c.get('heading', '')}):\n{c.get('text', '')}"
            for c in selected
        )
        note = f"\nAuthoritative note: {resolution_note}\n" if resolution_note else ""
        return (
            f"User Question: {query}\n"
            f"{date_instruction}\n{note}\n"
            f"Retrieved Policy Context (in relevance order):\n{context}\n\n"
            "Provide a clear, grounded answer to the question based on the policy clauses above."
        )

    @staticmethod
    def _build_citations(chunks: List[Dict[str, Any]]):
        citations = [c.get("display_id", f"§{c.get('clause_id')}") for c in chunks]
        scores = {
            c.get("display_id", f"§{c.get('clause_id')}"): round(
                c.get("cosine_similarity", c.get("score", 0.0)), 4
            )
            for c in chunks
        }
        return citations, scores

    @staticmethod
    def _refuse(
        query: str,
        claim_date: Optional[str],
        *,
        decision: str,
        answer_text: str,
        routing: str,
        chunks: Optional[List[Dict[str, Any]]] = None,
        reasons: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        citations, citation_scores = (
            GroundedAnswerGenerator._build_citations(chunks) if chunks else ([], {})
        )
        return {
            "query": query,
            "decision": decision,
            "claim_date": claim_date,
            "answer_text": answer_text,
            "citations": citations,
            "citation_scores": citation_scores,
            "routing": routing,
            "reasons": reasons or [],
        }
