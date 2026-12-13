import json
import os
import re
from typing import List, Dict, Any, Optional

from src import messages
from src.dates import DateLike, as_date, extract_date_from_query, format_long, to_iso


# Out-of-scope thresholds on the cosine similarity (bge-small-en-v1.5) of the
# best clause. A question is refused when it scores below MIN_RELEVANCE_SCORE,
# or when none of its content words appears in the corpus and it scores below
# NO_OVERLAP_MIN_SCORE (everyday words like "benefit" or "jail" are not in the
# manual, so the word check alone refused real questions). Calibrated with
# scripts/calibrate_scope.py on 102 dev questions: 97% correct. The margin is
# thin (about 0.01 around 0.65); re-run the script if the model or corpus changes.
MIN_RELEVANCE_SCORE: float = 0.60
NO_OVERLAP_MIN_SCORE: float = 0.65

# Conflicts fire by keyword only when one of their clauses ranks this high or better
CONFLICT_TOP_N: int = 3

# ...or by meaning: cosine similarity between the question and the conflict's
# example_questions (corpus/known_issues.json). Calibrated with
# scripts/calibrate_intent.py on dev questions: deadline questions scored
# >= 0.869, other questions <= 0.822. Re-run it if the model or examples change.
INTENT_SIMILARITY: float = 0.85
# ...or by both: the term lists match and the similarity is at least this,
# even when the conflicting clause did not rank in the top N.
INTENT_SIMILARITY_WITH_TERMS: float = 0.70

DEFAULT_KNOWN_ISSUES = os.path.join(
    os.path.dirname(__file__), "..", "corpus", "known_issues.json"
)


def _matches_any(text: str, terms: List[str]) -> bool:
    """True when any term starts a word in text ("report" matches "reporting")."""
    return any(re.search(r"(?<!\w)" + re.escape(t.lower()), text) for t in terms)


class ClauseVerifier:
    """
    Stage 2 Verification & Policy Refusal Engine.

    Checks, in order:
    1. Empty or ambiguous questions (missing facts)
    2. Out of scope: best clause below MIN_RELEVANCE_SCORE, or no content
       word of the question appears in the corpus
    3. Dangling cross-references listed in corpus/known_issues.json
    4. Conflicts listed in corpus/known_issues.json, which fire only when the
       question is about the conflicting rule and the date is before the fix

    Every result carries "reasons", a list explaining the decision.
    """

    AMBIGUOUS_PATTERNS = [
        r"^does my family qualify( for assistance)?\??$",
        r"^can i get help\??$",
        r"^am i eligible\??$",
    ]

    def __init__(self, known_issues_path: Optional[str] = None, retriever=None):
        """
        retriever (optional): a ClauseRetriever. With it, conflicts are also
        detected by meaning (example_questions) and their clauses are fetched
        even when they rank low. Without it, only the term lists are used.
        """
        self.retriever = retriever
        path = known_issues_path or DEFAULT_KNOWN_ISSUES
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                issues = json.load(f)
        else:
            issues = {}
        self.conflicts: List[Dict[str, Any]] = issues.get("conflicts", [])
        self.dangling: List[Dict[str, Any]] = issues.get("dangling_references", [])
        self._examples = {}
        if retriever is not None:
            for conflict in self.conflicts:
                if conflict.get("example_questions"):
                    self._examples[conflict["id"]] = retriever.embed(conflict["example_questions"])

    def intent_similarity(self, query: str, conflict: Dict[str, Any]) -> float:
        """Best cosine similarity between the query and the conflict's example questions."""
        examples = self._examples.get(conflict["id"])
        if examples is None or not query.strip():
            return 0.0
        return float((examples @ self.retriever.embed([query])[0]).max())

    def verify(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        claim_date: DateLike = None,
        content_overlap: Optional[int] = None,
        event_date: DateLike = None,
    ) -> Dict[str, Any]:
        """
        Returns:
        {
            "status": "supported" | "contradiction" | "dangling_reference"
                      | "out_of_scope" | "ambiguous",
            "claim_date": ISO str or None,
            "supporting_chunks" / "conflicting_chunks": [...],
            "routing": str,
            "message": str (refusals),
            "reasons": [str, ...],
            "required_clause_ids": [...] (supported answers that need specific clauses),
            "resolution_note": str (when an amendment resolves a conflict)
        }
        content_overlap: number of the question's content words found in the
        corpus (ClauseRetriever.content_overlap). None skips that check.
        event_date: the date the change happened, when the question states one
        (used by conflicts whose fix depends on it, e.g. Amendment §5.2).
        """
        event = as_date(event_date)
        target = as_date(claim_date) if claim_date is not None else extract_date_from_query(query)
        target_iso = to_iso(target)
        query_lower = query.lower().strip()

        def result(status: str, reasons: List[str], **extra) -> Dict[str, Any]:
            out = {"status": status, "claim_date": target_iso, "supporting_chunks": [], "reasons": reasons}
            out.update(extra)
            return out

        # 0. Empty or ambiguous question
        if not query_lower:
            return result(
                "out_of_scope", ["empty question"],
                routing=messages.ROUTE_OUT_OF_SCOPE, message=messages.REFUSAL_NO_CLAUSES,
            )
        for pattern in self.AMBIGUOUS_PATTERNS:
            if re.search(pattern, query_lower):
                return result(
                    "ambiguous", [f"matches ambiguous pattern {pattern!r}"],
                    routing=messages.ROUTE_SENIOR_SUPERVISOR,
                )

        # 1. Out of scope
        if not candidates:
            return result("out_of_scope", ["no clauses retrieved"], routing=messages.ROUTE_OUT_OF_SCOPE)
        top = candidates[0]
        relevance = top.get("cosine_similarity", top.get("score", 0.0))
        if relevance < MIN_RELEVANCE_SCORE:
            return result(
                "out_of_scope",
                [f"best clause §{top.get('clause_id')} relevance {relevance:.3f} < {MIN_RELEVANCE_SCORE}"],
                routing=messages.ROUTE_OUT_OF_SCOPE,
            )
        if content_overlap == 0 and relevance < NO_OVERLAP_MIN_SCORE:
            return result(
                "out_of_scope",
                [f"no content word of the question appears in the corpus and relevance {relevance:.3f} < {NO_OVERLAP_MIN_SCORE}"],
                routing=messages.ROUTE_OUT_OF_SCOPE,
            )

        candidate_ids = [c.get("clause_id", "") for c in candidates]

        # 2. Dangling cross-references
        for gap in self.dangling:
            if gap["clause"] in candidate_ids and _matches_any(query_lower, gap["topic_terms"]):
                return result(
                    "dangling_reference",
                    [f"{gap['id']}: §{gap['clause']} retrieved and question matches its topic"],
                    supporting_chunks=[c for c in candidates if c.get("clause_id") == gap["clause"]],
                    routing=gap.get("routing", messages.ROUTE_DANGLING),
                    message=messages.REFUSAL_DANGLING_TEMPLATE.format(detail=gap["message"]),
                )

        # 3. Known conflicts: by keyword (clause in top N + intent and topic
        #    terms) or by meaning (similar to the conflict's example questions)
        top_ids = set(candidate_ids[:CONFLICT_TOP_N])
        for conflict in self.conflicts:
            hit = top_ids & set(conflict["clauses"])
            terms = _matches_any(query_lower, conflict["intent_terms"]) \
                and _matches_any(query_lower, conflict["topic_terms"])
            similarity = self.intent_similarity(query, conflict)
            if not ((terms and hit) or similarity >= INTENT_SIMILARITY
                    or (terms and similarity >= INTENT_SIMILARITY_WITH_TERMS)):
                continue
            reason = (
                f"{conflict['id']}: question is about {conflict['topic']} ("
                + ("terms matched, " if terms else "")
                + (f"§{', §'.join(sorted(hit))} in top {CONFLICT_TOP_N}, " if hit else "")
                + f"similarity {similarity:.2f} to example questions)"
            )

            decision, date_reason = self._conflict_decision(conflict, target, as_date(claim_date), event)
            if decision == "contradiction":
                return result(
                    "contradiction", [reason, date_reason],
                    conflicting_chunks=self._conflicting_chunks(conflict, candidates),
                    routing=conflict.get("routing", messages.ROUTE_APPEALS),
                    message=self._contradiction_message(conflict, target, event),
                )
            return result(
                "supported", [reason, date_reason],
                supporting_chunks=candidates,
                routing=f"Determined in accordance with {conflict['resolved_by']}.",
                required_clause_ids=conflict.get("resolution_clause_ids", []),
                resolution_note=conflict.get(
                    "resolution_note" if decision == "resolved" else "conditional_note", ""
                ),
            )

        # 4. Supported
        return result(
            "supported", [f"best clause §{top.get('clause_id')} relevance {relevance:.3f}"],
            supporting_chunks=candidates, routing=messages.ROUTE_STANDARD,
        )

    @staticmethod
    def _conflict_decision(conflict, target, claim, event):
        """
        Returns ("contradiction" | "resolved" | "conditional", reason).

        resolved_basis "claim": the fix applies when the claim date is on or
        after resolved_from. resolved_basis "event" (Amendment §5.2): it
        applies when the change happened on or after resolved_from, whatever
        the claim date. A claim date before the fix implies an earlier change;
        a later claim date with no change date gives a conditional answer.
        """
        fix = as_date(conflict.get("resolved_from"))
        if fix is None:
            return "contradiction", "no fix recorded"
        if conflict.get("resolved_basis") == "event":
            if event is not None:
                return (("resolved", f"change on {event} is on or after {fix}") if event >= fix
                        else ("contradiction", f"change on {event} is before {fix} (§5.2)"))
            if claim is not None and claim < fix:
                return "contradiction", f"claim date {claim} is before {fix}, so the change was too"
            if claim is not None:
                return "conditional", f"claim date {claim} is after {fix} but the change date is unknown"
            return "contradiction", "no claim or change date given"
        if target is not None and target >= fix:
            return "resolved", f"claim date {target} is on or after {fix}"
        return "contradiction", "claim date unknown" if target is None else f"claim date {target} is before {fix}"

    def _conflicting_chunks(self, conflict, candidates):
        """The conflicting (pre-fix) text, fetched if it did not rank in the candidates."""
        chunks = [c for c in candidates
                  if c.get("clause_id") in conflict["clauses"] and c.get("doc_type") != "amended"]
        if not chunks and self.retriever is not None:
            chunks = [c for c in self.retriever.get_by_ids(conflict["clauses"])
                      if c.get("doc_type") != "amended"]
        return chunks

    @staticmethod
    def _contradiction_message(conflict: Dict[str, Any], target, event=None) -> str:
        lines = [f"• §{cid} says {text}." for cid, text in conflict.get("statements", {}).items()]
        detail = (
            f"The policy manual contains an unresolved internal conflict about {conflict['topic']}:\n"
            + "\n".join(lines)
        )
        resolved_from = conflict.get("resolved_from")
        if resolved_from:
            when = format_long(resolved_from)
            detail += (
                f"\n\n{conflict['resolved_by']} resolves this from {when}. "
                + (f"The change occurred before {when}, so the conflict still applies. "
                   if event is not None else
                   "No date was given, so the applicable rule cannot be chosen. "
                   if target is None else
                   f"The claim date is before {when}, so the conflict still applies. ")
                + "This query cannot be answered without administrative direction."
            )
        return messages.REFUSAL_CONTRADICTION_TEMPLATE.format(detail=detail)
