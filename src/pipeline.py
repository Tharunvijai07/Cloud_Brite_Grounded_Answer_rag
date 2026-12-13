"""
pipeline.py — runs one question through retrieval, verification and generation.

Used by the CLI (src/main.py) and the tests, so both exercise the same steps.
"""
from typing import Any, Dict, Tuple

from src.dates import DateLike, as_date, extract_date_from_query
from src.generator import MAX_CONTEXT_CHUNKS, GroundedAnswerGenerator
from src.retriever import ClauseRetriever
from src.verifier import ClauseVerifier


def build_verifier(retriever: ClauseRetriever) -> ClauseVerifier:
    """A verifier that can match conflicts by meaning, using the retriever's model."""
    return ClauseVerifier(retriever=retriever)


def answer_query(
    query: str,
    retriever: ClauseRetriever,
    verifier: ClauseVerifier,
    generator: GroundedAnswerGenerator,
    claim_date: DateLike = None,
    top_k: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Returns (result, verification). claim_date may be a date, an ISO string
    or None; with None, a full date or month + year in the question is used.
    """
    # A date written in the question is when something happened (e.g. "my hours
    # were cut on 5 May 2026"); --date is the claim date. Retrieval uses the
    # claim date when given, otherwise the date in the question.
    event = extract_date_from_query(query)
    target = as_date(claim_date) if claim_date is not None else event

    candidates = retriever.retrieve(query, top_k=top_k, claim_date=target) if query.strip() else []
    verification = verifier.verify(
        query, candidates, claim_date=target,
        content_overlap=retriever.content_overlap(query),
        event_date=event,
    )

    # Clauses the verifier needs in the context, such as the amendment that
    # resolves a conflict, even when they did not rank in the top results.
    required_ids = verification.get("required_clause_ids")
    if required_ids:
        verification["required_chunks"] = retriever.get_by_ids(required_ids, target)

    # Other in-force versions of the clauses being sent (with no date, the
    # amended text goes with the old) and amendment paragraphs about them.
    if verification.get("status") == "supported":
        top_ids = [c["clause_id"] for c in verification.get("supporting_chunks", [])[:MAX_CONTEXT_CHUNKS]]
        verification["amending_chunks"] = retriever.related_versions(top_ids, target)

    return generator.generate(query, verification), verification
