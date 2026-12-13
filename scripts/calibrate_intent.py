"""
Measures how similar DEV questions are to each conflict's example_questions
(corpus/known_issues.json) and suggests INTENT_SIMILARITY in src/verifier.py.

Run from the project root:  python scripts/calibrate_intent.py
Never add the sealed holdout questions (tests/data/holdout_questions.json) here.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chunker import load_and_parse_all_corpus  # noqa: E402
from src.retriever import ClauseRetriever  # noqa: E402
from src.verifier import ClauseVerifier  # noqa: E402

# Questions that ask for the reporting deadline, worded differently from the examples
POSITIVE = [
    "What's the reporting deadline?",
    "How quickly must I notify you when my income changes?",
    "I moved house in January 2026, how long did I have to tell you?",
    "I moved house on 10 April 2026, how long do I have to tell you?",
    "How many days to report a change?",
    "Is there a contradiction between 10 days and 30 days for reporting changes?",
]
# Reporting-related questions that do NOT ask for the deadline
NEGATIVE = [
    "Can I change my address online?",
    "What sanctions apply if I fail to report a change?",
    "How do I tell the Department my address changed?",
    "Can a report be made by telephone?",
    "What happens if I do not respond to a request for information?",
]


def main():
    retriever = ClauseRetriever(load_and_parse_all_corpus(os.path.join(ROOT, "corpus")))
    verifier = ClauseVerifier(retriever=retriever)
    with open(os.path.join(ROOT, "tests", "data", "scope_questions.json"), encoding="utf-8") as f:
        general = json.load(f)["in_scope"]
    conflict = verifier.conflicts[0]

    rows = [(True, q) for q in POSITIVE] + [(False, q) for q in NEGATIVE + general]
    scored = sorted(((verifier.intent_similarity(q, conflict), pos, q) for pos, q in rows), reverse=True)
    for sim, pos, q in scored[:25]:
        print(f"{'DEADLINE' if pos else '        '} {sim:.3f}  {q}")
    lowest_pos = min(s for s, p, _ in scored if p)
    highest_neg = max(s for s, p, _ in scored if not p)
    print(f"\nLowest deadline question {lowest_pos:.3f}, highest other question {highest_neg:.3f}")
    print(f"Suggested INTENT_SIMILARITY: {(lowest_pos + highest_neg) / 2:.2f}"
          + ("" if lowest_pos > highest_neg else "  (the groups overlap: the term lists must cover the rest)"))


if __name__ == "__main__":
    main()
