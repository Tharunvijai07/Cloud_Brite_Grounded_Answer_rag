"""
Measures retrieval scores on the labelled DEV questions in
tests/data/scope_questions.json and suggests the two scope thresholds in
src/verifier.py:

    refuse when  cosine < MIN_RELEVANCE_SCORE
             or  (no content word shared with the corpus  and  cosine < NO_OVERLAP_MIN_SCORE)

Run from the project root:  python scripts/calibrate_scope.py
Re-run it after changing the embedding model or the corpus. Never add the
sealed holdout questions (tests/data/holdout_questions.json) here.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chunker import load_and_parse_all_corpus  # noqa: E402
from src.retriever import ClauseRetriever  # noqa: E402


def main():
    with open(os.path.join(ROOT, "tests", "data", "scope_questions.json"), encoding="utf-8") as f:
        data = json.load(f)
    retriever = ClauseRetriever(load_and_parse_all_corpus(os.path.join(ROOT, "corpus")))

    rows = []
    for label, positive in (("in_scope", True), ("near_miss", True), ("dev_in_scope", True),
                            ("out_of_scope", False), ("dev_out_of_scope", False)):
        for q in data.get(label, []):
            top = retriever.retrieve(q, top_k=1)[0]
            rows.append((positive, top["cosine_similarity"], retriever.content_overlap(q), q))

    print(f"{'in?':<4} {'cosine':>6} {'words':>5}  question")
    for positive, cos, ov, q in sorted(rows, key=lambda r: r[1]):
        print(f"{'yes' if positive else 'no':<4} {cos:6.3f} {ov:5d}  {q}")

    def accuracy(low, no_overlap):
        correct = 0
        for positive, cos, ov, _ in rows:
            answered = cos >= low and not (ov == 0 and cos < no_overlap)
            correct += answered == positive
        return correct / len(rows)

    grid = [x / 100 for x in range(40, 80)]
    best = max(((accuracy(lo, hi), -abs(hi - lo), lo, hi) for lo in grid for hi in grid if hi >= lo))
    acc, _, lo, hi = best
    print(f"\nBest: MIN_RELEVANCE_SCORE={lo:.2f}  NO_OVERLAP_MIN_SCORE={hi:.2f}  accuracy {acc:.1%} on {len(rows)} questions")
    for lo2, hi2 in [(lo, hi), (0.50, 0.50), (0.50, 0.60), (0.50, 0.65)]:
        print(f"  low={lo2:.2f} no_overlap={hi2:.2f}: {accuracy(lo2, hi2):.1%}")


if __name__ == "__main__":
    main()
