"""
Measures retrieval recall@3 and recall@5 on tests/data/retrieval_gold.json
for several settings, to choose alpha and the query prefix.

Run from the project root:  python scripts/eval_retrieval.py
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chunker import load_and_parse_all_corpus  # noqa: E402
from src import retriever as retriever_module  # noqa: E402
from src.retriever import ClauseRetriever  # noqa: E402


def hit(clause_id: str, gold: str) -> bool:
    return clause_id == gold or clause_id.startswith(gold + ".")


def main():
    with open(os.path.join(ROOT, "tests", "data", "retrieval_gold.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    retriever = ClauseRetriever(load_and_parse_all_corpus(os.path.join(ROOT, "corpus")))

    print(f"{'prefix':<7} {'alpha':>5} {'R@3':>6} {'R@5':>6}")
    default_prefix = retriever_module.QUERY_PREFIX
    for prefix in ("", default_prefix or "Represent this sentence for searching relevant passages: "):
        retriever_module.QUERY_PREFIX = prefix
        for alpha in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            retriever.alpha = alpha
            r3 = r5 = 0
            misses = []
            for case in cases:
                ids = [c["clause_id"] for c in retriever.retrieve(case["q"], top_k=5)]
                r3 += any(hit(i, case["gold"]) for i in ids[:3])
                r5 += any(hit(i, case["gold"]) for i in ids)
                if not any(hit(i, case["gold"]) for i in ids[:3]):
                    misses.append(case["q"])
            print(f"{'yes' if prefix else 'no':<7} {alpha:5.1f} {r3 / len(cases):6.0%} {r5 / len(cases):6.0%}")
    retriever_module.QUERY_PREFIX = default_prefix


if __name__ == "__main__":
    main()
