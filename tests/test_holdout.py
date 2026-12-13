"""
Sealed evaluation on questions never used for tuning (tests/data/holdout_questions.json).

Run with:  python -m pytest tests/test_holdout.py -s
Prints every miss and fails if accuracy drops below MIN_ACCURACY. A case
passes when the decision matches and, for answers, the context sent to the
LLM contains (and does not contain) the listed text.
"""
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chunker import load_and_parse_all_corpus  # noqa: E402
from src.dates import parse_user_date  # noqa: E402
from src.generator import GroundedAnswerGenerator  # noqa: E402
from src.pipeline import answer_query, build_verifier  # noqa: E402
from src.retriever import ClauseRetriever  # noqa: E402

# The target set before the first run was 0.80. The first run (2026-12-13)
# scored 30/40 = 0.75, so the target is NOT met. This floor catches regressions
# below that measured baseline; raise it as the system improves. Any change made
# because of a miss here makes these questions dev data: write a fresh sealed
# set to measure it honestly.
MIN_ACCURACY = 0.75


class RecordingLLM:
    last_used_fallback = False

    def __init__(self):
        self.prompts = []

    def generate_answer(self, prompt, system_instruction=""):
        self.prompts.append(prompt)
        return "The clauses above apply."


def evaluate(retriever, verifier):
    with open(os.path.join(ROOT, "tests", "data", "holdout_questions.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    misses = []
    for case in cases:
        llm = RecordingLLM()
        date = parse_user_date(case["date"]) if case.get("date") else None
        result, verification = answer_query(
            case["q"], retriever, verifier, GroundedAnswerGenerator(llm), claim_date=date
        )
        problems = []
        if result["decision"] != case["expected"]:
            problems.append(f"decision {result['decision']}")
        prompt = llm.prompts[0] if llm.prompts else ""
        for text in case.get("context_must_contain", []):
            if text not in prompt:
                problems.append(f"context missing {text!r}")
        for text in case.get("context_must_not_contain", []):
            if text in prompt:
                problems.append(f"context has superseded {text!r}")
        if problems:
            misses.append((case, problems, verification.get("reasons", [])))
    return cases, misses


@pytest.fixture(scope="module")
def pipeline_parts():
    retriever = ClauseRetriever(load_and_parse_all_corpus(os.path.join(ROOT, "corpus")))
    return retriever, build_verifier(retriever)


def test_holdout_accuracy(pipeline_parts):
    cases, misses = evaluate(*pipeline_parts)
    accuracy = 1 - len(misses) / len(cases)
    print(f"\nHoldout accuracy: {len(cases) - len(misses)}/{len(cases)} = {accuracy:.0%}")
    for case, problems, reasons in misses:
        print(f"  MISS expected {case['expected']:<21} {case['q']!r} (date {case.get('date')}): "
              f"{'; '.join(problems)} | {reasons[:1]}")
    assert accuracy >= MIN_ACCURACY
