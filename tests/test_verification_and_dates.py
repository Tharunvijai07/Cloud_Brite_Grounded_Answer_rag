"""
Regression tests for date handling, scope detection, conflict and gap
refusals, and the answer grounding check.

Run with:  python -m pytest tests/test_verification_and_dates.py -v
Uses the real corpus and embedding model, and a fake LLM (no network).
"""
import json
import os
import sys
from datetime import date

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chunker import load_and_parse_all_corpus, parse_amendment_chunks  # noqa: E402
from src.dates import extract_date_from_query, parse_user_date  # noqa: E402
from src.generator import GroundedAnswerGenerator, find_ungrounded_figures  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.pipeline import answer_query, build_verifier  # noqa: E402
from src.retriever import ClauseRetriever, tokenize  # noqa: E402
from src.verifier import ClauseVerifier  # noqa: E402

AMENDMENT_PATH = os.path.join(ROOT, "corpus", "Amendment No. 2026-01.md")


class FakeLLM:
    """Returns scripted answers in order (the last one repeats) and records prompts."""

    def __init__(self, *answers):
        self.answers = list(answers) or ["The policy clauses above apply."]
        self.prompts = []
        self.last_used_fallback = False

    def generate_answer(self, prompt, system_instruction=""):
        self.prompts.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture(scope="module")
def retriever():
    return ClauseRetriever(load_and_parse_all_corpus(os.path.join(ROOT, "corpus")))


@pytest.fixture(scope="module")
def verifier(retriever):
    return build_verifier(retriever)


def ask(retriever, verifier, query, claim_date=None, llm=None):
    generator = GroundedAnswerGenerator(llm or FakeLLM())
    result, _ = answer_query(query, retriever, verifier, generator, claim_date=claim_date)
    return result


# ---------------------------------------------------------------------------
# A1: date parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("2026-02-01", date(2026, 2, 1)),
    ("2026-2-1", date(2026, 2, 1)),
    ("1 February 2026", date(2026, 2, 1)),
    ("1st Feb 2026", date(2026, 2, 1)),
    ("February 1, 2026", date(2026, 2, 1)),
    ("February 2026", date(2026, 2, 1)),
    ("Sept 2025", date(2025, 9, 1)),
])
def test_parse_user_date_formats(text, expected):
    assert parse_user_date(text) == expected


@pytest.mark.parametrize("text", ["2026", "next week", "2026-13-01", "31 February 2026", ""])
def test_parse_user_date_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_user_date(text)


def test_month_year_is_before_amendment():
    # Was a string comparison: "February 2026" < "2026-03-01" was False
    assert parse_user_date("February 2026") < date(2026, 3, 1)


@pytest.mark.parametrize("query,expected", [
    ("I earn $2024 a month", None),
    ("household of 2 in 2025", None),
    ("my claim from 20 January 2026", date(2026, 1, 20)),
    ("a claim in March 2026", date(2026, 3, 1)),
    ("What is the resource limit?", None),
])
def test_extract_date_from_query(query, expected):
    assert extract_date_from_query(query) == expected


def test_tokenizer_strips_sentence_punctuation():
    assert tokenize("report the change. within 10 days.") == ["report", "the", "change", "within", "10", "days"]
    assert "§4.3.2" in tokenize("see §4.3.2.")


# ---------------------------------------------------------------------------
# A2: effective date read from the amendment, no silent fallback
# ---------------------------------------------------------------------------

def test_real_amendment_effective_date_read_from_header():
    text = open(AMENDMENT_PATH, encoding="utf-8").read()
    chunks = parse_amendment_chunks(text, source_doc="Amendment No. 2026-01.md")
    assert chunks and all(c["effective_date"] == "2026-03-01" for c in chunks)
    assert all(c["doc_type"] == "amendment" for c in chunks)


def test_amendment_without_date_raises():
    with pytest.raises(ValueError):
        parse_amendment_chunks("# Amendment\n\n## 1. X\n\n**1.1** Text.\n", source_doc="Amendment No. 2099-01.md")


def test_retrieval_respects_amendment_date(retriever):
    q = "What is the monthly earnings disregard?"
    before = retriever.retrieve(q, top_k=200, claim_date=parse_user_date("February 2026"))
    after = retriever.retrieve(q, top_k=200, claim_date="2026-04-01")
    before_641 = [c["text"] for c in before if c["clause_id"] == "6.4.1"]
    after_641 = [c["text"] for c in after if c["clause_id"] == "6.4.1"]
    # Exactly one version of §6.4.1 is in force on each date
    assert len(before_641) == 1 and "$120" in before_641[0]
    assert len(after_641) == 1 and "$175" in after_641[0]
    assert not any(c.get("valid_from") for c in before)


def test_amendment_edits_are_applied_to_clause_text(retriever):
    by_version = {c["version_id"]: c["text"] for c in retriever.chunks}
    assert "14 calendar days" in by_version["4.3.2@2026-03-01"]
    assert "10 calendar days" not in by_version["4.3.2@2026-03-01"]
    assert "14 calendar days" in by_version["9.1.4@2026-03-01"]
    assert "$1,225" in by_version["6.6.1@2026-03-01"] and "$1,180" not in by_version["6.6.1@2026-03-01"]
    assert "15 per cent" in by_version["10.5.2@2026-03-01"]
    assert "10.5.3A@2026-03-01" in by_version
    # Edit paragraphs are replaced by the versions; transitional ones are kept
    ids = {c["clause_id"] for c in retriever.chunks}
    assert "amendment_2026_01_1.1" not in ids and "amendment_2026_01_5.2" in ids


def test_amendment_edit_that_does_not_match_raises():
    from src.versions import apply_amendments
    base = {"clause_id": "1.1.1", "text": "Pay $10.", "doc_type": "base", "display_id": "§1.1.1",
            "part": "", "section": "", "heading": ""}
    para = {"clause_id": "amendment_x_1.1", "text": '**1.1** In §1.1.1, for "$99" substitute "$20".',
            "doc_type": "amendment", "effective_date": "2026-03-01", "display_id": "Amendment X §1.1",
            "source_doc": "Amendment X.md"}
    with pytest.raises(ValueError):
        apply_amendments([base, para])


# ---------------------------------------------------------------------------
# B1: out-of-scope detection, calibrated on tests/data/scope_questions.json
# ---------------------------------------------------------------------------

with open(os.path.join(ROOT, "tests", "data", "scope_questions.json"), encoding="utf-8") as _f:
    SCOPE = json.load(_f)


def test_scope_accuracy_on_dev_questions(retriever, verifier):
    # 102 labelled dev questions; 3 known misses at calibration time
    # (refugee, jail, income tax brackets). Fails if accuracy drops below 95%.
    rows = [(q, True) for k in ("in_scope", "near_miss", "dev_in_scope") for q in SCOPE[k]]
    rows += [(q, False) for k in ("out_of_scope", "dev_out_of_scope") for q in SCOPE[k]]
    misses = [q for q, in_scope in rows
              if (ask(retriever, verifier, q)["decision"] != "REFUSE_OUT_OF_SCOPE") != in_scope]
    print(f"\nScope misses ({len(misses)}/{len(rows)}): {misses}")
    assert 1 - len(misses) / len(rows) >= 0.95


@pytest.mark.parametrize("query", SCOPE["out_of_scope"][:10])
def test_out_of_scope_refusals_cite_nothing(retriever, verifier, query):
    result = ask(retriever, verifier, query)
    assert result["decision"] == "REFUSE_OUT_OF_SCOPE"
    assert result["citations"] == []


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_question_is_refused(retriever, verifier, query):
    assert ask(retriever, verifier, query)["decision"] == "REFUSE_OUT_OF_SCOPE"


# ---------------------------------------------------------------------------
# B2: conflicts and gaps from corpus/known_issues.json
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("claim_date", ["2025-10-01", "2026-02-01", None])
def test_reporting_deadline_conflict_before_fix_or_unknown_date(retriever, verifier, claim_date):
    result = ask(retriever, verifier, "How many days do I have to report a change?", claim_date)
    assert result["decision"] == "REFUSE_CONTRADICTION"
    assert any(c.startswith("§4.3.2") for c in result["citations"])
    assert not any("as amended" in c for c in result["citations"])
    assert "10 calendar days" in result["answer_text"] and "30 calendar days" in result["answer_text"]


def test_reporting_deadline_after_fix_uses_amendment(retriever, verifier):
    llm = FakeLLM("A change must be reported within 14 calendar days.")
    result = ask(retriever, verifier, "How many days do I have to report a change?", "2026-05-01", llm)
    assert result["decision"] == "ANSWER"
    # Only the amended text (14 days) reaches the LLM, not the old 10 or 30
    assert any("4.3.2 (as amended" in c for c in result["citations"])
    assert "14 calendar days" in llm.prompts[0]
    assert "10 calendar days" not in llm.prompts[0] and "30 calendar days" not in llm.prompts[0]


@pytest.mark.parametrize("query", [
    "What's the reporting deadline?",
    "How quickly must I notify you when my income changes?",
    "I moved house in January 2026, how long did I have to tell you?",
])
def test_deadline_questions_in_other_words_hit_the_conflict(retriever, verifier, query):
    assert ask(retriever, verifier, query)["decision"] == "REFUSE_CONTRADICTION"


# Amendment §5.2: the reporting rule depends on the date of the CHANGE
@pytest.mark.parametrize("query,claim_date,expected", [
    # change after the fix: 14 days, whatever the claim date
    ("My hours were cut on 5 May 2026. How long do I have to report it?", None, "ANSWER"),
    # change before the fix: still in conflict, even though the claim is later
    ("My partner moved in on 3 February 2026. What is the deadline to report it?", "2026-03-20", "REFUSE_CONTRADICTION"),
    # claim before the fix: the change must have been before it too
    ("What is the deadline to report a change?", "2026-02-15", "REFUSE_CONTRADICTION"),
    # claim after the fix, change date unknown: conditional answer
    ("What is the deadline to report a change?", "2026-06-01", "ANSWER"),
])
def test_reporting_rule_follows_date_of_change(retriever, verifier, query, claim_date, expected):
    assert ask(retriever, verifier, query, claim_date)["decision"] == expected


def test_unknown_change_date_answer_is_conditional(retriever, verifier):
    llm = FakeLLM("14 calendar days if the change occurred on or after 1 March 2026.")
    result = ask(retriever, verifier, "What is the deadline to report a change?", "2026-06-01", llm)
    assert result["decision"] == "ANSWER"
    assert "occurring on or after 1 March 2026" in llm.prompts[0]


def test_explicit_contradiction_question(retriever, verifier):
    result = ask(retriever, verifier,
                 "Is there a contradiction between 10 days and 30 days for reporting changes?", "2026-02-01")
    assert result["decision"] == "REFUSE_CONTRADICTION"


@pytest.mark.parametrize("query", [
    "Can I change my address online?",
    "What sanctions apply if I fail to report a change?",
])
def test_reporting_questions_that_are_not_about_the_deadline_are_answered(retriever, verifier, query):
    assert ask(retriever, verifier, query)["decision"] == "ANSWER"


@pytest.mark.parametrize("query", [
    "Are full-time students eligible?",
    "How is the needs figure calculated for a full-time university student?",
])
def test_student_gap_is_refused(retriever, verifier, query):
    result = ask(retriever, verifier, query)
    assert result["decision"] == "REFUSE_DANGLING"
    assert "§7.1.3" in result["citations"]


def test_ambiguous_question_is_refused(retriever, verifier):
    assert ask(retriever, verifier, "Am I eligible?")["decision"] == "REFUSE_AMBIGUOUS"


def test_refusals_explain_their_reasons(retriever, verifier):
    result = ask(retriever, verifier, "How do I bake sourdough bread?")
    assert result["reasons"]


# ---------------------------------------------------------------------------
# B5: answer grounding check, honest citations, labelled fallback
# ---------------------------------------------------------------------------

def test_find_ungrounded_figures():
    source = "The limit is $1,225 per month and 15 per cent within 14 calendar days."
    assert find_ungrounded_figures("It is $1225 or 15% within 14 days.", source) == []
    assert find_ungrounded_figures("It is $999 within 21 days.", source) == ["21", "999"]


def test_made_up_figure_is_refused_after_one_retry(retriever, verifier):
    llm = FakeLLM("You can keep $999 of your earnings.")
    result = ask(retriever, verifier, "How much of my wages is disregarded?", "2026-04-01", llm)
    assert result["decision"] == "REFUSE_UNGROUNDED"
    assert len(llm.prompts) == 2 and "999" in llm.prompts[1]


def test_retry_that_fixes_the_figure_is_answered(retriever, verifier):
    llm = FakeLLM("You can keep $999 of your earnings.", "The first $175 per month of earnings is disregarded.")
    result = ask(retriever, verifier, "How much of my wages is disregarded?", "2026-04-01", llm)
    assert result["decision"] == "ANSWER"
    assert "175" in result["answer_text"]


def test_april_claim_gets_the_amended_figure(retriever, verifier):
    # The amendment ranks outside the top results but amends §6.4.1, which is sent
    llm = FakeLLM("The first $175 per month of earnings is disregarded.")
    result = ask(retriever, verifier, "How much of my wages is disregarded?", "2026-04-01", llm)
    assert result["decision"] == "ANSWER"
    assert any("6.4.1 (as amended" in c for c in result["citations"])
    assert "$120" not in llm.prompts[0]


def test_citations_are_exactly_the_clauses_sent_to_the_llm(retriever, verifier):
    llm = FakeLLM("The rules above apply.")
    result = ask(retriever, verifier, "What is the limit on savings and other resources for a household?", llm=llm)
    assert result["decision"] == "ANSWER"
    for citation in result["citations"]:
        assert citation in llm.prompts[0]


def test_offline_fallback_is_labelled(retriever, verifier):
    result = ask(retriever, verifier, "How do I apply for assistance?", llm=LLMClient(provider="none"))
    assert result["decision"] == "EXTRACTIVE_FALLBACK"
    assert "NO LANGUAGE MODEL" in result["answer_text"]


# ---------------------------------------------------------------------------
# The 9 probe queries from the project review
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query,claim_date,expected", [
    ("How do I bake sourdough bread?", None, "REFUSE_OUT_OF_SCOPE"),
    ("Who is the president of Germany?", None, "REFUSE_OUT_OF_SCOPE"),
    ("Is a tax refund counted as income?", None, "ANSWER"),
    ("What sanctions apply if I fail to report a change?", "2026-05-01", "ANSWER"),
    ("Can I change my address online?", None, "ANSWER"),
    ("How many days to report a change?", "2026-05-01", "ANSWER"),
    ("What is the monthly earnings disregard?", "February 2026", "ANSWER"),
    ("What is the income threshold for a household of 3?", "2026-04-01", "ANSWER"),
    ("", None, "REFUSE_OUT_OF_SCOPE"),
])
def test_review_probe_queries(retriever, verifier, query, claim_date, expected):
    date_value = parse_user_date(claim_date) if claim_date else None
    assert ask(retriever, verifier, query, date_value)["decision"] == expected


def test_february_claim_does_not_see_amendment(retriever, verifier):
    llm = FakeLLM("The first $120 per month of earnings is disregarded.")
    result = ask(retriever, verifier, "How much of my wages is disregarded?", parse_user_date("February 2026"), llm)
    assert result["decision"] == "ANSWER"
    assert not any("Amendment" in c for c in result["citations"])
    assert "$175" not in llm.prompts[0]
