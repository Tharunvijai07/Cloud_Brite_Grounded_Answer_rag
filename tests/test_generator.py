import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunker import load_and_parse_all_corpus
from src.generator import GroundedAnswerGenerator
from src.pipeline import answer_query, build_verifier
from src.retriever import ClauseRetriever
from tests.fakes import FakeLLM, cites


class TestGroundedAnswerGenerator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.retriever = ClauseRetriever(load_and_parse_all_corpus("corpus"))
        cls.verifier = build_verifier(cls.retriever)

    def ask(self, query, claim_date=None, llm=None):
        generator = GroundedAnswerGenerator(llm or FakeLLM())
        return answer_query(query, self.retriever, self.verifier, generator, claim_date=claim_date)[0]

    def test_generate_contradiction_refusal(self):
        result = self.ask("Is there a contradiction between 10 days and 30 days for a claim dated February 2026?",
                          claim_date="2026-02-01")
        self.assertEqual(result["decision"], "REFUSE_CONTRADICTION")
        self.assertTrue(cites(result["citations"], "4.3.2"))
        self.assertTrue(cites(result["citations"], "9.1.4"))
        self.assertIn("10 calendar days", result["answer_text"])
        self.assertIn("30 calendar days", result["answer_text"])

    def test_generate_dangling_reference_refusal(self):
        result = self.ask("Are full-time students eligible for general assistance under §5.4?")
        self.assertEqual(result["decision"], "REFUSE_DANGLING")
        self.assertTrue(cites(result["citations"], "7.1.3"))
        self.assertIn("5.4", result["answer_text"])

    def test_generate_grounded_supported_answer(self):
        llm = FakeLLM("A household's countable resources must not exceed the limit.")
        result = self.ask("What is the countable resource limit for a household?", llm=llm)
        self.assertEqual(result["decision"], "ANSWER")
        self.assertTrue(cites(result["citations"], "2.4.1"))
        self.assertIn("2.4.1", llm.prompts[0])


if __name__ == "__main__":
    unittest.main()
