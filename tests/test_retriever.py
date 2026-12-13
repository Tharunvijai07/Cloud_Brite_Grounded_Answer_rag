import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunker import load_and_parse_all_corpus
from src.retriever import ClauseRetriever


class TestClauseRetriever(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.retriever = ClauseRetriever(load_and_parse_all_corpus("corpus"))

    def ids(self, query, **kwargs):
        return [r["clause_id"] for r in self.retriever.retrieve(query, top_k=5, **kwargs)]

    def test_retrieval_reporting_deadline(self):
        # Must retrieve both conflicting clauses 4.3.2 and 9.1.4 (before the amendment)
        ids = self.ids("What is the deadline for reporting a change of circumstance?", claim_date="2026-01-15")
        self.assertIn("4.3.2", ids)
        self.assertIn("9.1.4", ids)

    def test_retrieval_full_time_student(self):
        self.assertIn("7.1.3", self.ids("Are full-time students eligible for general assistance?"))

    def test_retrieval_appeals(self):
        ids = self.ids("How do I file an appeal with the appeals panel?")
        self.assertTrue(any(cid.startswith("12.") for cid in ids))

    def test_retrieval_empty_query(self):
        self.assertEqual(self.retriever.retrieve("", top_k=5), [])


if __name__ == "__main__":
    unittest.main()
