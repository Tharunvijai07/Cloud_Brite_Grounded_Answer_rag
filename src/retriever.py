import math
import re
from collections import Counter
from typing import List, Dict, Any, Optional
import numpy as np

from src.dates import DateLike, as_date, extract_date_from_query, to_iso

# Instruction prepended to queries (not clauses) for the dense model. bge-*-v1.5
# models are trained with it for short-query-to-passage search. Chosen with
# scripts/eval_retrieval.py; set to "" to disable.
QUERY_PREFIX: str = ""

# Common words that say nothing about the topic of a question. Used by
# ClauseRetriever.content_overlap() to tell real topic matches from filler.
STOPWORDS = frozenset("""
a about after all also am an and any are as at be been before being between both
but by can could did do does doing for from get got had has have having he her
here his how i if in into is it its just me more most my no not now of on only
or other our out over own same she should so some such than that the their them
then there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours
please tell explain know need want much many way ways rule rules policy
""".split())


def extract_claim_date(query: str) -> Optional[str]:
    """
    Extracts a claim date from the question as an ISO string 'YYYY-MM-DD',
    or None. Only a full date or a month + year counts; a bare year such as
    "$2024" or "in 2025" is ignored. Parsing lives in src.dates.
    """
    return to_iso(extract_date_from_query(query))


def tokenize(text: str) -> List[str]:
    """Lowercase words and clause codes; sentence punctuation is stripped."""
    tokens = (t.strip(".-") for t in re.findall(r'[§\w\.\-]+', text.lower()))
    return [t for t in tokens if t]


class BM25Index:
    """
    Pure-Python in-memory BM25 implementation for zero-dependency keyword search.

    Improvement (2.2): term-frequency maps are pre-computed once at index time
    as Counter objects, so `get_scores()` is O(|query_tokens| × N) instead of
    re-scanning each document list for every query term.
    """

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / len(corpus) if corpus else 1.0
        self.N = len(corpus)

        # Pre-compute per-document term frequency maps (2.2)
        self.tf: List[Counter] = [Counter(doc) for doc in corpus]

        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self._build_index()

    def _build_index(self):
        # Count how many documents contain each term
        for tf_map in self.tf:
            for term in tf_map:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
        # Compute IDF scores
        for term, freq in self.doc_freqs.items():
            self.idf[term] = math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        for q in query_tokens:
            if q not in self.idf:
                continue
            idf = self.idf[q]
            for idx in range(self.N):
                # O(1) lookup via pre-computed Counter (2.2)
                term_count = self.tf[idx].get(q, 0)
                if term_count > 0:
                    num = term_count * (self.k1 + 1)
                    denom = term_count + self.k1 * (
                        1 - self.b + self.b * (self.doc_len[idx] / self.avgdl)
                    )
                    scores[idx] += idf * (num / denom)
        return scores


class ClauseRetriever:
    """
    Hybrid Retriever (In-Memory NumPy Store):
    - Dense vector embeddings via BAAI/bge-small-en-v1.5 (with local TF-IDF fallback)
    - Lexical search via BM25
    - Hybrid scoring: combined = alpha × cosine + (1-alpha) × bm25_norm
    - Temporal date-aware clause filtering

    Improvement (2.1): `alpha` is now a tunable constructor parameter (default 0.7).
    """

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        alpha: float = 0.9,          # chosen with scripts/eval_retrieval.py
    ):
        self.chunks = chunks
        self.embedding_model_name = embedding_model_name
        self.alpha = alpha            # 2.1
        self.dense_model = None
        self.use_dense_model = False

        # Attempt to load sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer
            self.dense_model = SentenceTransformer(embedding_model_name)
            self.use_dense_model = True
        except Exception:
            self.use_dense_model = False

        self._build_indexes()

    def _build_indexes(self):
        # 1. Build BM25 Index (uses pre-computed Counters internally)
        corpus_tokenized = [
            tokenize(f"{c.get('display_id', '')} {c.get('heading', '')} {c.get('text', '')}")
            for c in self.chunks
        ]
        self.bm25 = BM25Index(corpus_tokenized)

        # 2. Build In-Memory Dense Vector Store (NumPy Array)
        if self.use_dense_model and self.dense_model is not None:
            texts = [
                f"{c.get('display_id', '')}: {c.get('heading', '')}\n{c.get('text', '')}"
                for c in self.chunks
            ]
            embeddings = self.dense_model.encode(texts, normalize_embeddings=True)
            self.dense_embeddings = np.array(embeddings, dtype=np.float32)
        else:
            self._build_tfidf_fallback()

    def _build_tfidf_fallback(self):
        self.vocab: Dict[str, int] = {}
        for c in self.chunks:
            tokens = set(
                tokenize(f"{c.get('display_id', '')} {c.get('heading', '')} {c.get('text', '')}")
            )
            for t in tokens:
                self.vocab[t] = self.vocab.get(t, 0) + 1

        self.term_list = sorted(list(self.vocab.keys()))
        self.term_to_id = {t: i for i, t in enumerate(self.term_list)}
        self.num_docs = len(self.chunks)

        matrix = np.zeros((self.num_docs, len(self.term_list)), dtype=np.float32)
        for idx, c in enumerate(self.chunks):
            tokens = tokenize(
                f"{c.get('display_id', '')} {c.get('heading', '')} {c.get('text', '')}"
            )
            counts = Counter(tokens)
            for t, count in counts.items():
                if t in self.term_to_id:
                    tid = self.term_to_id[t]
                    idf = math.log((self.num_docs + 1) / (self.vocab[t] + 1)) + 1.0
                    matrix[idx, tid] = (1 + math.log(count)) * idf

        # Normalise rows to unit length for fast dot product
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.dense_embeddings = matrix / norms

    def _get_query_dense_embedding(self, query: str) -> np.ndarray:
        if self.use_dense_model and self.dense_model is not None:
            emb = self.dense_model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
            return np.array(emb, dtype=np.float32)
        else:
            vec = np.zeros(len(self.term_list), dtype=np.float32)
            tokens = tokenize(query)
            counts = Counter(tokens)
            for t, count in counts.items():
                if t in self.term_to_id:
                    tid = self.term_to_id[t]
                    idf = math.log((self.num_docs + 1) / (self.vocab.get(t, 0) + 1)) + 1.0
                    vec[tid] = (1 + math.log(count)) * idf
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        claim_date: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves top-k relevant clauses using Cosine Similarity over in-memory
        NumPy vectors, with optional BM25 keyword boosting for exact statutory terms.

        Hybrid weight: combined = alpha × cosine + (1-alpha) × bm25_norm  (2.1)
        """
        if not query.strip():
            return []
        target_date = as_date(claim_date) if claim_date is not None else extract_date_from_query(query)

        # 1. Cosine Similarity via dot product on normalised vectors
        q_dense = self._get_query_dense_embedding(query)
        cosine_similarities = np.dot(self.dense_embeddings, q_dense)

        # 2. BM25 Lexical Scores
        # Stopwords are left out: matching "do", "i" or "the" says nothing
        # about the topic, and favoured long generic clauses.
        q_tokens = [t for t in tokenize(query) if t not in STOPWORDS]
        bm25_scores = self.bm25.get_scores(q_tokens)
        max_bm25 = float(np.max(bm25_scores)) if np.max(bm25_scores) > 0 else 1.0
        bm25_norm = bm25_scores / max_bm25

        # 3. Final Ranking Score (2.1 — uses self.alpha)
        if use_hybrid:
            combined_scores = self.alpha * cosine_similarities + (1.0 - self.alpha) * bm25_norm
        else:
            combined_scores = cosine_similarities

        # 4. Filter by temporal validity and collect scored candidates
        scored_candidates = []
        for idx, chunk in enumerate(self.chunks):
            # Temporal filtering: an amendment is excluded when the claim date
            # is before its own effective date. With no date, everything is kept
            # so pre- and post-amendment rules can both be shown.
            if not self.is_in_force(chunk, target_date):
                continue

            c_copy = dict(chunk)
            c_copy["score"] = float(combined_scores[idx])
            c_copy["cosine_similarity"] = float(cosine_similarities[idx])
            c_copy["bm25_score"] = float(bm25_scores[idx])
            scored_candidates.append(c_copy)

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        return scored_candidates[:top_k]

    # ------------------------------------------------------------------
    # Helpers used by the verifier and the pipeline
    # ------------------------------------------------------------------

    @staticmethod
    def is_in_force(chunk: Dict[str, Any], target_date: DateLike) -> bool:
        """
        True when target_date falls in [valid_from, valid_to). With no date
        every version is in force, so both the old and amended text are shown.
        """
        target = as_date(target_date)
        if target is None:
            return True
        valid_from = as_date(chunk.get("valid_from"))
        valid_to = as_date(chunk.get("valid_to"))
        if valid_from is None and valid_to is None and chunk.get("doc_type") == "amendment":
            valid_from = as_date(chunk.get("effective_date"))  # chunks not run through versions.py
        return (valid_from is None or target >= valid_from) and (valid_to is None or target < valid_to)

    def get_by_ids(
        self, clause_ids: List[str], claim_date: DateLike = None
    ) -> List[Dict[str, Any]]:
        """
        Every version of these clauses in force on claim_date, in the order
        given. With a date that is one version per clause; without, all of them.
        """
        out = []
        for cid in clause_ids:
            out.extend(
                dict(c) for c in self.chunks
                if c["clause_id"] == cid and self.is_in_force(c, claim_date)
            )
        return out

    def related_versions(
        self, clause_ids: List[str], claim_date: DateLike = None
    ) -> List[Dict[str, Any]]:
        """
        For clauses about to be sent to the LLM: their other in-force versions
        (with no date, the amended text goes with the old text) and amendment
        paragraphs that refer to them (e.g. a transitional provision).
        """
        wanted = set(clause_ids)
        return [
            dict(c) for c in self.chunks
            if self.is_in_force(c, claim_date)
            and (c["clause_id"] in wanted
                 or (c.get("doc_type") == "amendment" and wanted & set(c.get("cross_references", []))))
        ]

    def embed(self, texts: List[str]) -> np.ndarray:
        """Unit-length embeddings for texts (dense model or TF-IDF fallback)."""
        return np.array([self._get_query_dense_embedding(t) for t in texts])

    def content_overlap(self, query: str) -> int:
        """
        Counts the query's content words (not stopwords, not numbers) that
        occur anywhere in the corpus. A question with none, such as
        "How do I bake sourdough bread?", shares no topic with the manual.
        """
        return sum(
            1 for t in set(tokenize(query))
            if t not in STOPWORDS and not t.replace(".", "").isdigit() and t in self.bm25.idf
        )
