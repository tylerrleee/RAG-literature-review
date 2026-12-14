"""Deterministic offline providers. They ship with the package so the whole pipeline runs without keys or a GPU.

They are not toys: the lexical gates and the hashing embedder are what ``rag-lit ask --offline`` and the e2e tests use.
Their scores are rough. Calibrate real thresholds with the real providers.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from rag_lit.domain.models import Evidence
from rag_lit.providers.embeddings import FingerprintedEmbeddings
from rag_lit.providers.gates import ClaimCheck, GateScores
from rag_lit.text import content_tokens


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def stemmed_tokens(text: str) -> list[str]:
    return [_stem(t) for t in content_tokens(text)]


class HashingEmbeddings(FingerprintedEmbeddings):
    """Bag-of-words feature hashing into ``dim`` dimensions, L2-normalised. Same text, same vector, on every machine.

    Texts that share content words are close; texts that share none are near-orthogonal. That is enough to test ranking,
    fusion and filters. It does not capture meaning.
    """

    def __init__(self, dim: int = 1024, repo: str = "offline/hashing", revision: str = "1") -> None:
        self.repo, self.revision, self.dim = repo, revision, dim

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in stemmed_tokens(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:  # a zero vector has no cosine distance; park it on one axis
            vector[0] = 1.0
            return vector
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.check_width([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def overlap(query: str, text: str) -> float:
    """Share of the query's content words (stemmed) that the text contains."""
    wanted = set(stemmed_tokens(query))
    if not wanted:
        return 0.0
    return len(wanted & set(stemmed_tokens(text))) / len(wanted)


def best_overlap_sentence(query: str, text: str) -> str:
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    return max(sentences, key=lambda s: overlap(query, s), default=text[:200])


def rank_by_overlap(query: str, texts: Sequence[str]) -> list[int]:
    return sorted(range(len(texts)), key=lambda i: -overlap(query, texts[i]))


class LexicalGate:
    """Offline gate: every score is the share of the first text's content words that the second text contains.

    Relevance is judged by the share of query words found in the document; groundedness by the share of claim words
    found in the evidence; completeness by the share of question words found in the answer.
    """

    def relevance(self, query: str, documents: Sequence[str]) -> GateScores:
        return GateScores([overlap(query, d) for d in documents])

    def grounded(self, claims: Sequence[ClaimCheck]) -> GateScores:
        return GateScores([overlap(c.claim, c.evidence) for c in claims])

    def answers(self, question: str, answer: str) -> GateScores:
        return GateScores([overlap(question, answer)])


class FakeWeb:
    """Canned web results. ``results`` is a list (returned for every query) or a dict from query to list."""

    def __init__(
        self, results: list[Evidence] | dict[str, list[Evidence]] | None = None, *, error: Exception | None = None
    ) -> None:
        self.results = results or []
        self.error = error
        self.queries: list[str] = []

    def search(self, query: str, n: int) -> list[Evidence]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        found = self.results.get(query, []) if isinstance(self.results, dict) else self.results
        return [e.model_copy(update={"query": query}) for e in found[:n]]
