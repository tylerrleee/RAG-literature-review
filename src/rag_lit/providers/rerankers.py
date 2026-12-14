"""Reranker interface. The S1–S7 notebooks never call a reranker (the relevance gate does that work), so the PoC ships the
protocol and a lexical stand-in only. Qwen3-Reranker-0.6B stays in ``models.lock.json`` for a later measurement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag_lit.providers.fakes import overlap


class Reranker(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """One score per document, higher is better."""
        ...


class LexicalReranker:
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        return [overlap(query, d) for d in documents]
