"""Stage 4: library search and the relevance gate (S6).

``LibrarySearcher.search`` runs the hybrid search over the children of one store and returns parents as ``Evidence``.
With ``source_ids`` it runs once per source, so each source gets its own quota (``k_per_source``) in a ``cross_document``
question. A source outside the filter's own ``source_ids`` is skipped, so the two conditions intersect.

``grade_relevance`` asks the relevance gate about every candidate and keeps those with P(yes) >= ``relevance_min``. It
returns all scores, so a later calibration can use them. Generated descriptions are sent to the gate marked as such.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from langchain_core.embeddings import Embeddings

from rag_lit.domain.models import Evidence, SearchFilter
from rag_lit.providers.gates import Gate
from rag_lit.providers.rerankers import Reranker
from rag_lit.retrieval.types import MODALITY
from rag_lit.settings import Settings
from rag_lit.store.base import DocumentStore, SearchParams


@dataclass
class Graded:
    kept: list[Evidence]
    scores: list[float]
    usage: dict[str, Any] | None = None


def gate_text(item: Evidence) -> str:
    extra = f"\n[Generated description, not paper text] {item.description}" if item.description else ""
    return item.page_content + extra


class LibrarySearcher:
    def __init__(
        self,
        store: DocumentStore,
        embedder: Embeddings,
        settings: Settings,
        collection: str,
        reranker: Reranker | None = None,
    ) -> None:
        self.store, self.embedder, self.collection, self.reranker = store, embedder, collection, reranker
        r = settings.retrieval
        self.params = SearchParams(r.dense_top_k, r.keyword_top_k, r.rrf_k, r.hnsw_ef_search)

    def search(
        self,
        query: str,
        store_name: str,
        search_filter: SearchFilter,
        k: int,
        keywords: str = "",
        source_ids: Sequence[str] | None = None,
    ) -> list[Evidence]:
        vector = self.embedder.embed_query(query)
        fetch = k * 2 if self.reranker else k  # a reranker can only reorder what it is given
        found: list[Evidence] = []
        seen: set[str] = set()
        scopes: list[str | None] = list(source_ids) if source_ids else [None]
        for source_id in scopes:
            scoped = search_filter
            if source_id is not None:
                if search_filter.source_ids and source_id not in search_filter.source_ids:
                    continue
                scoped = replace(search_filter, source_ids=(source_id,))
            hits = self.store.hybrid_search(
                self.collection,
                query_vector=vector,
                keywords=keywords,
                filter=scoped,
                k=fetch,
                params=self.params,
                modality=MODALITY[store_name],
            )
            group = [
                Evidence.from_parent(h.parent, rank=n, store=store_name, query=query) for n, h in enumerate(hits, 1)
            ]
            if self.reranker and group:
                scores = self.reranker.rerank(query, [gate_text(e) for e in group])
                order = sorted(range(len(group)), key=lambda i: -scores[i])
                group = [group[i].model_copy(update={"rank": n}) for n, i in enumerate(order, 1)]
            for item in group[:k]:
                if item.doc_id not in seen:
                    seen.add(item.doc_id)
                    found.append(item)
        return found


def grade_relevance(gate: Gate, query: str, candidates: Sequence[Evidence], threshold: float) -> Graded:
    if not candidates:
        return Graded([], [])
    result = gate.relevance(query, [gate_text(c) for c in candidates])
    kept = [
        c.model_copy(update={"relevance": round(s, 4)})
        for c, s in zip(candidates, result.scores, strict=True)
        if s >= threshold
    ]
    return Graded(kept, result.scores, result.usage)
