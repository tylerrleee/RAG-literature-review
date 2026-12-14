"""Test doubles. ``FakeStore`` has the same semantics as ``PostgresStore`` (``tests/contract.py`` proves it)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from rag_lit.domain.models import Catalog, CatalogSource, Child, IndexedSource, Modality, SearchFilter
from rag_lit.errors import IndexMismatchError, ProviderError, StoreError
from rag_lit.providers.fakes import stemmed_tokens
from rag_lit.store.base import DocumentState, IndexFingerprint, ParentHit, SearchParams
from rag_lit.text import alnum


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _matches(child: Child, f: SearchFilter) -> bool:
    return (
        (not f.source_ids or child.source_id in f.source_ids)
        and (not f.item_types or child.item_type in f.item_types)
        and (not f.labels or child.label in f.labels)
        and (f.year_min is None or (child.year is not None and child.year >= f.year_min))
        and (f.year_max is None or (child.year is not None and child.year <= f.year_max))
    )


class FakeStore:
    def __init__(self, embedding_dim: int = 1024) -> None:
        self.embedding_dim = embedding_dim
        self._meta: dict[str, IndexFingerprint] = {}
        self._docs: dict[tuple[str, str], tuple[DocumentState, IndexedSource]] = {}

    def check_index(self, collection: str, fingerprint: IndexFingerprint) -> None:
        if fingerprint.embedding_dim != self.embedding_dim:
            raise IndexMismatchError("embedder width does not fit the schema")
        built = self._meta.setdefault(collection, fingerprint)
        if built != fingerprint:
            raise IndexMismatchError(f"collection {collection!r} was built with another embedder", hint="db reset")

    def get_state(self, collection: str, source_id: str) -> DocumentState | None:
        entry = self._docs.get((collection, source_id))
        return entry[0] if entry else None

    def list_states(self, collection: str) -> list[DocumentState]:
        return sorted((s for (c, _), (s, _) in self._docs.items() if c == collection), key=lambda s: s.source_id)

    def replace_source(self, collection: str, source: IndexedSource, *, expected_version: int) -> DocumentState:
        if len(source.children) != len(source.embeddings):
            raise StoreError("children and embeddings differ in length")
        if any(len(v) != self.embedding_dim for v in source.embeddings):
            raise StoreError("embedding width does not fit the schema")
        current = self._docs.get((collection, source.source_id))
        version = current[0].version if current else 0
        if version != expected_version:
            raise StoreError(f"{source.source_id} changed while it was embedded")
        # Validate everything before the swap, so a failure leaves the previous version in place.
        if len({p.doc_id for p in source.parents}) != len(source.parents):
            raise StoreError("duplicate parent doc_id")
        if len({c.child_id for c in source.children}) != len(source.children):
            raise StoreError("duplicate child_id")
        state = DocumentState(source.source_id, source.content_hash, source.pipeline_hash, version + 1)
        self._docs[(collection, source.source_id)] = (state, source)
        return state

    def delete_source(self, collection: str, source_id: str) -> bool:
        return self._docs.pop((collection, source_id), None) is not None

    def drop_collection(self, collection: str) -> None:
        for key in [k for k in self._docs if k[0] == collection]:
            del self._docs[key]
        self._meta.pop(collection, None)

    def _children(self, collection: str, modality: Modality) -> list[tuple[Child, list[float], IndexedSource]]:
        return [
            (child, vector, source)
            for (c, _), (_, source) in self._docs.items()
            if c == collection
            for child, vector in zip(source.children, source.embeddings, strict=True)
            if child.modality == modality
        ]

    def hybrid_search(
        self,
        collection: str,
        *,
        query_vector: list[float],
        keywords: str,
        filter: SearchFilter,
        k: int,
        params: SearchParams,
        modality: Modality = "text",
    ) -> list[ParentHit]:
        rows = [(c, v, s) for c, v, s in self._children(collection, modality) if _matches(c, filter)]
        dense = sorted(rows, key=lambda r: (-_cosine(query_vector, r[1]), r[0].child_id))[: params.dense_top_k]
        scores: dict[str, float] = {}
        for rank, (child, _, _) in enumerate(dense, start=1):
            scores[child.child_id] = scores.get(child.child_id, 0.0) + 1.0 / (params.rrf_k + rank)
        wanted = set(stemmed_tokens(keywords))
        if wanted:  # plainto_tsquery: every word must match
            hits = [
                (c, len(wanted & set(stemmed_tokens(c.content))))
                for c, _, _ in rows
                if wanted <= set(stemmed_tokens(c.content))
            ]
            hits.sort(key=lambda h: (-h[1], h[0].child_id))
            for rank, (child, _) in enumerate(hits[: params.keyword_top_k], start=1):
                scores[child.child_id] = scores.get(child.child_id, 0.0) + 1.0 / (params.rrf_k + rank)
        by_id = {c.child_id: (c, s) for c, _, s in rows}
        best: dict[
            str, tuple[float, str]
        ] = {}  # doc_id -> (score, child_id); the SQL keeps the highest score, then the lowest id
        for child_id, score in scores.items():
            doc_id = by_id[child_id][0].doc_id
            current = best.get(doc_id)
            if current is None or score > current[0] or (score == current[0] and child_id < current[1]):
                best[doc_id] = (score, child_id)
        ranked = sorted(best.items(), key=lambda item: (-item[1][0], item[0]))[:k]
        parents = {p.doc_id: p for _, (_, s) in by_id.items() for p in s.parents}
        return [
            ParentHit(parents[doc_id], score, by_id[child_id][0].child_kind) for doc_id, (score, child_id) in ranked
        ]

    def count_matching(self, collection: str, filter: SearchFilter, modality: Modality = "text") -> int:
        return sum(1 for c, _, _ in self._children(collection, modality) if _matches(c, filter))

    def entity_sources(self, collection: str, entity_norm: str, modality: Modality = "text") -> dict[str, int]:
        counts: dict[str, int] = {}
        if not entity_norm:
            return counts
        for child, _, _ in self._children(collection, modality):
            if entity_norm in alnum(child.content):
                counts[child.source_id] = counts.get(child.source_id, 0) + 1
        return dict(sorted(counts.items()))

    def catalog(self, collection: str) -> Catalog:
        sources = []
        for (c, source_id), (_, source) in sorted(self._docs.items()):
            if c != collection:
                continue
            order = {"table": 0, "figure": 1}
            labelled = sorted(
                (p for p in source.parents if p.item_type in order and p.label),
                key=lambda p: order[p.item_type],  # stable: keeps the position inside the paper
            )
            meta = source.meta
            sources.append(
                CatalogSource(
                    source_id=source_id, title=meta.title, year=meta.year, venue=meta.venue, authors=meta.authors,
                    arxiv_id=meta.arxiv_id, doi=meta.doi,
                    counts={t: sum(1 for p in source.parents if p.item_type == t) for t in ("section", "table", "figure")},
                    labels=[p.label for p in labelled],
                )
            )  # fmt: skip
        return Catalog(sources=sources)

    def page_texts(self, collection: str, source_id: str) -> list[str]:
        entry = self._docs.get((collection, source_id))
        return list(entry[1].pages_alnum) if entry else []


class ScriptedLLM:
    """A ``StructuredLLM`` that answers from a script, so stage tests are deterministic and offline.

    ``script`` maps a step name ("translate", "route", ...) to a dict, a list of dicts (used in order, the last one
    repeats) or a callable ``(system, user) -> dict``. A value that is an ``Exception`` is raised. ``calls`` records
    every request, so tests can assert on the prompts.
    """

    def __init__(self, script: dict[str, Any] | None = None) -> None:
        self.script = script or {}
        self.calls: list[dict[str, Any]] = []

    def structured(
        self, *, system: str, user: str, schema: dict[str, Any], step: str, answer: bool = False
    ) -> dict[str, Any]:
        self.calls.append({"step": step, "system": system, "user": user, "schema": schema, "answer": answer})
        if step not in self.script:
            raise ProviderError(f"ScriptedLLM has no script for step {step!r}")
        item = self.script[step]
        if isinstance(item, list):
            used = sum(1 for c in self.calls if c["step"] == step) - 1
            item = item[min(used, len(item) - 1)]
        if callable(item):
            item = item(system, user)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, dict)
        return item

    def steps(self) -> list[str]:
        return [c["step"] for c in self.calls]


def with_hashes(
    source: IndexedSource, *, content_hash: str | None = None, pipeline_hash: str | None = None
) -> IndexedSource:
    return replace(
        source, content_hash=content_hash or source.content_hash, pipeline_hash=pipeline_hash or source.pipeline_hash
    )


def parent_ids(hits: list[ParentHit]) -> list[str]:
    return [h.parent.doc_id for h in hits]
