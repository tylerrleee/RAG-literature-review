"""The storage contract. ``PostgresStore`` implements it; ``tests/fakes.py::FakeStore`` implements it with the same semantics.

Contract rules (``tests/contract.py`` checks every one against both implementations):

- ``check_index`` registers the embedder on first use and raises ``IndexMismatchError`` when a later call names another
  embedder or vector width. It never rewrites an existing record.
- ``replace_source`` swaps a paper's registry row, parents and children as one unit. If it fails, the previous version is
  intact. ``expected_version`` is an optimistic lock: the caller read version ``v`` before it embedded the paper, and the
  replace fails with ``StoreError`` if another writer changed the paper since (0 means "the paper must not exist").
- A paper's rows exist only in one ``collection``; collections never see each other.
- ``hybrid_search`` returns parents, best child first, at most ``k``, each parent once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from rag_lit.domain.models import Catalog, IndexedSource, Modality, Parent, SearchFilter


@dataclass(frozen=True)
class IndexFingerprint:
    embedder_repo: str
    embedder_revision: str
    embedding_dim: int


@dataclass(frozen=True)
class DocumentState:
    source_id: str
    content_hash: str
    pipeline_hash: str
    version: int


@dataclass(frozen=True)
class SearchParams:
    dense_top_k: int = 40
    keyword_top_k: int = 40
    rrf_k: int = 60
    hnsw_ef_search: int = 100


@dataclass
class ParentHit:
    parent: Parent
    score: float
    child_kind: str


class DocumentStore(Protocol):
    def check_index(self, collection: str, fingerprint: IndexFingerprint) -> None: ...

    def get_state(self, collection: str, source_id: str) -> DocumentState | None: ...

    def list_states(self, collection: str) -> list[DocumentState]: ...

    def replace_source(self, collection: str, source: IndexedSource, *, expected_version: int) -> DocumentState: ...

    def delete_source(self, collection: str, source_id: str) -> bool: ...

    def drop_collection(self, collection: str) -> None: ...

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
    ) -> list[ParentHit]: ...

    def count_matching(self, collection: str, filter: SearchFilter, modality: Modality = "text") -> int: ...

    def entity_sources(self, collection: str, entity_norm: str, modality: Modality = "text") -> dict[str, int]:
        """Children per source whose text contains ``entity_norm`` (lowercase letters and digits, spaces removed)."""
        ...

    def catalog(self, collection: str) -> Catalog: ...

    def page_texts(self, collection: str, source_id: str) -> list[str]: ...
