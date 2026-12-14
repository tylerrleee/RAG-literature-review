"""The ``DocumentStore`` contract, run against every implementation.

``tests/unit/test_fake_store.py`` runs it on ``FakeStore`` (offline). ``tests/integration/test_postgres_store.py`` runs it
on ``PostgresStore``. If the two ever disagree, the fake is wrong and the e2e tests that use it prove nothing.
Subclasses provide the fixtures ``store`` and ``collection``.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from rag_lit.domain.models import Child, IndexedSource, Parent, SearchFilter, SourceMeta
from rag_lit.errors import IndexMismatchError, StoreError
from rag_lit.providers.fakes import HashingEmbeddings
from rag_lit.store.base import DocumentStore, SearchParams
from tests.fakes import parent_ids

EMB = HashingEmbeddings(dim=1024)
FINGERPRINT = EMB.fingerprint()
PARAMS = SearchParams(dense_top_k=40, keyword_top_k=40, rrf_k=60, hnsw_ef_search=100)

Item = tuple[str, str, str, str, list[tuple[str, str]]]  # doc_id, item_type, label, heading, [(child_kind, text)]


def build_source(
    source_id: str, items: list[Item], *, year: int | None = 2022, content_hash: str = "c1", pipeline_hash: str = "p1"
) -> IndexedSource:
    parents: list[Parent] = []
    children: list[Child] = []
    for doc_id, item_type, label, heading, kids in items:
        parents.append(
            Parent(
                doc_id=doc_id, source_id=source_id, item_type=item_type, label=label, year=year,  # type: ignore[arg-type]
                page_start=1, page_end=1, heading_path=heading, page_content=" ".join(t for _, t in kids),
                metadata={"title": f"Paper {source_id}"},
            )
        )  # fmt: skip
        for n, (kind, text) in enumerate(kids):
            children.append(
                Child(
                    child_id=f"{doc_id}:{kind}:{n}", doc_id=doc_id, source_id=source_id, item_type=item_type,  # type: ignore[arg-type]
                    label=label, year=year, page_start=1, page_end=1, heading_path=heading, child_kind=kind, content=text,
                )
            )  # fmt: skip
    meta = SourceMeta(title=f"Paper {source_id}", year=year, venue="TestConf")
    return IndexedSource(
        source_id, content_hash, pipeline_hash, meta, ["page one", "page two"], parents, children,
        EMB.embed_documents([c.content for c in children]),
    )  # fmt: skip


def alpha(**kw: object) -> IndexedSource:
    return build_source(
        "alpha",
        [
            ("a-sec1", "section", "", "Alpha > Intro", [("chunk", "corpus recorded in a studio with eleven signers")]),
            (
                "a-tab1", "table", "Table 1", "Alpha > Statistics",
                [("caption", "Table 1: comparison of continuous corpora hours signers"), ("header", "Columns: dataset hours signers fps")],
            ),
            ("a-sec2", "section", "", "Alpha > Annotation", [("chunk", "expert annotators reached kappa agreement")]),
        ],
        **kw,  # type: ignore[arg-type]
    )  # fmt: skip


def beta(**kw: object) -> IndexedSource:
    return build_source(
        "beta",
        [
            ("b-sec1", "section", "", "Beta > Study", [("chunk", "deaf participants rated avatar comprehension")]),
            (
                "b-tab2", "table", "Table 2", "Beta > Results",
                [("caption", "Table 2: comprehension scores by condition"), ("header", "Columns: condition participants score")],
            ),
        ],
        year=2024,
        **kw,  # type: ignore[arg-type]
    )  # fmt: skip


class StoreContract:
    # ---- index provenance --------------------------------------------------------------------------------------

    def test_check_index_registers_once_and_rejects_another_embedder(
        self, store: DocumentStore, collection: str
    ) -> None:
        store.check_index(collection, FINGERPRINT)
        store.check_index(collection, FINGERPRINT)  # same embedder: fine, repeatedly
        for other in (
            replace(FINGERPRINT, embedder_revision="2"),
            replace(FINGERPRINT, embedder_repo="other/model"),
            replace(FINGERPRINT, embedding_dim=768),
        ):
            with pytest.raises(IndexMismatchError):
                store.check_index(collection, other)

    def test_a_mismatch_in_one_collection_does_not_block_another(self, store: DocumentStore, collection: str) -> None:
        store.check_index(collection, FINGERPRINT)
        other = collection + "-b"
        store.check_index(other, replace(FINGERPRINT, embedder_revision="2"))
        store.drop_collection(other)

    # ---- registry and replace ----------------------------------------------------------------------------------

    def test_replace_creates_then_increments_the_version(self, store: DocumentStore, collection: str) -> None:
        assert store.get_state(collection, "alpha") is None
        first = store.replace_source(collection, alpha(), expected_version=0)
        second = store.replace_source(collection, alpha(content_hash="c2"), expected_version=1)
        assert (first.version, second.version) == (1, 2)
        state = store.get_state(collection, "alpha")
        assert state is not None and (state.content_hash, state.pipeline_hash, state.version) == ("c2", "p1", 2)
        assert [s.source_id for s in store.list_states(collection)] == ["alpha"]

    def test_replace_removes_the_old_rows(self, store: DocumentStore, collection: str) -> None:
        store.replace_source(collection, alpha(), expected_version=0)
        smaller = build_source("alpha", [("a-new", "section", "", "Alpha > New", [("chunk", "only one section now")])])
        store.replace_source(collection, smaller, expected_version=1)
        hits = store.hybrid_search(
            collection, query_vector=EMB.embed_query("corpus"), keywords="", filter=SearchFilter(), k=10, params=PARAMS
        )
        assert parent_ids(hits) == ["a-new"]

    def test_a_stale_expected_version_fails_and_changes_nothing(self, store: DocumentStore, collection: str) -> None:
        store.replace_source(collection, alpha(), expected_version=0)
        with pytest.raises(StoreError, match="changed"):
            store.replace_source(collection, alpha(content_hash="c2"), expected_version=0)
        state = store.get_state(collection, "alpha")
        assert state is not None and state.content_hash == "c1"

    def test_a_failed_replace_leaves_the_previous_version_intact(self, store: DocumentStore, collection: str) -> None:
        store.replace_source(collection, alpha(), expected_version=0)
        broken = alpha(content_hash="c2")
        broken = replace(
            broken,
            children=[*broken.children, broken.children[0]],
            embeddings=[*broken.embeddings, broken.embeddings[0]],
        )
        with pytest.raises(StoreError):  # duplicate child id, found after some rows were written
            store.replace_source(collection, broken, expected_version=1)
        state = store.get_state(collection, "alpha")
        assert state is not None and (state.content_hash, state.version) == ("c1", 1)
        assert store.count_matching(collection, SearchFilter()) == 4

    def test_a_wrong_embedding_width_is_rejected_before_any_write(self, store: DocumentStore, collection: str) -> None:
        source = alpha()
        bad = replace(source, embeddings=[v[:10] for v in source.embeddings])
        with pytest.raises(StoreError, match="width"):
            store.replace_source(collection, bad, expected_version=0)
        assert store.get_state(collection, "alpha") is None

    def test_delete_source(self, store: DocumentStore, collection: str) -> None:
        store.replace_source(collection, alpha(), expected_version=0)
        assert store.delete_source(collection, "alpha") is True
        assert store.delete_source(collection, "alpha") is False
        assert store.count_matching(collection, SearchFilter()) == 0

    # ---- search ------------------------------------------------------------------------------------------------

    def _both(self, store: DocumentStore, collection: str) -> None:
        store.replace_source(collection, alpha(), expected_version=0)
        store.replace_source(collection, beta(), expected_version=0)

    def test_dense_search_ranks_the_closest_parent_first(self, store: DocumentStore, collection: str) -> None:
        self._both(store, collection)
        hits = store.hybrid_search(
            collection, query_vector=EMB.embed_query("deaf participants rated avatar comprehension"),
            keywords="", filter=SearchFilter(), k=3, params=PARAMS,
        )  # fmt: skip
        assert parent_ids(hits)[0] == "b-sec1"
        assert hits[0].child_kind == "chunk" and hits[0].parent.source_id == "beta"
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_each_parent_appears_once_and_k_counts_parents(self, store: DocumentStore, collection: str) -> None:
        self._both(store, collection)
        everything = store.hybrid_search(
            collection, query_vector=EMB.embed_query("comparison corpora hours signers"), keywords="",
            filter=SearchFilter(), k=10, params=PARAMS,
        )  # fmt: skip
        assert sorted(parent_ids(everything)) == [
            "a-sec1",
            "a-sec2",
            "a-tab1",
            "b-sec1",
            "b-tab2",
        ]  # 7 children, 5 parents
        assert (
            parent_ids(everything)[0] == "a-tab1"
        )  # two children (caption, header) of the table; the parent counts once
        limited = store.hybrid_search(
            collection, query_vector=EMB.embed_query("comparison corpora hours signers"), keywords="",
            filter=SearchFilter(), k=2, params=PARAMS,
        )  # fmt: skip
        assert len(limited) == 2

    @pytest.mark.parametrize(
        "search_filter, expected",
        [
            (SearchFilter(source_ids=("alpha",)), {"a-sec1", "a-tab1", "a-sec2"}),
            (SearchFilter(item_types=("table",)), {"a-tab1", "b-tab2"}),
            (SearchFilter(labels=("Table 2",)), {"b-tab2"}),
            (SearchFilter(year_min=2023), {"b-sec1", "b-tab2"}),
            (SearchFilter(year_max=2022), {"a-sec1", "a-tab1", "a-sec2"}),
            (SearchFilter(source_ids=("beta",), item_types=("table",)), {"b-tab2"}),
            (SearchFilter(source_ids=("alpha", "beta"), year_min=2023, year_max=2024), {"b-sec1", "b-tab2"}),
        ],
    )
    def test_metadata_filters(
        self, store: DocumentStore, collection: str, search_filter: SearchFilter, expected: set[str]
    ) -> None:
        self._both(store, collection)
        hits = store.hybrid_search(
            collection,
            query_vector=EMB.embed_query("signers participants"),
            keywords="",
            filter=search_filter,
            k=10,
            params=PARAMS,
        )
        assert set(parent_ids(hits)) == expected
        assert store.count_matching(collection, search_filter) >= len(expected)

    def test_keywords_add_a_parent_that_the_dense_list_missed(self, store: DocumentStore, collection: str) -> None:
        self._both(store, collection)
        narrow = SearchParams(dense_top_k=1, keyword_top_k=40, rrf_k=60, hnsw_ef_search=100)
        query = EMB.embed_query("deaf participants rated avatar comprehension")
        dense_only = store.hybrid_search(
            collection, query_vector=query, keywords="", filter=SearchFilter(), k=10, params=narrow
        )
        fused = store.hybrid_search(
            collection, query_vector=query, keywords="kappa", filter=SearchFilter(), k=10, params=narrow
        )
        assert parent_ids(dense_only) == ["b-sec1"]  # one child in the dense list, no keyword list
        assert set(parent_ids(fused)) == {"b-sec1", "a-sec2"}  # "kappa" is only in a-sec2

    def test_every_keyword_must_match(self, store: DocumentStore, collection: str) -> None:
        self._both(store, collection)
        narrow = SearchParams(dense_top_k=1, keyword_top_k=40, rrf_k=60, hnsw_ef_search=100)
        query = EMB.embed_query("deaf participants rated avatar comprehension")
        hits = store.hybrid_search(
            collection, query_vector=query, keywords="kappa avatar", filter=SearchFilter(), k=10, params=narrow
        )
        assert parent_ids(hits) == ["b-sec1"]  # no child holds both words, so the keyword list is empty

    def test_collections_are_isolated(self, store: DocumentStore, collection: str) -> None:
        other = collection + "-other"
        store.replace_source(collection, alpha(), expected_version=0)
        store.replace_source(other, beta(), expected_version=0)
        try:
            assert [s.source_id for s in store.list_states(collection)] == ["alpha"]
            hits = store.hybrid_search(
                collection,
                query_vector=EMB.embed_query("participants"),
                keywords="",
                filter=SearchFilter(),
                k=10,
                params=PARAMS,
            )
            assert all(h.parent.source_id == "alpha" for h in hits)
            assert store.get_state(other, "alpha") is None
        finally:
            store.drop_collection(other)

    # ---- counts, catalog, pages --------------------------------------------------------------------------------

    def test_entity_sources_counts_children_per_source(self, store: DocumentStore, collection: str) -> None:
        self._both(store, collection)
        assert store.entity_sources(collection, "signers") == {"alpha": 3}  # chunk + caption + header
        assert store.entity_sources(collection, "tablecomprehension") == {}
        assert store.entity_sources(collection, "") == {}
        assert store.entity_sources(collection, "participants") == {"beta": 2}

    def test_catalog_counts_and_label_order(self, store: DocumentStore, collection: str) -> None:
        self._both(store, collection)
        catalog = store.catalog(collection)
        assert catalog.source_ids == ["alpha", "beta"]
        alpha_entry = catalog.sources[0]
        assert alpha_entry.counts == {"section": 2, "table": 1, "figure": 0}
        assert alpha_entry.labels == ["Table 1"] and catalog.sources[1].labels == ["Table 2"]
        assert (alpha_entry.title, alpha_entry.year, alpha_entry.venue) == ("Paper alpha", 2022, "TestConf")
        assert "Table 1" in catalog.card() and "alpha" in catalog.card()

    def test_page_texts_round_trip(self, store: DocumentStore, collection: str) -> None:
        store.replace_source(collection, alpha(), expected_version=0)
        assert store.page_texts(collection, "alpha") == ["page one", "page two"]
        assert store.page_texts(collection, "missing") == []
