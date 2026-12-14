from __future__ import annotations

import psycopg
import pytest

from rag_lit.domain.models import SearchFilter
from rag_lit.errors import StoreError
from rag_lit.store import migrate
from rag_lit.store.base import SearchParams
from rag_lit.store.postgres import PostgresStore, filter_sql, vector_literal
from tests.contract import EMB, PARAMS, StoreContract, alpha, beta, build_source


class TestPostgresStoreContract(StoreContract):
    @pytest.fixture
    def store(self, pg_store: PostgresStore) -> PostgresStore:
        return pg_store

    @pytest.fixture
    def collection(self, pg_collection: str) -> str:
        return pg_collection


def test_migrations_apply_once_and_the_second_run_is_a_no_op(pg_url: str) -> None:
    assert migrate.migrate(pg_url) == []
    with psycopg.connect(pg_url) as conn:
        versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
    assert versions == ["0001_init"]


def test_the_schema_has_the_expected_indexes(pg_url: str) -> None:
    with psycopg.connect(pg_url) as conn:
        names = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'children'")}
    assert {"children_embedding_hnsw", "children_content_tsv_gin", "children_filter_idx"} <= names


def test_deleting_a_paper_cascades_to_parents_and_children(
    pg_store: PostgresStore, pg_collection: str, pg_url: str
) -> None:
    pg_store.replace_source(pg_collection, alpha(), expected_version=0)
    pg_store.delete_source(pg_collection, "alpha")
    with psycopg.connect(pg_url) as conn:
        counts = [
            conn.execute(f"SELECT count(*) FROM {t} WHERE collection = %s", [pg_collection]).fetchone()[0]
            for t in ("parents", "children")
        ]  # type: ignore[index,arg-type]
    assert counts == [0, 0]


def test_the_hnsw_settings_are_transaction_local(pg_store: PostgresStore, pg_collection: str, pg_url: str) -> None:
    pg_store.replace_source(pg_collection, beta(), expected_version=0)
    params = SearchParams(hnsw_ef_search=77)
    pg_store.hybrid_search(
        pg_collection, query_vector=EMB.embed_query("avatar"), keywords="", filter=SearchFilter(), k=3, params=params
    )
    with psycopg.connect(
        pg_url
    ) as conn:  # a new connection never sees the value: set_config(..., true) ended with the transaction
        assert conn.execute("SELECT current_setting('hnsw.ef_search', true)").fetchone()[0] != "77"  # type: ignore[index]


def test_a_search_with_filters_still_returns_k_parents_when_the_filter_is_selective(
    pg_store: PostgresStore, pg_collection: str
) -> None:
    distractors = [
        (f"n-{i}", "section", "", f"Noise > S{i}", [("chunk", f"deaf participants rated avatar comprehension {i}")])
        for i in range(120)
    ]
    targets = [
        (f"b-{i}", "section", "", f"Beta > S{i}", [("chunk", f"unrelated basalt geology sample record {i}")])
        for i in range(3)
    ]
    pg_store.replace_source(pg_collection, build_source("noise", distractors), expected_version=0)
    pg_store.replace_source(pg_collection, build_source("beta", targets, year=2024), expected_version=0)
    narrow = SearchParams(dense_top_k=10, keyword_top_k=10, rrf_k=60, hnsw_ef_search=16)
    hits = pg_store.hybrid_search(
        pg_collection,
        query_vector=EMB.embed_query("deaf participants rated avatar comprehension"),
        keywords="",
        filter=SearchFilter(source_ids=("beta",)),
        k=3,
        params=narrow,
    )
    assert len(hits) == 3 and {h.parent.source_id for h in hits} == {"beta"}


def test_an_unreachable_database_raises_store_error() -> None:
    store = PostgresStore("postgresql://localhost:1/none?connect_timeout=1")
    with pytest.raises(StoreError):
        store.get_state("c", "s")


def test_filter_sql_builds_parameterised_conditions() -> None:
    sql, params = filter_sql(SearchFilter(source_ids=("a",), labels=("Table 1",), year_min=2020))
    assert sql == " AND source_id = ANY(%(f_source_ids)s) AND label = ANY(%(f_labels)s) AND year >= %(f_year_min)s"
    assert params == {"f_source_ids": ["a"], "f_labels": ["Table 1"], "f_year_min": 2020}
    assert filter_sql(SearchFilter()) == ("", {})


def test_vector_literal_is_a_pgvector_text_value() -> None:
    assert vector_literal([1.0, 0.5, -0.25]) == "[1,0.5,-0.25]"


def test_iterative_scan_is_used_when_pgvector_supports_it(pg_store: PostgresStore, pg_collection: str) -> None:
    pg_store.replace_source(pg_collection, beta(), expected_version=0)
    pg_store.hybrid_search(
        pg_collection, query_vector=EMB.embed_query("avatar"), keywords="", filter=SearchFilter(), k=3, params=PARAMS
    )
    assert pg_store._iterative_scan is True  # the test database has pgvector >= 0.8 (scripts/setup.sh builds 0.8.7)
