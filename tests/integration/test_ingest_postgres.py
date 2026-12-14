"""The ingest pipeline against real Postgres: S2 M9a, M9b and M9d on the smoke corpus."""

from __future__ import annotations

import shutil
from pathlib import Path

import psycopg
import pytest

from rag_lit.domain.models import SearchFilter
from rag_lit.errors import IndexMismatchError
from rag_lit.ingestion.pipeline import ingest
from rag_lit.providers.fakes import HashingEmbeddings
from rag_lit.store.base import SearchParams
from rag_lit.store.postgres import PostgresStore
from tests.conftest import make_settings

SMOKE = Path(__file__).parents[1] / "fixtures" / "smoke_corpus"


def test_ingest_counts_idempotency_and_a_known_table(
    pg_store: PostgresStore, pg_collection: str, pg_url: str, tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    shutil.copytree(SMOKE, corpus)
    embedder, settings = HashingEmbeddings(), make_settings()

    first = ingest(pg_store, embedder, settings, corpus_root=corpus, collection=pg_collection)
    assert len(first.added) == 3

    # M9a: rows in Postgres match what was built, and every child has its full-text vector
    with psycopg.connect(pg_url) as conn:
        children, tsv = conn.execute(
            "SELECT count(*), count(content_tsv) FROM children WHERE collection = %s", [pg_collection]
        ).fetchone()  # type: ignore[misc]
        parents = conn.execute("SELECT count(*) FROM parents WHERE collection = %s", [pg_collection]).fetchone()[0]  # type: ignore[index]
    assert children == tsv > 0 and parents > 0 and children >= parents

    # M9b: a second run adds, updates and deletes nothing, and embeds nothing
    second = ingest(pg_store, embedder, settings, corpus_root=corpus, collection=pg_collection, prune=True)
    assert (second.added, second.updated, second.deleted) == ([], [], []) and second.embedded_children == 0

    # M9d: the hybrid query finds the known table
    hits = pg_store.hybrid_search(
        pg_collection,
        query_vector=embedder.embed_query("existing ASL corpora: hours and number of signers"),
        keywords="signers",
        filter=SearchFilter(),
        k=5,
        params=SearchParams(),
    )
    assert any(h.parent.label == "Table 1" and h.parent.source_id == "alpha-signs-dataset" for h in hits)

    catalog = pg_store.catalog(pg_collection)
    assert {s.source_id: s.labels for s in catalog.sources}["beta-avatar-study"] == ["Table 2"]
    assert len(pg_store.page_texts(pg_collection, "alpha-signs-dataset")) == 3


def test_changing_the_embedder_fails_closed(pg_store: PostgresStore, pg_collection: str, tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    shutil.copytree(SMOKE, corpus)
    ingest(pg_store, HashingEmbeddings(), make_settings(), corpus_root=corpus, collection=pg_collection)
    with pytest.raises(IndexMismatchError, match="db reset"):
        ingest(pg_store, HashingEmbeddings(revision="2"), make_settings(), corpus_root=corpus, collection=pg_collection)
