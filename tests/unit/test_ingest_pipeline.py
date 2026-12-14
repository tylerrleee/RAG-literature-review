"""Ingestion contract: idempotency, change detection, prune, failure isolation, fail-closed provenance."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rag_lit.domain.models import SearchFilter
from rag_lit.errors import IndexMismatchError, IngestionError
from rag_lit.ingestion.describe import DescriptionCache
from rag_lit.ingestion.pipeline import ingest, pipeline_hash
from rag_lit.providers.fakes import HashingEmbeddings
from rag_lit.store.base import SearchParams
from tests.conftest import make_settings
from tests.fakes import FakeStore

SMOKE = Path(__file__).parents[1] / "fixtures" / "smoke_corpus"
COLLECTION = "text2sign-lit"


class CountingEmbeddings(HashingEmbeddings):
    def __init__(self, **kw: object) -> None:
        super().__init__(**kw)  # type: ignore[arg-type]
        self.documents_embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    shutil.copytree(SMOKE, root)
    return root


def run(store: FakeStore, embedder: HashingEmbeddings, corpus: Path, **kw: object):  # type: ignore[no-untyped-def]
    return ingest(store, embedder, make_settings(), corpus_root=corpus, **kw)  # type: ignore[arg-type]


def test_first_run_adds_every_paper_and_builds_the_catalog(corpus: Path) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    report = run(store, embedder, corpus)
    assert sorted(report.added) == ["alpha-signs-dataset", "beta-avatar-study", "gamma-hand-model"]
    assert report.embedded_children == embedder.documents_embedded > 0
    catalog = store.catalog(COLLECTION)
    by_id = {s.source_id: s for s in catalog.sources}
    assert by_id["alpha-signs-dataset"].labels == ["Table 1"]
    assert by_id["beta-avatar-study"].labels == ["Table 2"]
    assert by_id["gamma-hand-model"].labels == ["Untitled table 1"]
    assert by_id["alpha-signs-dataset"].counts["table"] == 1 and by_id["alpha-signs-dataset"].counts["section"] >= 3


def test_second_run_is_a_no_op_and_costs_no_embedding_calls(corpus: Path) -> None:
    """S2 M9b: a second run adds, updates and deletes nothing."""
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    embedded_before = embedder.documents_embedded
    report = run(store, embedder, corpus, prune=True)
    assert (report.added, report.updated, report.deleted) == ([], [], [])
    assert len(report.unchanged) == 3
    assert embedder.documents_embedded == embedded_before


def test_only_the_changed_paper_is_re_embedded(corpus: Path) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    path = corpus / "beta-avatar-study" / "beta-avatar-study.md"
    path.write_text(
        path.read_text()
        + "\n## 5 Limits\n\nThe sample was small and drawn from one city only, which limits what we can say.\n"
    )
    embedded_before = embedder.documents_embedded
    report = run(store, embedder, corpus)
    assert (report.updated, report.added) == (["beta-avatar-study"], [])
    assert 0 < embedder.documents_embedded - embedded_before < embedded_before
    state = store.get_state(COLLECTION, "beta-avatar-study")
    assert state is not None and state.version == 2
    other = store.get_state(COLLECTION, "alpha-signs-dataset")
    assert other is not None and other.version == 1


def test_a_chunking_change_re_indexes_everything(corpus: Path) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    settings = make_settings(retrieval={"child_chunk_chars": 400, "child_overlap": 50})
    report = ingest(store, embedder, settings, corpus_root=corpus)
    assert len(report.updated) == 3
    assert pipeline_hash(settings, embedder) != pipeline_hash(make_settings(), embedder)


def test_a_cached_table_description_becomes_a_summary_child(corpus: Path, tmp_path: Path) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    table_id = next(
        p.doc_id for p in store._docs[(COLLECTION, "alpha-signs-dataset")][1].parents if p.item_type == "table"
    )
    cache = tmp_path / "descriptions"
    cache.mkdir()
    (cache / f"{table_id}.txt").write_text("Compares three ASL corpora by hours and signers.\n")
    report = run(store, embedder, corpus, descriptions=DescriptionCache(cache))
    assert report.updated == ["alpha-signs-dataset"]
    source = store._docs[(COLLECTION, "alpha-signs-dataset")][1]
    assert any(c.child_kind == "summary" for c in source.children)
    parent = next(p for p in source.parents if p.doc_id == table_id)
    assert parent.metadata["description"].startswith("Compares three")
    assert "Compares three" not in parent.page_content


def test_prune_deletes_a_paper_whose_folder_is_gone_only_when_asked(corpus: Path) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    shutil.rmtree(corpus / "gamma-hand-model")
    assert run(store, embedder, corpus).deleted == []
    assert store.get_state(COLLECTION, "gamma-hand-model") is not None
    assert run(store, embedder, corpus, prune=True).deleted == ["gamma-hand-model"]
    assert store.get_state(COLLECTION, "gamma-hand-model") is None


def test_a_broken_bundle_is_reported_and_its_old_index_survives_prune(corpus: Path) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    (corpus / "alpha-signs-dataset" / "assets" / "meta" / "text.txt").unlink()
    report = run(store, embedder, corpus, prune=True)
    assert list(report.failed) == ["alpha-signs-dataset"] and "missing" in report.failed["alpha-signs-dataset"]
    assert report.deleted == [] and store.get_state(COLLECTION, "alpha-signs-dataset") is not None
    assert sorted(report.unchanged) == ["beta-avatar-study", "gamma-hand-model"]


@pytest.mark.parametrize(
    "rel_path, content",
    [
        ("assets/meta/metadata.json", b"{broken json"),
        ("assets/meta/marker_meta.json", b"[]"),
        ("assets/meta/marker_meta.json", b'{"table_of_contents": "bad"}'),
        ("alpha-signs-dataset.md", b"\xff\xfe"),
    ],
)
def test_corrupt_bundle_files_are_isolated_instead_of_aborting_ingest(
    corpus: Path, rel_path: str, content: bytes
) -> None:
    store, embedder = FakeStore(), CountingEmbeddings()
    (corpus / "alpha-signs-dataset" / rel_path).write_bytes(content)
    report = run(store, embedder, corpus, prune=True)
    assert list(report.failed) == ["alpha-signs-dataset"]
    assert "unreadable" in report.failed["alpha-signs-dataset"]
    assert sorted(report.added) == ["beta-avatar-study", "gamma-hand-model"]


def test_another_embedder_fails_closed_before_anything_is_written(corpus: Path) -> None:
    store = FakeStore()
    run(store, CountingEmbeddings(), corpus)
    with pytest.raises(IndexMismatchError):
        run(store, CountingEmbeddings(revision="2"), corpus)


def test_a_missing_corpus_folder_is_an_ingestion_error(tmp_path: Path) -> None:
    with pytest.raises(IngestionError):
        run(FakeStore(), CountingEmbeddings(), tmp_path / "nope")


def test_the_indexed_papers_answer_the_s2_m9d_query_and_keep_page_texts(corpus: Path) -> None:
    """S2 M9d, on the smoke corpus: 'comparison of corpora, hours, signers' finds AlphaSigns Table 1 in the top 5."""
    store, embedder = FakeStore(), CountingEmbeddings()
    run(store, embedder, corpus)
    hits = store.hybrid_search(
        COLLECTION,
        query_vector=embedder.embed_query("existing ASL corpora: hours and number of signers"),
        keywords="signers",
        filter=SearchFilter(),
        k=5,
        params=SearchParams(),
    )
    table = next((h.parent for h in hits if h.parent.label == "Table 1"), None)
    assert table is not None and table.source_id == "alpha-signs-dataset" and table.page_start == 2
    pages = store.page_texts(COLLECTION, "alpha-signs-dataset")
    assert (len(pages) == 3 and "alphasigns80" in pages[1]) or "80" in pages[1]
