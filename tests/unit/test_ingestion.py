"""Ports of the S2 M1–M3 and M6 checks, plus the edge cases that the checks did not cover."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rag_lit.domain.models import Child, SourceBundle
from rag_lit.errors import IngestionError
from rag_lit.ingestion.bundle import compute_heading_pages, discover_bundles, load_bundle
from rag_lit.ingestion.children import build_parents_and_children, check_parents_and_children
from rag_lit.ingestion.describe import DescriptionCache, NoDescriptions
from rag_lit.ingestion.sections import split_long, split_sections
from rag_lit.ingestion.tables import assign_captions, extract_tables, find_table_blocks, vote_caption_side

SMOKE = Path(__file__).parents[1] / "fixtures" / "smoke_corpus"


@pytest.fixture(scope="module")
def sources() -> dict[str, SourceBundle]:
    return {p.name: load_bundle(p) for p in discover_bundles(SMOKE)}


# ---- M1 sources -------------------------------------------------------------------------------------------------


def test_discover_finds_the_three_smoke_bundles() -> None:
    assert [p.name for p in discover_bundles(SMOKE)] == ["alpha-signs-dataset", "beta-avatar-study", "gamma-hand-model"]


def test_discover_rejects_a_missing_root(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="not a folder"):
        discover_bundles(tmp_path / "nope")


def test_load_bundle_reads_metadata(sources: dict[str, SourceBundle]) -> None:
    alpha = sources["alpha-signs-dataset"]
    assert (alpha.year, alpha.venue, alpha.arxiv_id) == (2022, "TestConf 2022", "2201.00001")
    assert alpha.authors == ["Ada Alpha", "Bo Beta"]
    assert len(alpha.pages) == 3


@pytest.mark.parametrize(
    "missing",
    ["assets/meta/text.txt", "assets/meta/metadata.json", "assets/meta/marker_meta.json", "alpha-signs-dataset.md"],
)
def test_incomplete_bundle_names_the_missing_file(missing: str, tmp_path: Path) -> None:
    copy = tmp_path / "alpha-signs-dataset"
    shutil.copytree(SMOKE / "alpha-signs-dataset", copy)
    (copy / missing).unlink()
    with pytest.raises(IngestionError, match="missing"):
        load_bundle(copy)


def test_a_one_page_bundle_is_rejected(tmp_path: Path) -> None:
    copy = tmp_path / "alpha-signs-dataset"
    shutil.copytree(SMOKE / "alpha-signs-dataset", copy)
    (copy / "assets/meta/text.txt").write_text("only one page")
    with pytest.raises(IngestionError, match="2 pages"):
        load_bundle(copy)


def test_heading_pages_follow_the_toc(sources: dict[str, SourceBundle]) -> None:
    pages = {h.text: (h.page, h.matched) for h in sources["alpha-signs-dataset"].heading_pages}
    assert pages["3 Dataset Statistics"] == (2, True)
    assert pages["References"] == (3, True)
    assert all(matched for _, matched in pages.values())


def test_a_heading_without_a_toc_entry_inherits_the_previous_page() -> None:
    toc = [{"title": "Intro", "page_id": 4}]
    pages = compute_heading_pages("# Intro\n\n## Unlisted\n", toc)
    assert [(h.page, h.matched) for h in pages] == [(5, True), (5, False)]


# ---- M2 tables --------------------------------------------------------------------------------------------------


def test_alpha_table_has_label_caption_page_and_rows(sources: dict[str, SourceBundle]) -> None:
    extracted = extract_tables(sources["alpha-signs-dataset"])
    (table,) = extracted.tables
    assert extracted.caption_side == "above"
    assert (table.label, table.page_start, table.flags) == ("Table 1", 2, [])
    assert table.caption == "Table 1. Comparison of continuous ASL corpora."
    assert table.rows[0] == ["Dataset", "Hours", "Signers", "Frame rate (fps)"]
    assert ["AlphaSigns", "80", "11", "30"] in table.rows
    assert table.heading_path.endswith("3 Dataset Statistics")
    assert "[Table 1: separate item]" in extracted.markdown_no_tables
    assert "|---|" not in extracted.markdown_no_tables


def test_beta_caption_sits_below_the_table(sources: dict[str, SourceBundle]) -> None:
    extracted = extract_tables(sources["beta-avatar-study"])
    assert extracted.caption_side == "below"
    assert [(t.label, t.page_start) for t in extracted.tables] == [("Table 2", 2)]


def test_untitled_table_is_flagged_and_an_algorithm_bar_is_not_a_table(sources: dict[str, SourceBundle]) -> None:
    extracted = extract_tables(sources["gamma-hand-model"])
    (table,) = extracted.tables
    assert table.label == "Untitled table 1" and "no caption" in table.flags
    assert "| for each frame t do" in extracted.markdown_no_tables  # no separator row: stays in the text


def test_every_smoke_table_has_a_header_one_row_and_a_unique_label(sources: dict[str, SourceBundle]) -> None:
    """S2 M2 check."""
    for source in sources.values():
        tables = extract_tables(source).tables
        assert all(len(t.rows) >= 2 for t in tables)
        assert len({t.label for t in tables}) == len(tables)


def test_table_doc_ids_are_stable_across_runs(sources: dict[str, SourceBundle]) -> None:
    first = [t.doc_id for t in extract_tables(sources["alpha-signs-dataset"]).tables]
    second = [t.doc_id for t in extract_tables(sources["alpha-signs-dataset"]).tables]
    assert first == second and len(first[0]) == 32


@pytest.mark.parametrize(
    "markdown, side",
    [
        ("Table 1. Above.\n| a |\n|---|\n| 1 |\n", "above"),
        ("| a |\n|---|\n| 1 |\nTable 1. Below.\n", "below"),
        ("| a |\n|---|\n| 1 |\nTable 1. Between.\n| b |\n|---|\n| 2 |\n", "either"),  # between two tables: no vote
        ("no tables here\n", "either"),
    ],
)
def test_caption_side_vote(markdown: str, side: str) -> None:
    assert vote_caption_side(markdown.splitlines())[0] == side


def test_a_caption_is_used_once_so_labels_do_not_shift() -> None:
    lines = "Table 1. First.\n| a |\n|---|\n| 1 |\n\n| b |\n|---|\n| 2 |\n".splitlines()
    blocks = find_table_blocks(lines)
    captions = assign_captions(lines, blocks, "above")
    assert list(captions.values()) == [0, None]


def test_a_pipe_run_without_a_separator_row_is_not_a_table() -> None:
    assert find_table_blocks(["| for x", "|   y", "text"]) == {}


# ---- M3 sections ------------------------------------------------------------------------------------------------


def test_sections_have_paths_pages_and_skips(sources: dict[str, SourceBundle]) -> None:
    source = sources["alpha-signs-dataset"]
    extracted = extract_tables(source)
    result = split_sections(source, extracted.markdown_no_tables, 1000)
    by_path = {s.heading_path: s for s in result.sections}
    assert "AlphaSigns: A Continuous ASL Corpus > Abstract" in by_path
    stats = next(s for p, s in by_path.items() if p.endswith("3 Dataset Statistics"))
    assert (stats.page_start, stats.part) == (2, "1/1")
    assert any(path.endswith("References") and reason == "skipped heading" for path, reason in result.skips)
    assert not any(p.endswith("References") for p in by_path)


def test_section_doc_ids_are_unique_and_none_exceeds_the_limit(sources: dict[str, SourceBundle]) -> None:
    """S2 M3 check."""
    for source in sources.values():
        result = split_sections(source, extract_tables(source).markdown_no_tables, 1000)
        assert len({s.doc_id for s in result.sections}) == len(result.sections)
        assert all(s.words <= 1000 for s in result.sections)


def test_text_before_the_first_heading_is_skipped_and_short_sections_too() -> None:
    source = SourceBundle(
        source_id="x",
        path=Path("x"),
        markdown="Preamble words here.\n\n# One\n\ntoo short\n",
        title="x",
        pages=["a", "b"],
    )
    result = split_sections(source, source.markdown, 1000)
    assert result.sections == []
    assert {reason for _, reason in result.skips} == {"no heading", "< 10 words"}


@pytest.mark.parametrize(
    "heading, should_skip",
    [
        ("References", True),
        ("7 References", True),
        ("IV. Acknowledgments", True),
        ("Acknowledgements", True),
        ("CCS Concepts", True),
        ("ACM Reference Format", True),
        ("Keywords", True),
        ("Keywords in Sign Language", False),
        ("References to Earlier Work", False),
        ("3.2 Acknowledging Limitations", False),
    ],
)
def test_skip_headings_skips_boilerplate_but_keeps_content_sections(heading: str, should_skip: bool) -> None:
    body = "This section contains enough meaningful words to exceed the minimum section word threshold cleanly."
    source = SourceBundle(
        source_id="x",
        path=Path("x"),
        markdown=f"# {heading}\n\n{body}\n",
        title="x",
        pages=["a", "b"],
    )
    result = split_sections(source, source.markdown, 1000)
    assert (len(result.sections) == 0) is should_skip
    if should_skip:
        assert result.skips == [(heading, "skipped heading")]


@pytest.mark.parametrize(
    "paragraph_words, limit, expected_parts",
    [
        ([400, 400, 400, 400, 400], 1000, [2, 2, 1]),  # three parts of at most 1000 words
        ([1500], 1000, [1]),  # one paragraph is never cut, even above the limit
        ([300], 1000, [1]),
        ([600, 600], 1000, [1, 1]),
    ],
)
def test_split_long_groups_paragraphs_without_cutting_one(
    paragraph_words: list[int], limit: int, expected_parts: list[int]
) -> None:
    text = "\n".join(" ".join(f"w{n}" for _ in range(count)) for n, count in enumerate(paragraph_words))
    parts = split_long(text, limit)
    assert [p.count("\n\n") + 1 for p in parts] == expected_parts
    assert all(len(p.split()) <= limit or "\n\n" not in p for p in parts)


# ---- M6 parents and children ------------------------------------------------------------------------------------


def _build(source: SourceBundle, descriptions: dict[str, str] | None = None) -> tuple[list, list]:  # type: ignore[type-arg]
    extracted = extract_tables(source)
    sections = split_sections(source, extracted.markdown_no_tables, 1000).sections
    return build_parents_and_children(
        source, sections, extracted.tables, descriptions or {}, chunk_chars=1200, overlap=150
    )


def test_every_child_has_a_parent_and_every_parent_a_child(sources: dict[str, SourceBundle]) -> None:
    for source in sources.values():
        parents, children = _build(source)
        assert {c.doc_id for c in children} == {p.doc_id for p in parents}


def test_section_children_start_with_the_heading_path(sources: dict[str, SourceBundle]) -> None:
    _, children = _build(sources["beta-avatar-study"])
    chunks = [c for c in children if c.child_kind == "chunk"]
    assert chunks and all(c.content.startswith(c.heading_path + "\n") for c in chunks)


def test_table_children_are_caption_and_header_without_a_cached_summary(sources: dict[str, SourceBundle]) -> None:
    _, children = _build(sources["alpha-signs-dataset"])
    kinds = sorted(c.child_kind for c in children if c.item_type == "table")
    assert kinds == ["caption", "header"]
    header = next(c for c in children if c.child_kind == "header")
    assert "Columns: Dataset | Hours | Signers | Frame rate (fps)" in header.content
    assert "Rows: AlphaSigns, OldSigns, WebSigns" in header.content


def test_generated_summary_is_a_child_and_metadata_but_never_parent_text(sources: dict[str, SourceBundle]) -> None:
    source = sources["alpha-signs-dataset"]
    table = extract_tables(source).tables[0]
    parents, children = _build(source, {table.doc_id: "Compares corpora by size."})
    summary = next(c for c in children if c.child_kind == "summary")
    parent = next(p for p in parents if p.doc_id == table.doc_id)
    assert "Compares corpora by size." in summary.content
    assert parent.metadata["description"] == "Compares corpora by size."
    assert "Compares corpora" not in parent.page_content
    assert parent.page_content.startswith("Table 1: Table 1. Comparison")


def test_parent_metadata_carries_the_source_record(sources: dict[str, SourceBundle]) -> None:
    parents, _ = _build(sources["alpha-signs-dataset"])
    assert all(p.metadata["origin"] == "library" and p.metadata["title"].startswith("AlphaSigns") for p in parents)


def test_an_orphan_child_or_a_childless_parent_is_rejected(sources: dict[str, SourceBundle]) -> None:
    parents, children = _build(sources["beta-avatar-study"])
    orphan = Child(child_id="o", doc_id="missing", source_id="x", item_type="section", child_kind="chunk", content="c")
    with pytest.raises(IngestionError, match="without a parent"):
        check_parents_and_children(parents, [*children, orphan])
    with pytest.raises(IngestionError, match="without a child"):
        check_parents_and_children(parents, children[1:] if len(children) > len(parents) else [])


# ---- descriptions -----------------------------------------------------------------------------------------------


def test_description_cache_reads_text_and_ignores_empty_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("  hello \n")
    (tmp_path / "b.txt").write_text("\n")
    cache = DescriptionCache(tmp_path)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == ("hello", None, None)
    assert NoDescriptions().get("a") is None


def test_the_fixture_manifest_is_valid_json() -> None:
    assert json.loads((SMOKE / "alpha-signs-dataset" / "manifest.json").read_text())["layout"] == "v2-assets"
