"""Framework-free contracts. Nothing here imports LangChain, LangGraph, psycopg or a provider SDK.

Vocabulary (from docs/design.md and the S2 notebook):

- A *source* is one paper bundle. ``source_id`` is the bundle folder name.
- A *parent* is what an answer quotes: a section piece, a table or (phase 2) a figure.
- A *child* is what the search runs over: a chunk of a section, or the caption, header or summary of a table.
  Every child points to its parent by ``doc_id``. Generated text (table summaries) lives only in children and in
  parent metadata, never in ``Parent.page_content``, so an answer cannot quote it as paper text.
- *Evidence* is a parent (``origin="library"``) or a web result (``origin="web"``) that the pipeline hands to the generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_lit.text import alnum, spaced

ItemType = Literal["section", "table", "figure"]
Modality = Literal["text", "figure"]
Origin = Literal["library", "web"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HeadingPage(Model):
    line: int
    text: str
    norm: str
    page: int
    matched: bool


class SourceBundle(Model):
    """One paper bundle as /paper2research writes it (docs/bundle-format.md)."""

    source_id: str
    path: Path
    markdown: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    arxiv_id: str = ""
    doi: str = ""
    pages: list[str]
    toc: list[dict[str, Any]] = Field(default_factory=list)
    heading_pages: list[HeadingPage] = Field(default_factory=list)

    @property
    def page_norms(self) -> list[str]:
        return [spaced(p) for p in self.pages]


class TableItem(Model):
    doc_id: str
    source_id: str
    label: str
    caption: str
    year: int | None
    page_start: int
    page_end: int
    heading_path: str
    rows: list[list[str]]
    markdown: str
    flags: list[str] = Field(default_factory=list)
    description: str = ""


class SectionItem(Model):
    doc_id: str
    source_id: str
    year: int | None
    page_start: int
    page_end: int
    heading_path: str
    part: str
    text: str
    words: int
    flags: list[str] = Field(default_factory=list)


class Parent(Model):
    doc_id: str
    source_id: str
    item_type: ItemType
    label: str = ""
    year: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    heading_path: str = ""
    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Child(Model):
    child_id: str
    doc_id: str
    source_id: str
    item_type: ItemType
    label: str = ""
    year: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    heading_path: str = ""
    child_kind: str
    modality: Modality = "text"
    content: str


class SourceMeta(Model):
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    arxiv_id: str = ""
    doi: str = ""


@dataclass
class IndexedSource:
    """Everything the store writes for one paper, in one transaction."""

    source_id: str
    content_hash: str
    pipeline_hash: str
    meta: SourceMeta
    pages_alnum: list[str]
    parents: list[Parent]
    children: list[Child]
    embeddings: list[list[float]]


@dataclass(frozen=True)
class SearchFilter:
    """Metadata filter for a library search. Empty tuples and ``None`` mean "no condition"."""

    source_ids: tuple[str, ...] = ()
    item_types: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    year_min: int | None = None
    year_max: int | None = None

    @property
    def is_empty(self) -> bool:
        return (
            not (self.source_ids or self.item_types or self.labels) and self.year_min is None and self.year_max is None
        )

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in ("source_ids", "item_types", "labels"):
            if getattr(self, name):
                out[name] = list(getattr(self, name))
        for name in ("year_min", "year_max"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        return out


class Evidence(Model):
    """A parent or web result on its way to the generator."""

    doc_id: str
    origin: Origin = "library"
    source_id: str
    item_type: str
    title: str = ""
    label: str = ""
    heading_path: str = ""
    page_start: int | None = None
    page_end: int | None = None
    url: str = ""
    published: str = ""
    page_content: str
    description: str = ""
    rows: list[list[str]] = Field(default_factory=list)
    image_path: str = ""
    rank: int = 0
    store: str = ""
    query: str = ""
    sub_query: str = ""
    relevance: float | None = None

    @classmethod
    def from_parent(cls, parent: Parent, *, rank: int, store: str, query: str) -> Evidence:
        meta = parent.metadata
        return cls(
            doc_id=parent.doc_id,
            source_id=parent.source_id,
            item_type=parent.item_type,
            title=str(meta.get("title", "")),
            label=parent.label,
            heading_path=parent.heading_path,
            page_start=parent.page_start,
            page_end=parent.page_end,
            page_content=parent.page_content,
            description=str(meta.get("description", "")),
            rows=meta.get("rows", []),
            image_path=str(meta.get("image_path", "")),
            rank=rank,
            store=store,
            query=query,
        )


class CatalogSource(Model):
    source_id: str
    title: str
    year: int | None
    venue: str = ""
    authors: list[str] = Field(default_factory=list)
    arxiv_id: str = ""
    doi: str = ""
    counts: dict[str, int] = Field(default_factory=dict)
    labels: list[str] = Field(default_factory=list)


class Catalog(Model):
    """What the library holds. Built from the store, so it cannot drift from the index."""

    sources: list[CatalogSource] = Field(default_factory=list)

    @property
    def source_ids(self) -> list[str]:
        return [s.source_id for s in self.sources]

    @property
    def years(self) -> list[int]:
        return sorted({s.year for s in self.sources if s.year})

    def labels_for(self, source_ids: list[str] | tuple[str, ...]) -> set[str]:
        wanted = set(source_ids) if source_ids else set(self.source_ids)
        return {label for s in self.sources if s.source_id in wanted for label in s.labels}

    def card(self) -> str:
        """The library description sent to the router and the query constructor, in a fixed order so the cached prompt
        prefix stays the same between calls."""
        return "\n".join(
            f'- {s.source_id}: "{s.title}" ({s.venue}, {s.year}). '
            f"{s.counts.get('section', 0)} sections, {s.counts.get('table', 0)} tables, {s.counts.get('figure', 0)} figures. "
            f"Labels: {', '.join(s.labels) or 'none'}."
            for s in self.sources
        )

    def names_norm(self) -> dict[str, str]:
        """source_id -> lowercase letters and digits of "<id> <title>", for entity coverage checks."""
        return {s.source_id: alnum(f"{s.source_id} {s.title}") for s in self.sources}

    def matches_entity(self, entity: str) -> bool:
        """True when ``entity`` matches a source id or title (exact normalized match, or >= 2-word phrase match)."""
        norm = alnum(entity)
        if not norm:
            return False
        phrase = spaced(entity)
        is_multiword = len(phrase.split()) >= 2
        for s in self.sources:
            for field in (s.source_id, s.title):
                if norm == alnum(field):
                    return True
                if is_multiword and f" {phrase} " in f" {spaced(field)} ":
                    return True
        return False


@dataclass
class Citation:
    id: str
    doc_id: str
    origin: str
    source_id: str
    title: str
    label: str
    heading_path: str
    page: int | None
    page_range: tuple[int | None, int | None]
    url: str
    quote: str
    cells: list[str]
    read_from_image: bool
    quote_ok: bool
    cells_ok: bool
