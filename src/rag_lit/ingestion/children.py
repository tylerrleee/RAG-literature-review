"""Build parents and children from the sections and tables of one paper (S2 M6).

| Parent                       | Children (searched)                                                        |
|------------------------------|----------------------------------------------------------------------------|
| section piece                | chunks of ``child_chunk_chars`` with ``child_overlap``, each led by its heading path |
| table                        | caption; caption + header row + row labels; generated summary (if cached)  |

Generated summaries are only in children and in parent metadata, so an answer cannot quote them as paper text.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_lit.domain.models import Child, Parent, SectionItem, SourceBundle, TableItem
from rag_lit.errors import IngestionError


def _source_meta(source: SourceBundle) -> dict[str, Any]:
    return {
        "title": source.title,
        "venue": source.venue,
        "arxiv_id": source.arxiv_id,
        "doi": source.doi,
        "origin": "library",
    }


def build_parents_and_children(
    source: SourceBundle,
    sections: list[SectionItem],
    tables: list[TableItem],
    descriptions: Mapping[str, str],
    *,
    chunk_chars: int,
    overlap: int,
) -> tuple[list[Parent], list[Child]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_chars, chunk_overlap=overlap)
    meta = _source_meta(source)
    parents: list[Parent] = []
    children: list[Child] = []

    for section in sections:
        parents.append(
            Parent(
                doc_id=section.doc_id,
                source_id=section.source_id,
                item_type="section",
                year=section.year,
                page_start=section.page_start,
                page_end=section.page_end,
                heading_path=section.heading_path,
                page_content=section.text,
                metadata={"part": section.part, "flags": section.flags, **meta},
            )
        )
        for n, chunk in enumerate(splitter.split_text(section.text)):
            children.append(
                Child(
                    child_id=f"{section.doc_id}:chunk:{n}",
                    doc_id=section.doc_id,
                    source_id=section.source_id,
                    item_type="section",
                    year=section.year,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    heading_path=section.heading_path,
                    child_kind="chunk",
                    content=f"{section.heading_path}\n{chunk}",
                )
            )

    for table in tables:
        description = descriptions.get(table.doc_id, "")
        parents.append(
            Parent(
                doc_id=table.doc_id,
                source_id=table.source_id,
                item_type="table",
                label=table.label,
                year=table.year,
                page_start=table.page_start,
                page_end=table.page_end,
                heading_path=table.heading_path,
                page_content=f"{table.label}: {table.caption}\n\n{table.markdown}",
                metadata={
                    "caption": table.caption,
                    "rows": table.rows,
                    "description": description,
                    "flags": table.flags,
                    **meta,
                },
            )
        )
        header = " | ".join(table.rows[0]) if table.rows else ""
        row_labels = ", ".join(r[0] for r in table.rows[1:] if r and r[0])
        texts = {
            "caption": f"{table.label}: {table.caption}" if table.caption else "",
            "header": f"{table.label}: {table.caption}\nColumns: {header}\nRows: {row_labels}",
            "summary": f"{table.label} summary (generated): {description}" if description else "",
        }
        for kind, text in texts.items():
            if text:
                children.append(
                    Child(
                        child_id=f"{table.doc_id}:{kind}",
                        doc_id=table.doc_id,
                        source_id=table.source_id,
                        item_type="table",
                        label=table.label,
                        year=table.year,
                        page_start=table.page_start,
                        page_end=table.page_end,
                        heading_path=table.heading_path,
                        child_kind=kind,
                        content=text,
                    )
                )
    check_parents_and_children(parents, children)
    return parents, children


def check_parents_and_children(parents: list[Parent], children: list[Child]) -> None:
    """Every child has a parent, every parent has a child, and the ids are unique (S2 M6)."""
    parent_ids = [p.doc_id for p in parents]
    child_ids = [c.child_id for c in children]
    problems: list[str] = []
    if len(set(parent_ids)) != len(parent_ids):
        problems.append("duplicate parent doc_id")
    if len(set(child_ids)) != len(child_ids):
        problems.append("duplicate child_id")
    orphans = {c.doc_id for c in children} - set(parent_ids)
    childless = set(parent_ids) - {c.doc_id for c in children}
    if orphans:
        problems.append(f"children without a parent: {sorted(orphans)[:5]}")
    if childless:
        problems.append(f"parents without a child: {sorted(childless)[:5]}")
    if problems:
        raise IngestionError("; ".join(problems))
