"""Load a paper bundle (S2 M1). The layout is in docs/bundle-format.md.

Pages come from ``assets/meta/text.txt`` split at form feeds. The 1-based page of each markdown heading comes from
matching the headings in order with the Marker table of contents (``page_id`` is 0-based). A heading with no match gets
the page of the heading before it and is counted as inferred.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rag_lit.domain.models import HeadingPage, SourceBundle
from rag_lit.errors import IngestionError
from rag_lit.text import spaced

REQUIRED_FILES = ("assets/meta/metadata.json", "assets/meta/text.txt", "assets/meta/marker_meta.json")
_HEADING = re.compile(r"^#{1,6}\s+(.*)")


def discover_bundles(root: Path) -> list[Path]:
    """Bundle folders are the direct children of ``root`` that hold a ``manifest.json``."""
    if not root.is_dir():
        raise IngestionError(f"corpus root {root} is not a folder", hint="set [rag.corpus] root in config.toml")
    return sorted(p.parent for p in root.glob("*/manifest.json"))


def compute_heading_pages(markdown: str, toc: list[dict[str, Any]]) -> list[HeadingPage]:
    toc_norm = [(spaced(str(t["title"])), int(t["page_id"]) + 1) for t in toc]
    result: list[HeadingPage] = []
    pointer, last_page = 0, 1
    for line_no, line in enumerate(markdown.splitlines()):
        heading = _HEADING.match(line)
        if not heading:
            continue
        norm = spaced(heading.group(1))
        match = next((k for k in range(pointer, len(toc_norm)) if toc_norm[k][0] == norm), None)
        if match is not None:
            pointer, last_page = match + 1, toc_norm[match][1]
        result.append(
            HeadingPage(
                line=line_no, text=heading.group(1).strip(), norm=norm, page=last_page, matched=match is not None
            )
        )
    return result


def load_bundle(path: Path) -> SourceBundle:
    missing = [f for f in REQUIRED_FILES if not (path / f).is_file()]
    markdown_path = path / f"{path.name}.md"
    if not markdown_path.is_file():
        missing.append(markdown_path.name)
    if missing:
        raise IngestionError(
            f"bundle {path.name} is incomplete: missing {missing}", hint="rebuild it with /paper2research"
        )
    try:
        meta = json.loads((path / "assets/meta/metadata.json").read_text(encoding="utf-8"))
        pages = (path / "assets/meta/text.txt").read_text(encoding="utf-8", errors="ignore").split("\f")
        markdown = markdown_path.read_text(encoding="utf-8")
        marker_meta = json.loads((path / "assets/meta/marker_meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not isinstance(marker_meta, dict):
            raise ValueError("metadata.json and marker_meta.json must be JSON objects")
        toc = marker_meta.get("table_of_contents", [])
        if not isinstance(toc, list):
            raise ValueError("table_of_contents must be a list")
        year = int(meta["year"]) if str(meta.get("year", "")).isdigit() else None
        authors = list(meta.get("authors") or [])
        heading_pages = compute_heading_pages(markdown, toc)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise IngestionError(
            f"bundle {path.name} is unreadable: {error}", hint="rebuild it with /paper2research"
        ) from error
    if not markdown.strip() or len(pages) < 2:
        raise IngestionError(
            f"bundle {path.name}: need markdown and at least 2 pages, found {len(markdown.split())} words and {len(pages)} page(s)"
        )
    return SourceBundle(
        source_id=path.name,
        path=path,
        markdown=markdown,
        title=meta.get("title") or path.name,
        authors=authors,
        year=year,
        venue=meta.get("venue") or "",
        arxiv_id=meta.get("arxiv_id") or "",
        doi=meta.get("doi") or "",
        pages=pages,
        toc=toc,
        heading_pages=heading_pages,
    )
