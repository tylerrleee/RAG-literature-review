"""Split a paper into sections at its headings (S2 M3).

- ``MarkdownHeaderTextSplitter`` splits at h1–h4. The heading path joins the heading levels.
- Sections under ``SKIP_HEADINGS`` and sections with fewer than ``MIN_SECTION_WORDS`` words are not indexed.
- A section longer than ``section_word_limit`` words is split at paragraph breaks (S1 decision D3). Marker writes one
  paragraph per line, so a line break is a paragraph break. Each part keeps the heading path and gets ``part k/n``.
- ``page_start`` is the page of the section heading. ``page_end`` is the page of the next heading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_text_splitters import MarkdownHeaderTextSplitter

from rag_lit.domain.models import SectionItem, SourceBundle
from rag_lit.text import sha256_hex, spaced

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]
_SKIP_HEADING_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVXLC]+)\.?\s+)?"
    r"(?:references|acknowledg(?:e)?ments?|ccs concepts|acm reference format|keywords)"
    r"[\s:.,]*$",
    re.IGNORECASE,
)
MIN_SECTION_WORDS = 10


@dataclass
class SplitResult:
    sections: list[SectionItem]
    skips: list[tuple[str, str]] = field(default_factory=list)  # (heading path, reason)


def split_long(text: str, word_limit: int) -> list[str]:
    """Group paragraphs into parts of at most ``word_limit`` words. One paragraph is never cut."""
    parts: list[str] = []
    current: list[str] = []
    for paragraph in (p.strip() for p in re.split(r"\s*\n\s*", text)):
        if not paragraph:
            continue
        if current and len(" ".join([*current, paragraph]).split()) > word_limit:
            parts.append("\n\n".join(current))
            current = []
        current.append(paragraph)
    parts.append("\n\n".join(current))
    return parts


def split_sections(source: SourceBundle, markdown_no_tables: str, word_limit: int) -> SplitResult:
    splitter = MarkdownHeaderTextSplitter(HEADERS, strip_headers=True)
    result = SplitResult(sections=[])
    pointer = 0
    headings = source.heading_pages
    for doc in splitter.split_text(markdown_no_tables):
        path = [doc.metadata[key] for _, key in HEADERS if key in doc.metadata]
        if not path:
            result.skips.append(("(text before the first heading)", "no heading"))
            continue
        norm = spaced(path[-1])
        match = next((k for k in range(pointer, len(headings)) if headings[k].norm == norm), None)
        if match is not None:
            pointer = match + 1
        page_start = headings[match].page if match is not None else 1
        page_end = headings[match + 1].page if match is not None and match + 1 < len(headings) else len(source.pages)
        heading_path = " > ".join(path)
        if any(_SKIP_HEADING_RE.match(h) for h in path):
            result.skips.append((heading_path, "skipped heading"))
            continue
        if len(doc.page_content.split()) < MIN_SECTION_WORDS:
            result.skips.append((heading_path, f"< {MIN_SECTION_WORDS} words"))
            continue
        parts = split_long(doc.page_content, word_limit)
        for k, text in enumerate(parts, start=1):
            result.sections.append(
                SectionItem(
                    doc_id=sha256_hex(f"{source.source_id}|section|{heading_path}|{k}", 32),
                    source_id=source.source_id,
                    year=source.year,
                    page_start=page_start,
                    page_end=max(page_start, page_end),
                    heading_path=heading_path,
                    part=f"{k}/{len(parts)}",
                    text=text,
                    words=len(text.split()),
                    flags=[] if match is not None else ["page not found"],
                )
            )
    return result
