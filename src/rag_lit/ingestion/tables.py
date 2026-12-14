"""Find the markdown pipe tables of a paper and make each one a separate item (S2 M2).

- A run of lines that start with ``|`` is a table only if it has a separator row (``|---|``). Other runs stay in the
  section text. Marker writes the indent bar of algorithm lines as a leading ``|``.
- Caption side per paper. Marker writes table captions above the table in some papers (ACM) and below it in others
  (CVPR). The side is set by a vote: a caption line whose neighbouring non-blank line is a table row on one side only
  counts for that side. A caption between two tables does not vote. With a tie, the caption above is tried first, then
  the caption below.
- The caption is the ``Table N.`` or ``Table N:`` line within ``CAPTION_WINDOW`` lines on that side. A caption line is
  used once, so with a fixed side one missing caption cannot shift the labels of the following tables.
- The page is the first page that holds the first ``PAGE_PROBE_WORDS`` caption words. If no page holds them, the table
  gets the page of its heading and the flag ``page from heading``.
- In the section text the table is replaced by the marker ``[Table N: separate item]``.
- A table with no caption gets the label ``Untitled table k`` and the flag ``no caption``. It is flagged, not dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_lit.domain.models import SourceBundle, TableItem
from rag_lit.text import sha256_hex, spaced

CAPTION_RE = re.compile(r"^[\W_]*Table\s+([0-9]+|[IVX]+)\s*[.:]", re.I)
SEPARATOR_ROW = re.compile(r"^\s*\|(\s*:?-+:?\s*\|)+\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)")
CAPTION_WINDOW = 6
PAGE_PROBE_WORDS = 10


@dataclass
class ExtractedTables:
    tables: list[TableItem]
    markdown_no_tables: str
    caption_side: str
    votes: dict[str, int]


def find_table_blocks(lines: list[str]) -> dict[int, int]:
    """Map the start line of each table to its end line (exclusive)."""
    is_row = [line.lstrip().startswith("|") for line in lines]
    blocks: dict[int, int] = {}
    i = 0
    while i < len(lines):
        if not is_row[i]:
            i += 1
            continue
        start = i
        while i < len(lines) and is_row[i]:
            i += 1
        if any(SEPARATOR_ROW.match(row) for row in lines[start:i]):
            blocks[start] = i
    return blocks


def vote_caption_side(lines: list[str]) -> tuple[str, dict[str, int]]:
    is_row = [line.lstrip().startswith("|") for line in lines]
    nonblank = [j for j, line in enumerate(lines) if line.strip()]
    above_only = below_only = 0
    for n, j in enumerate(nonblank):
        if CAPTION_RE.match(lines[j]):
            prev_row = n > 0 and is_row[nonblank[n - 1]]
            next_row = n + 1 < len(nonblank) and is_row[nonblank[n + 1]]
            above_only += int(next_row and not prev_row)
            below_only += int(prev_row and not next_row)
    side = "above" if above_only > below_only else "below" if below_only > above_only else "either"
    return side, {"above only": above_only, "below only": below_only}


def assign_captions(lines: list[str], blocks: dict[int, int], side: str) -> dict[int, int | None]:
    captions: dict[int, int | None] = {}
    used: set[int] = set()
    for start, end in blocks.items():
        before = [
            j for j in range(max(0, start - CAPTION_WINDOW), start) if CAPTION_RE.match(lines[j]) and j not in used
        ]
        after = [
            j for j in range(end, min(len(lines), end + CAPTION_WINDOW)) if CAPTION_RE.match(lines[j]) and j not in used
        ]
        chosen = before[-1:] if side == "above" else after[:1] if side == "below" else (before[-1:] or after[:1])
        captions[start] = chosen[0] if chosen else None
        used.update(chosen)
    return captions


def extract_tables(source: SourceBundle) -> ExtractedTables:
    lines = source.markdown.splitlines()
    blocks = find_table_blocks(lines)
    side, votes = vote_caption_side(lines)
    captions = assign_captions(lines, blocks, side)
    page_norms = source.page_norms

    tables: list[TableItem] = []
    kept: list[str] = []
    heading_stack: list[tuple[int, str]] = []
    untitled = 0
    i = 0
    while i < len(lines):
        heading = HEADING_RE.match(lines[i])
        if heading:
            level = len(heading.group(1))
            heading_stack = [(lvl, h) for lvl, h in heading_stack if lvl < level] + [(level, heading.group(2).strip())]
        if i not in blocks:
            kept.append(lines[i])
            i += 1
            continue
        start, i = i, blocks[i]
        block = lines[start:i]
        caption_line = captions[start]
        flags: list[str] = []
        if caption_line is None:
            untitled += 1
            label, caption = f"Untitled table {untitled}", ""
            flags.append("no caption")
        else:
            caption = re.sub(r"<[^>]+>|\*\*|__", "", lines[caption_line]).strip()
            number = CAPTION_RE.match(lines[caption_line])
            assert number is not None  # caption lines were selected with CAPTION_RE
            label = f"Table {number.group(1)}"
        rows = [
            [re.sub(r"<[^>]+>", " ", cell).strip() for cell in row.strip().strip("|").split("|")]
            for row in block
            if not SEPARATOR_ROW.match(row)
        ]
        heading_page = ([h.page for h in source.heading_pages if h.line <= start] or [1])[-1]
        probe = " ".join(spaced(caption).split()[:PAGE_PROBE_WORDS])
        page = next((n + 1 for n, p in enumerate(page_norms) if probe and probe in p), None)
        if page is None:
            page = heading_page
            flags.append("page from heading")
        tables.append(
            TableItem(
                doc_id=sha256_hex(f"{source.source_id}|table|{label}|{start}", 32),
                source_id=source.source_id,
                label=label,
                caption=caption,
                year=source.year,
                page_start=page,
                page_end=page,
                heading_path=" > ".join(h for _, h in heading_stack),
                rows=rows,
                markdown="\n".join(block),
                flags=flags,
            )
        )
        kept.append(f"[{label}: separate item]")
    return ExtractedTables(tables, "\n".join(kept), side, votes)
