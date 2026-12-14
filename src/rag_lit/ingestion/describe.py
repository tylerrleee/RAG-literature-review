"""Generated descriptions of tables (and, in phase 2, figures).

A description is search help only. It becomes a child (so a question about "what the table compares" finds the table)
and parent metadata (labelled "generated" in the prompt). It is never part of ``Parent.page_content``.

The PoC does not generate descriptions. ``DescriptionCache`` reads the files that the old S2 notebook wrote
(``<doc_id>.txt``, made by Qwen3-VL-8B). The doc_id scheme is unchanged, so the cache still hits. A table with no cached
text gets no summary child. Phase 2 adds a generating ``Describer`` behind the same ``DescriptionSource`` interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class DescriptionSource(Protocol):
    def get(self, doc_id: str) -> str | None: ...


class NoDescriptions:
    def get(self, doc_id: str) -> str | None:
        return None


class DescriptionCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def get(self, doc_id: str) -> str | None:
        path = self.directory / f"{doc_id}.txt"
        if not path.is_file():
            return None
        text = path.read_text().strip()
        return text or None
