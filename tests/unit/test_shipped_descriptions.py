"""The table summaries that ship with the profile: present, well-formed and wired into config.toml.

The serving index depends on them (80 summary children). If someone deletes the folder or points config.toml elsewhere, the
next `rag-lit ingest` silently re-indexes every paper without them; these tests fail first.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from rag_lit.ingestion.describe import DescriptionCache
from rag_lit.settings import DEFAULT_TOML, REPO_ROOT, Settings
from tests.conftest import make_settings

FOLDER = REPO_ROOT / "profiles" / "text2sign" / "descriptions"
DOC_ID = re.compile(r"^[0-9a-f]{32}\.txt$")


@pytest.fixture
def shipped(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("RAG_CONFIG_TOML", str(DEFAULT_TOML))
    return make_settings()


def test_config_toml_points_at_the_shipped_folder(shipped: Settings) -> None:
    assert shipped.corpus.descriptions_dir == "profiles/text2sign/descriptions"
    assert shipped.resolve(shipped.corpus.descriptions_dir) == FOLDER and FOLDER.is_dir()


def test_the_folder_holds_151_named_non_empty_descriptions() -> None:
    files = sorted(p for p in FOLDER.glob("*.txt"))
    assert len(files) == 151  # 80 tables + 71 figures, as the S2 notebook produced them
    assert [p.name for p in files if not DOC_ID.match(p.name)] == []
    assert [p.name for p in files if not p.read_text().strip()] == []
    assert (FOLDER / "README.md").is_file()  # provenance: model, prompts, settings


def test_the_cache_reads_a_shipped_file_and_ignores_the_readme() -> None:
    first = sorted(FOLDER.glob("*.txt"))[0]
    cache = DescriptionCache(FOLDER)
    assert cache.get(first.stem) == first.read_text().strip()
    assert cache.get("README") is None and cache.get("0" * 32) is None


def test_the_environment_can_still_override_the_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAG_CONFIG_TOML", str(DEFAULT_TOML))
    monkeypatch.setenv("RAG_CORPUS__DESCRIPTIONS_DIR", str(tmp_path))
    assert make_settings().corpus.descriptions_dir == str(tmp_path)
