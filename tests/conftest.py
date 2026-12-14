"""Test setup.

- The tier marker comes from the directory (``tests/unit|integration|e2e|live``), so a test cannot be forgotten by ``-m``.
- Every test runs without the developer's ``RAG_*`` variables, ``.env`` and ``config.toml``: ``make_settings()`` reads
  defaults only, unless a test points ``RAG_CONFIG_TOML`` at a file on purpose.
- Provider keys are removed outside ``tests/live``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rag_lit.domain.models import Catalog
from rag_lit.ingestion.pipeline import ingest
from rag_lit.profile import Profile, load_profile
from rag_lit.providers.fakes import HashingEmbeddings
from rag_lit.settings import REPO_ROOT, Settings
from tests.fakes import FakeStore

pytest_plugins = ["tests.pg_fixtures"]

TIERS = ("unit", "integration", "e2e", "live")
KEEP = {"RAG_TEST_DATABASE_URL", "RAG_TEST_REQUIRE_DB"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        parts = Path(str(item.fspath)).parts
        tier = next((p for p in parts if p in TIERS), None)
        if tier is None:
            raise pytest.UsageError(f"{item.nodeid} is not under tests/{'|'.join(TIERS)}/")
        item.add_marker(getattr(pytest.mark, tier))


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest) -> None:
    for key in list(os.environ):
        if key.startswith("RAG_") and key not in KEEP:
            monkeypatch.delenv(key)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if "live" not in Path(str(request.node.fspath)).parts:
        monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
    # A config.toml that does not exist: defaults only, and relative paths resolve inside tmp_path.
    monkeypatch.setenv("RAG_CONFIG_TOML", str(tmp_path / "config.toml"))


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


SMOKE_CORPUS = Path(__file__).parent / "fixtures" / "smoke_corpus"


@dataclass
class Index:
    """The synthetic smoke corpus ingested into a FakeStore with offline hashing embeddings."""

    store: FakeStore
    embedder: HashingEmbeddings
    settings: Settings
    collection: str
    catalog: Catalog
    profile: Profile


@pytest.fixture
def smoke_index() -> Index:
    settings, embedder, store = make_settings(), HashingEmbeddings(), FakeStore()
    ingest(store, embedder, settings, corpus_root=SMOKE_CORPUS)
    collection = settings.stores.collection
    return Index(
        store,
        embedder,
        settings,
        collection,
        store.catalog(collection),
        load_profile(REPO_ROOT / "profiles" / "text2sign"),
    )
