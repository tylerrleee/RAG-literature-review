from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_lit.errors import ConfigError
from rag_lit.settings import DEFAULT_TOML, load_toml
from tests.conftest import make_settings


def test_defaults_without_a_config_file() -> None:
    settings = make_settings()
    assert settings.retrieval.k_single == 4
    assert settings.stores.collection == "text2sign-lit"
    assert settings.embedder.dim == 1024


def test_toml_sections_and_top_level_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml = tmp_path / "config.toml"
    toml.write_text("token_budget = 1234\n[rag.retrieval]\nk_single = 7\n")
    monkeypatch.setenv("RAG_CONFIG_TOML", str(toml))
    settings = make_settings()
    assert (settings.token_budget, settings.retrieval.k_single) == (1234, 7)


def test_environment_beats_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml = tmp_path / "config.toml"
    toml.write_text("[rag.retrieval]\nk_single = 7\n")
    monkeypatch.setenv("RAG_CONFIG_TOML", str(toml))
    monkeypatch.setenv("RAG_RETRIEVAL__K_SINGLE", "9")
    assert make_settings().retrieval.k_single == 9


def test_unknown_toml_key_fails_loudly(tmp_path: Path) -> None:
    toml = tmp_path / "config.toml"
    toml.write_text("tokn_budget = 5\n")
    with pytest.raises(ConfigError, match="tokn_budget"):
        load_toml(toml)


@pytest.mark.parametrize(
    "env, value",
    [
        ("RAG_GATES__RELEVANCE_MIN", "1.5"),
        ("RAG_RETRIEVAL__K_SINGLE", "0"),
        ("RAG_RETRIEVAL__STORES", '["vectorstore","bogus"]'),
        ("RAG_LOOP__MAX_WEB_ROUNDS", "-1"),
        ("RAG_TOKEN_BUDGET", "abc"),
    ],
)
def test_bad_values_fail_at_startup_not_silently(env: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env, value)
    with pytest.raises(ValidationError):
        make_settings()


def test_unknown_key_inside_a_section_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL__K_SINGEL", "3")
    with pytest.raises(ValidationError):
        make_settings()


def test_relative_paths_resolve_against_the_config_folder(tmp_path: Path) -> None:
    settings = make_settings()
    assert settings.resolve("../x") == (tmp_path / ".." / "x").resolve()
    assert settings.resolve("/abs/y") == Path("/abs/y")
    assert settings.answers_dir == tmp_path / "data" / "answers"


def test_shipped_config_toml_matches_the_code_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """config.toml and the field defaults must not drift apart: a reader sees the same numbers in both places."""
    defaults = make_settings()  # RAG_CONFIG_TOML points at a missing file: code defaults only
    monkeypatch.setenv("RAG_CONFIG_TOML", str(DEFAULT_TOML))
    shipped = make_settings()
    for section in ("embedder", "llm", "gates", "stores", "retrieval", "loop", "web"):
        assert getattr(shipped, section) == getattr(defaults, section), section
    assert (shipped.token_budget, shipped.section_word_limit) == (defaults.token_budget, defaults.section_word_limit)


@pytest.mark.parametrize(
    "version, expected", [("0.8.7", (0, 8)), ("0.7.4", (0, 7)), ("1.0", (1, 0)), ("0.8.0-rc1", (0, 8))]
)
def test_pgvector_version_parsing_decides_whether_iterative_scan_is_set(
    version: str, expected: tuple[int, ...]
) -> None:
    from rag_lit.store.postgres import _version_tuple

    assert _version_tuple(version) == expected and (expected >= (0, 8)) == (version in ("0.8.7", "1.0", "0.8.0-rc1"))
