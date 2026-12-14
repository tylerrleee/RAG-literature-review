"""Settings: ``config.toml`` for tuning, ``RAG_*`` environment variables and ``.env`` for overrides and secrets.

Priority (highest first): constructor arguments, environment, ``.env``, ``config.toml``, defaults.
A bad value fails at startup with ``ConfigError`` or a pydantic ``ValidationError``; it never falls back to a default.
``Settings(_env_file=None, _toml_file=None)`` is the hermetic form that the tests use.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from rag_lit.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOML = REPO_ROOT / "config.toml"
STORE_NAMES = ("vectorstore", "imagestore", "websearch")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmbedderSettings(_Section):
    repo: str = "BAAI/bge-m3"
    device: str = "mps"
    dim: int = Field(1024, gt=0)
    batch_size: int = Field(8, gt=0)


class LlmSettings(_Section):
    claude_bin: str = "claude"
    structured: str = "claude-haiku-5-5"
    answer: str = "claude-sonnet-5-5"
    effort_structured: str = "low"
    effort_answer: str = "high"
    timeout_structured_s: float = Field(180, gt=0)
    timeout_answer_s: float = Field(900, gt=0)


class GateSettings(_Section):
    model: str = "jev-latest"
    relevance_min: float = Field(0.5, ge=0, le=1)
    grounded_min: float = Field(0.5, ge=0, le=1)
    answers_min: float = Field(0.5, ge=0, le=1)


class StoreSettings(_Section):
    pg_url: str = "postgresql://localhost:5432/rag_lit"
    collection: str = Field("text2sign-lit", min_length=1)


class RetrievalSettings(_Section):
    stores: list[str] = ["vectorstore", "websearch"]
    k_single: int = Field(4, gt=0)
    k_per_source: int = Field(3, gt=0)
    k_open: int = Field(8, gt=0)
    child_chunk_chars: int = Field(1200, gt=0)
    child_overlap: int = Field(150, ge=0)
    dense_top_k: int = Field(40, gt=0)
    keyword_top_k: int = Field(40, gt=0)
    rrf_k: int = Field(60, gt=0)
    hnsw_ef_search: int = Field(100, gt=0)

    @field_validator("stores")
    @classmethod
    def _known_stores(cls, value: list[str]) -> list[str]:
        unknown = [s for s in value if s not in STORE_NAMES]
        if unknown or not value:
            raise ValueError(f"stores must be a non-empty subset of {STORE_NAMES}, got {value}")
        return value


class LoopSettings(_Section):
    max_sub_queries: int = Field(5, gt=0)
    max_generation_retries: int = Field(2, ge=0)
    max_web_rounds: int = Field(1, ge=0)
    budget_reserve: int = Field(20000, ge=0)
    max_concurrency: int = Field(1, gt=0)


class WebSettings(_Section):
    provider: str = "exa"
    results: int = Field(5, gt=0)
    max_characters: int = Field(4000, gt=0)


class CorpusSettings(_Section):
    root: str = "../text2sign/research/resources"
    descriptions_dir: str = ""


class ProfileSettings(_Section):
    path: str = "profiles/text2sign"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds provider secrets that are not RAG_* settings
    )

    token_budget: int = Field(200_000, gt=0)
    section_word_limit: int = Field(1000, gt=0)
    data_dir: str = "data"
    embedder: EmbedderSettings = EmbedderSettings()
    llm: LlmSettings = LlmSettings()
    gates: GateSettings = GateSettings()
    stores: StoreSettings = StoreSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    loop: LoopSettings = LoopSettings()
    web: WebSettings = WebSettings()
    corpus: CorpusSettings = CorpusSettings()
    profile: ProfileSettings = ProfileSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml_path = os.environ.get("RAG_CONFIG_TOML", str(DEFAULT_TOML))
        toml_values = load_toml(Path(toml_path)) if toml_path and Path(toml_path).exists() else {}
        return (init_settings, env_settings, dotenv_settings, InitSettingsSource(settings_cls, toml_values))

    @property
    def base_dir(self) -> Path:
        """Relative paths in the settings resolve against the folder of config.toml."""
        return Path(os.environ.get("RAG_CONFIG_TOML", str(DEFAULT_TOML))).resolve().parent

    def resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def answers_dir(self) -> Path:
        return self.resolve(self.data_dir) / "answers"


def load_toml(path: Path) -> dict[str, Any]:
    """Flatten ``config.toml``: top-level keys stay, the ``[rag.*]`` tables become sections. Unknown keys fail."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    values: dict[str, Any] = {k: v for k, v in raw.items() if k != "rag"}
    values.update(raw.get("rag", {}))
    unknown = sorted(set(values) - set(Settings.model_fields))
    if unknown:
        raise ConfigError(
            f"unknown key(s) in {path.name}: {unknown}", hint="check the spelling against docs/decisions.md"
        )
    return values


def load_env_files(extra: str | None = None) -> list[Path]:
    """Load ``.env`` and any files named in ``RAG_ENV_FILES`` (colon-separated) into ``os.environ``.

    Provider SDKs read ``TYPESAFE_API_KEY`` and ``EXA_API_KEY`` from the environment, not from ``Settings``.
    Existing environment variables win over file values.
    """
    candidates = [REPO_ROOT / ".env"]
    names = extra if extra is not None else os.environ.get("RAG_ENV_FILES", "")
    candidates += [Path(n).expanduser() for n in names.split(":") if n.strip()]
    loaded = [p for p in candidates if p.is_file() and load_dotenv(p, override=False)]
    return loaded
