"""``rag-lit doctor``: check what a run needs, without running a model.

A check is *required* when nothing works without it (config, lock file, Postgres with pgvector) and *optional* when
only a live provider needs it. Each result says what it found, so a failure names its cause.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psycopg

from rag_lit.errors import ConfigError
from rag_lit.settings import REPO_ROOT, Settings

LOCK_PATH = REPO_ROOT / "models.lock.json"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True

    @property
    def status(self) -> str:
        return "PASS" if self.ok else ("FAIL" if self.required else "WARN")


def load_lock(path: Path = LOCK_PATH) -> dict[str, dict[str, object]]:
    try:
        data: dict[str, dict[str, object]] = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigError(
            f"cannot read {path.name}: {error}", hint="restore it from the text2sign repository"
        ) from error
    return data


def embedder_revision(settings: Settings, lock: dict[str, dict[str, object]] | None = None) -> str:
    """The pinned revision of the embedder named in the settings. Fails when the lock names another model."""
    entry = (lock if lock is not None else load_lock()).get("rag_embedder")
    if not entry or entry.get("repo") != settings.embedder.repo:
        found = entry.get("repo") if entry else None
        raise ConfigError(
            f"config.toml embedder is {settings.embedder.repo} but models.lock.json pins {found}",
            hint="update models.lock.json (scripts/setup.sh downloads the pinned snapshot)",
        )
    return str(entry["revision"])


def check_config(settings: Settings) -> Check:
    try:
        revision = embedder_revision(settings)
    except ConfigError as error:
        return Check("config + lock", False, str(error))
    return Check(
        "config + lock", True, f"embedder {settings.embedder.repo}@{revision[:10]}, dim {settings.embedder.dim}"
    )


def check_postgres(settings: Settings) -> list[Check]:
    try:
        with psycopg.connect(settings.stores.pg_url, connect_timeout=5) as conn:
            server = str(conn.execute("select version()").fetchone()[0]).split(" on ")[0]  # type: ignore[index]
            row = conn.execute("select extversion from pg_extension where extname = 'vector'").fetchone()
            available = conn.execute(
                "select default_version from pg_available_extensions where name = 'vector'"
            ).fetchone()
    except psycopg.Error as error:
        return [Check("postgres", False, f"{settings.stores.pg_url}: {str(error).strip()[:160]}")]
    pgvector = Check(
        "pgvector",
        bool(row or available),
        f"installed {row[0]}"
        if row
        else (f"available {available[0]}, run `rag-lit db migrate`" if available else "not installed"),
    )
    return [Check("postgres", True, server), pgvector]


def check_mps() -> Check:
    try:
        import torch
    except ImportError:
        return Check("MPS", False, "torch is not installed (uv sync --extra local-models)", required=False)
    return Check("MPS", bool(torch.backends.mps.is_available()), f"torch {torch.__version__}", required=False)


def check_claude(settings: Settings) -> Check:
    from rag_lit.providers.claude_code import claude_env

    try:
        done = subprocess.run(
            [settings.llm.claude_bin, "auth", "status"],
            capture_output=True,
            text=True,
            env=claude_env(os.environ),
            timeout=30,
        )
        status = json.loads(done.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        return Check("claude login", False, f"{settings.llm.claude_bin} auth status failed: {error}", required=False)
    ok = bool(status.get("loggedIn"))
    return Check(
        "claude login",
        ok,
        f"{status.get('authMethod')} / {status.get('subscriptionType')}" if ok else "not logged in",
        False,
    )


def check_keys() -> list[Check]:
    return [
        Check(name, bool(os.environ.get(name)), "set" if os.environ.get(name) else "not set", required=False)
        for name in ("TYPESAFE_API_KEY", "EXA_API_KEY")
    ]


def check_snapshot(settings: Settings) -> Check:
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    folder = cache / f"models--{settings.embedder.repo.replace('/', '--')}" / "snapshots"
    try:
        revision = embedder_revision(settings)
    except ConfigError:
        return Check("embedder snapshot", False, "lock mismatch", required=False)
    return Check("embedder snapshot", (folder / revision).is_dir(), str(folder / revision[:10]) + "…", required=False)


def run_checks(settings: Settings, *, extra: list[Callable[[], Check]] | None = None) -> list[Check]:
    checks = [
        check_config(settings),
        *check_postgres(settings),
        check_mps(),
        check_claude(settings),
        *check_keys(),
        check_snapshot(settings),
    ]
    checks += [fn() for fn in extra or []]
    return checks


def render(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    return "\n".join(f"{c.status:<4}  {c.name:<{width}}  {c.detail}" for c in checks)


def exit_code(checks: list[Check]) -> int:
    return 1 if any(c.required and not c.ok for c in checks) else 0
