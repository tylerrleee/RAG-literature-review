"""Forward-only SQL migrations under an advisory lock.

Files ``migrations/NNNN_name.sql`` run in name order, each in its own transaction, once. Two processes that migrate at
the same time queue on the lock, so the second finds nothing to do.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import psycopg

from rag_lit.errors import ConfigError, StoreError

LOCK_KEY = 0x72616C69  # "rali"
RAG_TABLES = ("children", "parents", "documents", "index_meta", "schema_migrations")


def migrations_dir() -> Path:
    """The repository folder in a source checkout, the folder force-included in the wheel otherwise."""
    repo = Path(__file__).resolve().parents[3] / "migrations"
    if repo.is_dir():
        return repo
    packaged = Path(str(resources.files("rag_lit"))) / "_migrations"
    if packaged.is_dir():
        return packaged
    raise ConfigError("migrations folder not found", hint="reinstall the package")


def pending(applied: set[str], directory: Path | None = None) -> list[Path]:
    return [p for p in sorted((directory or migrations_dir()).glob("[0-9]*.sql")) if p.stem not in applied]


def migrate(url: str, directory: Path | None = None) -> list[str]:
    """Apply the pending migrations. Returns the versions applied by this call."""
    applied_now: list[str] = []
    try:
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", [LOCK_KEY])
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations "
                    "(version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
                )
                done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
                for path in pending(done, directory):
                    with conn.transaction():
                        conn.execute(path.read_text())
                        conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", [path.stem])
                    applied_now.append(path.stem)
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", [LOCK_KEY])
    except psycopg.Error as error:
        raise StoreError(f"migration failed: {str(error).strip()[:300]}") from error
    return applied_now


def reset(url: str) -> None:
    """Drop every rag-lit table. Destroys the index; the next ``migrate`` recreates the schema."""
    try:
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", [LOCK_KEY])
            try:
                for table in RAG_TABLES:
                    conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", [LOCK_KEY])
    except psycopg.Error as error:
        raise StoreError(f"reset failed: {str(error).strip()[:300]}") from error
