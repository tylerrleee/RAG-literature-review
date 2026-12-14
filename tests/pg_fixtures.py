"""Postgres fixtures for ``tests/integration``.

``RAG_TEST_DATABASE_URL`` names a database whose name contains "test". The session fixture drops and recreates the schema
there, so never point it at the serving database. Without the variable the integration tests skip; with
``RAG_TEST_REQUIRE_DB=1`` (CI) a missing database is a failure, so a skipped suite cannot pass for a green one.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from psycopg.conninfo import conninfo_to_dict

from rag_lit.errors import StoreError
from rag_lit.store import migrate
from rag_lit.store.postgres import PostgresStore


@pytest.fixture(scope="session")
def pg_url() -> str:
    url = os.environ.get("RAG_TEST_DATABASE_URL", "")
    if not url:
        if os.environ.get("RAG_TEST_REQUIRE_DB") == "1":
            pytest.fail("RAG_TEST_DATABASE_URL is not set and RAG_TEST_REQUIRE_DB=1")
        pytest.skip("RAG_TEST_DATABASE_URL is not set (see .env.example)")
    dbname = str(conninfo_to_dict(url).get("dbname", ""))
    if "test" not in dbname:
        pytest.fail(f"refusing to reset database {dbname!r}: the test database name must contain 'test'")
    try:
        migrate.reset(url)
        migrate.migrate(url)
    except StoreError as error:
        if os.environ.get("RAG_TEST_REQUIRE_DB") == "1":
            pytest.fail(f"test database unusable: {error}")
        pytest.skip(f"test database unusable: {error}")
    return url


@pytest.fixture
def pg_store(pg_url: str) -> PostgresStore:
    return PostgresStore(pg_url)


@pytest.fixture
def pg_collection(pg_store: PostgresStore) -> Iterator[str]:
    """A collection name that no other test uses; its rows are removed afterwards."""
    name = f"t-{uuid.uuid4().hex[:10]}"
    yield name
    pg_store.drop_collection(name)
