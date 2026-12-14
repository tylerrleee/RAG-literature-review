"""Live tests use real providers: the `claude` login (subscription tokens), TypeSafe Jev, Exa and the bge-m3 snapshot.

Keys come from `.env` and from the files named in `RAG_ENV_FILES`. They are loaded when this module is imported, before the
hermetic fixture runs, so they stay in the environment for these tests only (the fixture removes them elsewhere).
A missing prerequisite skips the test with the reason; `make test-live` prints the skips.
"""

from __future__ import annotations

import os
import shutil

import pytest

from rag_lit.settings import load_env_files

load_env_files()


def need_key(name: str) -> None:
    if not os.environ.get(name):
        pytest.skip(f"{name} is not set (.env or RAG_ENV_FILES)")


def need_claude() -> None:
    if shutil.which("claude") is None:
        pytest.skip("the claude CLI is not installed")
