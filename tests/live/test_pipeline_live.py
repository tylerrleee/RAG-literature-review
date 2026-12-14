"""The four example questions of docs/user_story.md, end to end with real providers.

Needs the serving index (`make ingest`) and spends subscription tokens: up to `token_budget` per question. Run it on its
own: `uv run pytest -m live tests/live/test_pipeline_live.py -k dataset -s`.

The assertions are the invariants of the design, not exact answers (the 20 expected answers do not exist yet):
every claim in the final answer passes the citation check, the run stays within the token budget, an answer file is
written, and a gap-check question ends in "Not in library" or in web findings that all carry a URL.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_lit.pipeline.container import build_pipeline
from rag_lit.profile import load_profile
from rag_lit.settings import REPO_ROOT, Settings
from rag_lit.store.postgres import PostgresStore
from tests.live.conftest import need_claude, need_key

QUESTIONS = {
    "dataset": "For How2Sign, YouTube-ASL and OpenASL, what are the hours, number of signers, and frame rate?",
    "system": "Which text-to-sign systems generate non-manual markers, and how does each one represent them?",
    "survey": "How many Deaf participants did each avatar study have, and what comprehension scores did it report?",
    "gap": "Does any paper report a user study of torso-aware sign rendering?",
}


@pytest.mark.parametrize("name", list(QUESTIONS))
def test_example_question(name: str, tmp_path: Path) -> None:
    need_claude()
    need_key("TYPESAFE_API_KEY")
    need_key("EXA_API_KEY")
    settings = Settings(_env_file=None, data_dir=str(tmp_path))  # type: ignore[call-arg]
    if not PostgresStore(settings.stores.pg_url).catalog(settings.stores.collection).sources:
        pytest.skip("the serving index is empty: run `make ingest`")
    pipeline = build_pipeline(settings, profile=load_profile(REPO_ROOT / "profiles" / "text2sign"))
    result = pipeline.ask(QUESTIONS[name])
    print("\n" + result.markdown)

    final = result.state["final"]
    claims = final["citations"].claims
    assert all(c.passed for c in claims), [c.problems for c in claims if not c.passed]  # S7b
    assert final["tokens_used"] <= settings.token_budget
    assert result.md_path.is_file() and result.json_path.is_file()
    if name == "gap":  # S7c
        assert "Not in library" in result.markdown or all(
            c.origin == "web" and all(x.url for x in c.cited) for c in claims
        )
    if name == "dataset":  # S7e: a library table is cited with its page
        assert any(x.label.startswith("Table") and x.page for c in claims for x in c.cited if x.origin == "library")
