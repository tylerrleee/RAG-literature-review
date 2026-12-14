from __future__ import annotations

from pathlib import Path

import pytest

from rag_lit import cli, doctor
from rag_lit.settings import REPO_ROOT
from tests.conftest import SMOKE_CORPUS
from tests.fakes import FakeStore


@pytest.fixture
def shared_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeStore:
    """One in-memory store for every command in a test, and answers written under tmp_path."""
    store = FakeStore()
    monkeypatch.setattr("rag_lit.pipeline.container.default_store", lambda settings: store)
    monkeypatch.setenv("RAG_PROFILE__PATH", str(REPO_ROOT / "profiles" / "text2sign"))
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    return store


def test_the_parser_knows_every_command() -> None:
    parser = cli.build_parser()
    for argv in (
        ["doctor"],
        ["db", "migrate"],
        ["db", "reset", "--yes"],
        ["ingest", "--prune"],
        ["ask", "q?", "--offline"],
    ):
        assert parser.parse_args(argv).command == argv[0]
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_doctor_prints_each_check_and_exits_non_zero_on_a_required_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    checks = [doctor.Check("postgres", False, "down"), doctor.Check("mps", True, "ok", required=False)]
    monkeypatch.setattr(doctor, "run_checks", lambda settings: checks)
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  postgres" in out and "PASS  mps" in out


def test_db_reset_refuses_without_confirmation(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["db", "reset"]) == 2
    assert "pass --yes" in capsys.readouterr().err


def test_offline_ingest_then_ask_end_to_end(
    shared_store: FakeStore, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    corpus, collection = str(SMOKE_CORPUS), "offline-demo"
    assert cli.main(["ingest", "--offline", "--corpus", corpus, "--collection", collection]) == 0
    assert "added 3, updated 0, unchanged 0, deleted 0, failed 0" in capsys.readouterr().out

    assert cli.main(["ingest", "--offline", "--corpus", corpus, "--collection", collection]) == 0
    assert "added 0, updated 0, unchanged 3" in capsys.readouterr().out

    assert cli.main(["ask", "--offline", "--collection", collection, "What kappa did the annotators reach?"]) == 0
    captured = capsys.readouterr()
    assert "kappa of 0.91" in captured.out and "## Claims from the library" in captured.out
    assert "saved:" in captured.err and list((tmp_path / "data" / "answers").glob("*.md"))


def test_a_library_error_prints_its_code_and_exits_2(
    shared_store: FakeStore, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["ask", "--offline", "--collection", "nothing-here", "anything?"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("config_error: collection 'nothing-here' is empty") and "rag-lit ingest" in err


def test_an_ingest_with_a_broken_bundle_exits_1_and_names_it(
    shared_store: FakeStore, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import shutil

    corpus = tmp_path / "corpus"
    shutil.copytree(SMOKE_CORPUS, corpus)
    (corpus / "gamma-hand-model" / "assets" / "meta" / "text.txt").unlink()
    assert cli.main(["ingest", "--offline", "--corpus", str(corpus), "--collection", "c"]) == 1
    captured = capsys.readouterr()
    assert "added 2" in captured.out and "failed 1" in captured.out and "FAILED gamma-hand-model" in captured.err
