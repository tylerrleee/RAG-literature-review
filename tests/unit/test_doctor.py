from __future__ import annotations

import pytest

from rag_lit import doctor
from rag_lit.errors import ConfigError, RagError
from tests.conftest import make_settings

LOCK = {"rag_embedder": {"repo": "BAAI/bge-m3", "revision": "abc1234567890"}}


def test_embedder_revision_comes_from_the_lock() -> None:
    assert doctor.embedder_revision(make_settings(), LOCK) == "abc1234567890"


def test_a_lock_for_another_model_fails_closed() -> None:
    other = {"rag_embedder": {"repo": "other/model", "revision": "x"}}
    with pytest.raises(ConfigError, match="other/model"):
        doctor.embedder_revision(make_settings(), other)


def test_missing_lock_entry_fails_closed() -> None:
    with pytest.raises(ConfigError, match="None"):
        doctor.embedder_revision(make_settings(), {})


def test_shipped_lock_pins_the_configured_embedder() -> None:
    assert doctor.check_config(make_settings()).ok


@pytest.mark.parametrize(
    "checks, code",
    [
        ([doctor.Check("a", True, "")], 0),
        ([doctor.Check("a", False, "", required=False)], 0),
        ([doctor.Check("a", True, ""), doctor.Check("b", False, "")], 1),
    ],
)
def test_exit_code_counts_only_required_failures(checks: list[doctor.Check], code: int) -> None:
    assert doctor.exit_code(checks) == code


def test_render_shows_status_per_check() -> None:
    text = doctor.render([doctor.Check("db", True, "ok"), doctor.Check("mps", False, "no", required=False)])
    assert text.splitlines()[0].startswith("PASS") and text.splitlines()[1].startswith("WARN")


def test_errors_carry_code_and_hint() -> None:
    error = RagError("boom", hint="try again")
    assert str(error) == "boom (try again)" and error.code == "rag_error"
