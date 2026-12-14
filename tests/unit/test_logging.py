from __future__ import annotations

import logging

import pytest

from rag_lit.logging import configure_logging, get_logger, redact_secrets


@pytest.mark.parametrize(
    "key",
    ["api_key", "TYPESAFE_API_KEY", "EXA_API_KEY", "auth_token", "client_secret", "password", "Authorization"],
)
def test_redact_secrets_masks_sensitive_keys(key: str) -> None:
    event = {key: "super-secret-value", "source": "alpha", "error": "boom"}
    redacted = redact_secrets(None, "info", event)
    assert redacted[key] == "***"
    assert redacted["source"] == "alpha" and redacted["error"] == "boom"


def test_redact_secrets_leaves_falsy_and_non_secret_values_untouched() -> None:
    event = {"api_key": "", "auth_token": None, "parents": 3, "children": 7}
    redacted = redact_secrets(None, "info", event)
    assert redacted == {"api_key": "", "auth_token": None, "parents": 3, "children": 7}


def test_configure_logging_redacts_secrets_in_json_output(caplog: pytest.LogCaptureFixture) -> None:
    configure_logging("INFO", json=True)
    with caplog.at_level(logging.INFO):
        get_logger("rag_lit.test").info("provider_call", api_key="sk-live-123", step="route")
    assert "sk-live-123" not in caplog.text
    assert '"api_key": "***"' in caplog.text
    assert '"step": "route"' in caplog.text
