"""The interface the retrieval and generation stages use for model calls that return JSON.

Stages depend on ``StructuredLLM``, not on a vendor class. ``ClaudeCodeChatModel`` is the real implementation;
``tests/fakes.py::ScriptedLLM`` is the test double; ``UnavailableLLM`` makes a stage degrade loudly when no model is
configured (the stage records the error text and uses its fallback).
"""

from __future__ import annotations

from typing import Any, Protocol

from rag_lit.errors import ProviderError


class StructuredLLM(Protocol):
    def structured(
        self, *, system: str, user: str, schema: dict[str, Any], step: str, answer: bool = False
    ) -> dict[str, Any]:
        """Return the JSON object that matches ``schema``.

        ``step`` names the call in the token record ("translate", "route", ...). ``answer=True`` selects the answer
        model and effort instead of the structured-call model. Raises ``ProviderError`` when the call fails or
        returns no structured output.
        """
        ...


class UnavailableLLM:
    """Stands in when no model is configured. Every call raises, so each stage takes its documented fallback."""

    def structured(
        self, *, system: str, user: str, schema: dict[str, Any], step: str, answer: bool = False
    ) -> dict[str, Any]:
        raise ProviderError("no LLM configured", hint="run with a Claude Code login, or accept the offline fallbacks")
