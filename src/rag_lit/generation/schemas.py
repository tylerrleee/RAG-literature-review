"""The draft answer: what the generator returns and what the guardrails check.

``ANSWER_SCHEMA`` is the JSON Schema that goes to ``claude -p --json-schema``. It is written by hand, not derived from the
pydantic models: Claude Code's schema support is narrower than pydantic's output (no ``$ref``), and this form is the one
the S7 notebook ran. ``tests/unit/test_generation.py`` fails if the schema and the models drift apart.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MatchValue = Literal["yes", "partial", "no", "unknown", "not_applicable"]
NO_THRESHOLD = "no threshold in requirements.yaml"


class _LlmModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class EvidenceRef(_LlmModel):
    id: str
    quote: str
    cells: list[str] = Field(default_factory=list)
    read_from_image: bool = False


class SetupMatch(_LlmModel):
    source_setup: str = ""
    project_id: str = ""
    match: MatchValue = "not_applicable"


class Verdict(_LlmModel):
    req_id: str
    result: str  # "pass" | "fail" | NO_THRESHOLD


class Claim(_LlmModel):
    text: str
    value: str = ""
    unit: str = ""
    evidence: list[EvidenceRef] = Field(default_factory=list)
    setup_match: SetupMatch = Field(default_factory=SetupMatch)
    verdict: Verdict | None = None


class DraftAnswer(_LlmModel):
    summary: str = ""
    claims: list[Claim] = Field(default_factory=list)
    not_in_library: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    # Set by the pipeline, not by the model:
    error: str | None = None
    evidence_ids: dict[str, str] = Field(default_factory=dict)  # "E1" -> doc_id
    removed_claims: list[dict[str, Any]] = Field(default_factory=list)
    # The model's summary, kept for the JSON record only when a removed claim made the pipeline withhold it.
    withheld_summary: str = ""


ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "value": {"type": "string"},
                    "unit": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "quote": {"type": "string"},
                                "cells": {"type": "array", "items": {"type": "string"}},
                                "read_from_image": {"type": "boolean"},
                            },
                            "required": ["id", "quote", "cells", "read_from_image"],
                            "additionalProperties": False,
                        },
                    },
                    "setup_match": {
                        "type": "object",
                        "properties": {
                            "source_setup": {"type": "string"},
                            "project_id": {"type": "string"},
                            "match": {"type": "string", "enum": ["yes", "partial", "no", "unknown", "not_applicable"]},
                        },
                        "required": ["source_setup", "project_id", "match"],
                        "additionalProperties": False,
                    },
                    "verdict": {
                        "anyOf": [
                            {"type": "null"},
                            {
                                "type": "object",
                                "properties": {
                                    "req_id": {"type": "string"},
                                    "result": {"type": "string", "enum": ["pass", "fail"]},
                                },
                                "required": ["req_id", "result"],
                                "additionalProperties": False,
                            },
                        ]
                    },
                },
                "required": ["text", "value", "unit", "evidence", "setup_match", "verdict"],
                "additionalProperties": False,
            },
        },
        "not_in_library": {"type": "array", "items": {"type": "string"}},
        "missing": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "claims", "not_in_library", "missing"],
    "additionalProperties": False,
}

GAPS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}
