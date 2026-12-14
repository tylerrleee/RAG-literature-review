"""Data passed between the retrieval stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_lit.domain.models import Modality, SearchFilter

Scope = Literal["single_lookup", "cross_document", "open_ended"]
EvidenceType = Literal["text", "table", "figure", "any"]
STORES = ("vectorstore", "imagestore", "websearch")
LIBRARY_STORES = ("vectorstore", "imagestore")
MODALITY: dict[str, Modality] = {"vectorstore": "text", "imagestore": "figure"}


class SubQuery(BaseModel):
    text: str
    entities: list[str] = Field(default_factory=list)
    evidence_type: EvidenceType = "any"


class Translation(BaseModel):
    scope: Scope
    rationale: str = ""
    sub_queries: list[SubQuery]
    error: str | None = None


@dataclass
class RouteResult:
    stores: list[str]
    uncovered_entities: list[str] = field(default_factory=list)
    entity_sources: dict[str, dict[str, int]] = field(default_factory=dict)
    reason: str = ""
    error: str | None = None


@dataclass
class Construction:
    filters: dict[str, SearchFilter]  # one entry per library store in the route; an empty filter means "no condition"
    source_ids: list[str] = field(default_factory=list)
    keywords: str = ""
    web_query: str = ""
    dropped: list[str] = field(default_factory=list)
    relaxed: list[str] = field(default_factory=list)
    proposal: dict[str, Any] | None = None
    error: str | None = None
