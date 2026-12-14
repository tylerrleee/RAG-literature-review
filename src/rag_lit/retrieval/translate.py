"""Stage 1: intent and scope classification, and sub-query decomposition (S3).

- ``scope`` sets how broad the retrieval is: ``single_lookup`` (one fact from one source), ``cross_document`` (a comparison
  or a list across several works), ``open_ended`` (a broad question with no single value).
- Each sub-query names its entities and the evidence type it most likely needs (text, table, figure or any).

If the model call fails, returns nothing usable or returns no sub-query, the translator does not fail: it returns the
question as the only sub-query with scope ``open_ended`` and names the reason in ``error``.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from rag_lit.errors import ProviderError
from rag_lit.profile import Profile
from rag_lit.providers.llm import StructuredLLM
from rag_lit.retrieval.types import SubQuery, Translation
from rag_lit.settings import Settings

TRANSLATE_SYSTEM = """You prepare questions for a literature library about {domain}.

Do not answer the question. Return its scope and its sub-queries.

Scope:
- single_lookup: the question asks for one fact or value from one work.
- cross_document: the question compares works, or asks for the same facts across several named works, or asks "which works/systems/datasets ..." across the library.
- open_ended: the question is broad or exploratory and has no single value to find.

Sub-queries:
- Write at most {max_sub_queries} sub-queries. Each sub-query asks about one entity or one aspect, so that one search can answer it.
- When a question asks for several attributes of several named entities, write one sub-query per entity and list all the attributes in it (for example "How2Sign: size in hours, number of signers, frame rate").
- Write each sub-query as a search request: name the entity, the metric and the unit. Keep the words of the question; do not add facts.
- entities: the names of datasets, systems, papers, models, methods or requirement ids that the sub-query mentions, spelled as in the question. Do not add entities that the question does not name.
- evidence_type: "table" when the answer is most likely a value in a results or dataset table; "figure" when it is most likely in a diagram, plot or example image; "text" when it is a statement or description; "any" when you cannot tell.
- If the question is already atomic, return it as the only sub-query."""

TRANSLATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scope": {"type": "string", "enum": ["single_lookup", "cross_document", "open_ended"]},
        "rationale": {"type": "string"},
        "sub_queries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "evidence_type": {"type": "string", "enum": ["text", "table", "figure", "any"]},
                },
                "required": ["text", "entities", "evidence_type"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scope", "rationale", "sub_queries"],
    "additionalProperties": False,
}


class QueryTranslator:
    def __init__(self, llm: StructuredLLM, settings: Settings, profile: Profile) -> None:
        self.llm = llm
        self.max_sub_queries = settings.loop.max_sub_queries
        self.system = TRANSLATE_SYSTEM.format(domain=profile.domain, max_sub_queries=self.max_sub_queries)

    def translate(self, question: str) -> Translation:
        fallback = Translation(
            scope="open_ended", sub_queries=[SubQuery(text=question, entities=[], evidence_type="any")]
        )
        try:
            raw = self.llm.structured(
                system=self.system, user=f"Question: {question}", schema=TRANSLATE_SCHEMA, step="translate"
            )
            parsed = Translation.model_validate(raw)
        except ProviderError as error:
            return fallback.model_copy(update={"error": str(error)})
        except ValidationError as error:
            return fallback.model_copy(update={"error": f"invalid structured output: {error.errors()[0]['msg']}"})
        if not parsed.sub_queries:
            return fallback.model_copy(update={"error": "no sub-query returned"})
        return parsed.model_copy(update={"sub_queries": parsed.sub_queries[: self.max_sub_queries]})
