"""Stage 2: route each sub-query to search stores (S4).

| Store         | Holds                                              | Selected when                                          |
|---------------|----------------------------------------------------|--------------------------------------------------------|
| `vectorstore` | sections and tables of the library papers          | the library can cover the topic                        |
| `imagestore`  | figures of the library papers (phase 2)            | the answer can be in a diagram, plot or example image  |
| `websearch`   | the open web                                       | a named work is not in the library, or current facts   |

The router combines two signals ("keyword match + meaning"):

1. Meaning: the model picks stores from the library catalog card.
2. Keyword match and source counts: each entity of the sub-query is counted in the indexed text, per source, ignoring
   case, spaces and punctuation. An entity that no source contains, and that is not a catalog source id or title, adds
   ``websearch``. This rule is mechanical, so a missing work always goes to the web.

Only the stores in ``[rag.retrieval] stores`` are offered to the model and returned. If the model returns no usable store
or the call fails, the router uses ``vectorstore`` (plus the coverage rule) and names the reason in ``error``.
"""

from __future__ import annotations

from typing import Any

from rag_lit.domain.models import Catalog
from rag_lit.errors import ProviderError
from rag_lit.providers.llm import StructuredLLM
from rag_lit.retrieval.types import MODALITY, STORES, RouteResult, SubQuery
from rag_lit.settings import Settings
from rag_lit.store.base import DocumentStore
from rag_lit.text import alnum

STORE_HELP = {
    "vectorstore": "the sections and tables of the papers in the library catalog below.",
    "imagestore": "the figures of the same papers (diagrams, pipelines, plots, qualitative examples).",
    "websearch": "the open web.",
}
STORE_RULES = {
    "vectorstore": "Choose vectorstore when the library papers can cover the topic of the sub-query, also when they cover it only in their related-work sections.",
    "imagestore": 'Add imagestore when the answer can be in a figure, and always when the evidence type is "figure".',
    "websearch": "Add websearch when the sub-query names a work, dataset or system that is not one of the library papers and that the library papers may not describe, or when it asks about recent or current information.",
}


def build_route_system(enabled: list[str], card: str) -> str:
    stores = [s for s in STORES if s in enabled]
    lines = [f"- {s}: {STORE_HELP[s]}" for s in stores]
    rules = (
        ["- Choose one or more stores."]
        + [f"- {STORE_RULES[s]}" for s in stores]
        + ['- In "reason", give one sentence.']
    )
    return (
        "You route one sub-query of a literature question to search stores. Do not answer the sub-query.\n\n"
        "Stores:\n" + "\n".join(lines) + "\n\nRules:\n" + "\n".join(rules) + f"\n\nLibrary catalog:\n{card}"
    )


def route_schema(enabled: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "stores": {"type": "array", "items": {"type": "string", "enum": [s for s in STORES if s in enabled]}},
            "reason": {"type": "string"},
        },
        "required": ["stores", "reason"],
        "additionalProperties": False,
    }


class Router:
    def __init__(
        self, llm: StructuredLLM, store: DocumentStore, collection: str, catalog: Catalog, settings: Settings
    ) -> None:
        self.llm, self.store, self.collection, self.catalog = llm, store, collection, catalog
        self.enabled = list(settings.retrieval.stores)
        self.system = build_route_system(self.enabled, catalog.card())
        self.schema = route_schema(self.enabled)
        self._names = catalog.names_norm()

    def _pick(self, sub_query: SubQuery, scope: str) -> tuple[list[str], str, str | None]:
        user = (
            f"Scope of the full question: {scope}\nSub-query: {sub_query.text}\n"
            f"Entities: {', '.join(sub_query.entities) or 'none'}\nEvidence type: {sub_query.evidence_type}"
        )
        try:
            raw = self.llm.structured(system=self.system, user=user, schema=self.schema, step="route")
        except ProviderError as error:
            return ["vectorstore"], "", str(error)
        stores = [s for s in raw.get("stores", []) if s in self.enabled]
        if not stores:
            return ["vectorstore"], str(raw.get("reason", "")), "no store returned"
        return stores, str(raw.get("reason", "")), None

    def route(self, sub_query: SubQuery, scope: str) -> RouteResult:
        picked, reason, error = self._pick(sub_query, scope)
        modality = MODALITY["vectorstore"]
        entity_sources: dict[str, dict[str, int]] = {}
        uncovered: list[str] = []
        for entity in sub_query.entities:
            norm = alnum(entity)
            sources = self.store.entity_sources(self.collection, norm, modality) if norm else {}
            entity_sources[entity] = sources
            in_catalog = any(norm in name for name in self._names.values())
            if norm and not sources and not in_catalog:
                uncovered.append(entity)
        stores = [s for s in STORES if s in self.enabled and (s in picked or (s == "websearch" and uncovered))]
        if not stores:
            stores = ["vectorstore"]
        return RouteResult(stores, uncovered, entity_sources, reason, error)
