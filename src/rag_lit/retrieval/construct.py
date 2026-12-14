"""Stage 3: query construction (S5). One model call per sub-query proposes search parameters:

| Field                                        | Use                                                                  |
|----------------------------------------------|----------------------------------------------------------------------|
| source_ids, item_types, labels, year_min/max | metadata filter for the library stores                               |
| keywords                                     | keyword half of the hybrid search; all words must match, so at most 3 |
| web_query                                    | query for web search                                                 |

Rules, applied mechanically after the call (``validate_proposal`` and ``relax_filter`` are pure and tested offline):

- Each proposed value is checked against the catalog. A value that is not in it is dropped and listed in ``dropped``. It
  is never guessed or mapped.
- Table labels go only to ``vectorstore``, figure labels only to ``imagestore``. A label is kept only together with exactly
  one source id. ``item_types`` applies to ``vectorstore`` only (section, table).
- Before a filter is used, the number of children it matches is read from the store. If none match, the label condition is
  removed first, then the whole filter. Each removal is listed in ``relaxed``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from rag_lit.domain.models import Catalog, Modality, SearchFilter
from rag_lit.errors import ProviderError
from rag_lit.providers.llm import StructuredLLM
from rag_lit.retrieval.types import LIBRARY_STORES, MODALITY, Construction, SubQuery
from rag_lit.settings import Settings
from rag_lit.store.base import DocumentStore

CONSTRUCT_SYSTEM = """You turn one sub-query of a literature question into search parameters. Do not answer the sub-query.

Return:
- source_ids: the catalog source ids (exact strings from the catalog below) of the library papers that the sub-query names or clearly refers to, for example "WiLoR" -> "WiLoR-hand-localization". Return an empty list when the sub-query does not name a library paper. Do not guess; do not return a name that is not in the catalog.
- item_types: "table", "figure" or "section" only when the sub-query asks for that kind of item (for example "Table 3" -> table). Empty list means all kinds.
- labels: Table or Figure labels that the sub-query names, exactly as in the catalog (for example "Table 3"), only together with exactly one source id. Otherwise an empty list.
- year_min, year_max: only when the sub-query states a publication time range; otherwise null.
- keywords: 1 to 3 words that a matching passage must contain, such as a dataset name, a model name or a metric name. Use an empty string when no word is specific enough.
- web_query: a short web search query for the sub-query.

Library catalog:
{card}"""

CONSTRUCT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "source_ids": {"type": "array", "items": {"type": "string"}},
        "item_types": {"type": "array", "items": {"type": "string", "enum": ["section", "table", "figure"]}},
        "labels": {"type": "array", "items": {"type": "string"}},
        "year_min": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "year_max": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "keywords": {"type": "string"},
        "web_query": {"type": "string"},
    },
    "required": ["source_ids", "item_types", "labels", "year_min", "year_max", "keywords", "web_query"],
    "additionalProperties": False,
}


@dataclass
class Validated:
    sources: list[str]
    labels: list[str]
    item_types: list[str]
    year_min: int | None
    year_max: int | None
    dropped: list[str] = field(default_factory=list)


def _label_matches_store(label: str, store: str) -> bool:
    if store == "vectorstore":
        return label.startswith(("Table", "Untitled table"))
    return label.startswith(("Figure", "Untitled figure"))


def validate_proposal(proposal: dict[str, Any], catalog: Catalog) -> Validated:
    allowed = catalog.source_ids
    dropped = [f"source_id {s}" for s in proposal.get("source_ids", []) if s not in allowed]
    sources = list(dict.fromkeys(s for s in proposal.get("source_ids", []) if s in allowed))
    known_labels = catalog.labels_for(sources)
    labels: list[str] = []
    for label in proposal.get("labels", []):
        if label not in known_labels:
            dropped.append(f"label {label}")
        elif len(sources) != 1:
            dropped.append(f"label {label} (needs exactly one source)")
        else:
            labels.append(label)
    year_min, year_max = proposal.get("year_min"), proposal.get("year_max")
    if year_min is not None and year_max is not None and year_min > year_max:
        dropped.append(f"years {year_min}–{year_max}")
        year_min = year_max = None
    return Validated(sources, labels, list(proposal.get("item_types", [])), year_min, year_max, dropped)


def relax_filter(
    base: SearchFilter, count: Callable[[SearchFilter], int], store: str
) -> tuple[SearchFilter, list[str]]:
    """The first of (full filter, filter without labels, no filter) that matches at least one child."""
    attempts = [("full", base)]
    if base.labels:
        attempts.append(("without labels", replace(base, labels=())))
    attempts.append(("none", SearchFilter()))
    notes: list[str] = []
    for name, candidate in attempts:
        if name == "none" or count(candidate) > 0:
            return candidate, notes
        notes.append(f"{store}: no child matches the filter ({name}); condition removed")
    raise AssertionError("unreachable: the last attempt always returns")


class QueryConstructor:
    def __init__(
        self, llm: StructuredLLM, store: DocumentStore, collection: str, catalog: Catalog, settings: Settings
    ) -> None:
        self.llm, self.store, self.collection, self.catalog = llm, store, collection, catalog
        self.system = CONSTRUCT_SYSTEM.format(card=catalog.card())
        self.max_keywords = 3
        _ = settings  # reserved: per-store limits arrive with phase 2

    def _counter(self, modality: Modality) -> Callable[[SearchFilter], int]:
        return lambda f: self.store.count_matching(self.collection, f, modality)

    def construct(self, sub_query: SubQuery, stores: list[str]) -> Construction:
        library_stores = [s for s in stores if s in LIBRARY_STORES]
        user = (
            f"Sub-query: {sub_query.text}\nEntities: {', '.join(sub_query.entities) or 'none'}\n"
            f"Evidence type: {sub_query.evidence_type}"
        )
        try:
            proposal = self.llm.structured(system=self.system, user=user, schema=CONSTRUCT_SCHEMA, step="construct")
        except ProviderError as error:
            return Construction(
                filters={s: SearchFilter() for s in library_stores}, web_query=sub_query.text, error=str(error)
            )
        checked = validate_proposal(proposal, self.catalog)
        filters: dict[str, SearchFilter] = {}
        relaxed: list[str] = []
        for store in library_stores:
            types = tuple(t for t in checked.item_types if t in ("section", "table")) if store == "vectorstore" else ()
            base = SearchFilter(
                source_ids=tuple(checked.sources),
                item_types=types,
                labels=tuple(label for label in checked.labels if _label_matches_store(label, store)),
                year_min=checked.year_min,
                year_max=checked.year_max,
            )
            modality = MODALITY[store]
            filters[store], notes = relax_filter(base, self._counter(modality), store)
            relaxed += notes
        keywords = " ".join(str(proposal.get("keywords", "")).split()[: self.max_keywords])
        return Construction(
            filters=filters,
            source_ids=checked.sources,
            keywords=keywords,
            web_query=str(proposal.get("web_query", "")).strip() or sub_query.text,
            dropped=checked.dropped,
            relaxed=relaxed,
            proposal=proposal,
        )
