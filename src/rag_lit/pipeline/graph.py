"""The active-retrieval loop (docs/design.md) as one LangGraph graph.

```
translate ─Send per sub-query─▶ subquery: route → construct → search → relevance gate
                                      └─ no relevant library item, or the router chose the web → web search + relevance gate
   ▶ generate ▶ grounding: citation check (mechanical) + groundedness gate ─fail→ generate (≤ max_generation_retries)
   ▶ answers: completeness gate ─fail→ web_fill (≤ max_web_rounds) → generate
   ▶ finalize: answer files (Markdown + JSON) in data/answers/
```

Rules of the loop:

- Every node that calls Claude first checks ``tracker.has_room()`` (tokens used + ``budget_reserve`` < ``token_budget``).
  Gate (Jev) and web (Exa) calls are not Claude tokens; they appear in ``log``.
- ``evidence``, ``subquery_results`` and ``log`` append (``operator.add``): ``web_fill`` adds web items and the library
  evidence stays.
- "Not in library" comes from the search record, not from the model (see ``generation/report.py``).
- A claim that fails its checks after the allowed retries is removed from the answer and listed under "Removed claims".
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from rag_lit.domain.models import Catalog, Evidence
from rag_lit.errors import ProviderError
from rag_lit.generation.generator import AnswerGenerator, GenerationRequest
from rag_lit.generation.guardrails import (
    UNIT_MISSING_SUFFIX,
    PageIndex,
    check_answers,
    check_citations,
    check_grounded,
    evidence_by_id,
)
from rag_lit.generation.prompts import GAPS_SYSTEM
from rag_lit.generation.report import build_record, render_markdown, write_answer
from rag_lit.generation.schemas import GAPS_SCHEMA, DraftAnswer
from rag_lit.logging import get_logger
from rag_lit.profile import Profile
from rag_lit.providers.claude_code import BudgetTracker
from rag_lit.providers.gates import Gate
from rag_lit.providers.llm import StructuredLLM
from rag_lit.providers.web import WebSearch
from rag_lit.retrieval.construct import QueryConstructor
from rag_lit.retrieval.router import Router
from rag_lit.retrieval.search import LibrarySearcher, grade_relevance
from rag_lit.retrieval.translate import QueryTranslator
from rag_lit.retrieval.types import LIBRARY_STORES, SubQuery
from rag_lit.settings import Settings

log = get_logger(__name__)


def unique_by_doc(items: list[Evidence]) -> list[Evidence]:
    seen: set[str] = set()
    unique: list[Evidence] = []
    for item in items:
        if item.doc_id not in seen:
            seen.add(item.doc_id)
            unique.append(item)
    return unique


class RagState(TypedDict, total=False):
    question: str
    scope: str
    sub_queries: list[SubQuery]
    evidence: Annotated[list[Evidence], operator.add]
    subquery_results: Annotated[list[dict[str, Any]], operator.add]
    log: Annotated[list[dict[str, Any]], operator.add]
    answer: DraftAnswer | None
    checks: dict[str, Any]
    missing: list[str]
    feedback: str
    generation_retries: int
    round_retries: int
    web_rounds: int
    stopped: str
    final: dict[str, Any]


class BranchState(TypedDict):
    sub_query: SubQuery
    scope: str


@dataclass
class PipelineDeps:
    settings: Settings
    profile: Profile
    catalog: Catalog
    translator: QueryTranslator
    router: Router
    constructor: QueryConstructor
    searcher: LibrarySearcher
    gate: Gate
    generator: AnswerGenerator
    llm: StructuredLLM
    tracker: BudgetTracker
    pages: PageIndex
    web: WebSearch | None = None
    now: Callable[[], datetime] = field(default=datetime.now)


@dataclass
class Answer:
    markdown: str
    md_path: Path
    json_path: Path
    state: dict[str, Any]


class RagPipeline:
    def __init__(self, deps: PipelineDeps) -> None:
        self.d = deps
        self.graph = self._build()

    # ---- nodes ------------------------------------------------------------------------------------------------

    def _translate(self, state: RagState) -> dict[str, Any]:
        result = self.d.translator.translate(state["question"])
        return {
            "scope": result.scope,
            "sub_queries": result.sub_queries,
            "log": [
                {
                    "node": "translate",
                    "scope": result.scope,
                    "sub_queries": len(result.sub_queries),
                    "error": result.error,
                }
            ],
        }

    def _fan_out(self, state: RagState) -> list[Send]:
        return [Send("subquery", {"sub_query": sq, "scope": state["scope"]}) for sq in state["sub_queries"]]

    def _subquery(self, branch: BranchState) -> dict[str, Any]:
        sub_query, scope, d = branch["sub_query"], branch["scope"], self.d
        if not d.tracker.has_room():
            return {
                "subquery_results": [{"sub_query": sub_query.text, "library_found": False, "skipped": "token budget"}],
                "log": [{"node": "subquery", "sub_query": sub_query.text, "skipped": "token budget"}],
            }
        r = d.settings.retrieval
        route = d.router.route(sub_query, scope)
        construction = d.constructor.construct(sub_query, route.stores)
        library_docs: list[Evidence] = []
        for store in (s for s in route.stores if s in LIBRARY_STORES):
            if scope == "cross_document":
                library_docs += d.searcher.search(
                    sub_query.text, store, construction.filters[store], r.k_per_source, construction.keywords,
                    construction.source_ids or d.catalog.source_ids,
                )  # fmt: skip
            else:
                k = r.k_single if scope == "single_lookup" else r.k_open
                library_docs += d.searcher.search(
                    sub_query.text, store, construction.filters[store], k, construction.keywords
                )
        library = grade_relevance(d.gate, sub_query.text, library_docs, d.settings.gates.relevance_min)
        web_kept: list[Evidence] = []
        web_count = 0
        errors: list[str] = []
        if "websearch" in route.stores or not library.kept:
            if d.web is None:
                errors.append("web search: not configured")
            else:
                try:
                    found = d.web.search(construction.web_query, d.settings.web.results)
                    web_count = len(found)
                    web_kept = grade_relevance(d.gate, sub_query.text, found, d.settings.gates.relevance_min).kept
                except ProviderError as error:
                    errors.append(f"web search: {str(error)[:200]}")
        kept = [e.model_copy(update={"sub_query": sub_query.text}) for e in [*library.kept, *web_kept]]
        best = sorted(
            zip(library.scores, [e.label or e.heading_path[-60:] for e in library_docs], strict=True), reverse=True
        )[:3]
        return {
            "evidence": kept,
            "subquery_results": [
                {
                    "sub_query": sub_query.text, "stores": route.stores, "uncovered_entities": route.uncovered_entities,
                    "filters": {s: f.describe() for s, f in construction.filters.items()}, "keywords": construction.keywords,
                    "web_query": construction.web_query, "dropped": construction.dropped, "relaxed": construction.relaxed,
                    "library_candidates": len(library_docs), "library_kept": len(library.kept),
                    "web_candidates": web_count, "web_kept": len(web_kept), "library_found": bool(library.kept),
                    "best_library_scores": [[round(s, 3), label] for s, label in best],
                }
            ],
            "log": [
                {
                    "node": "subquery", "sub_query": sub_query.text, "route_error": route.error,
                    "construct_error": construction.error, "errors": errors, "gate_usage": library.usage,
                }
            ],
        }  # fmt: skip

    def _generate(self, state: RagState) -> dict[str, Any]:
        d = self.d
        question = state["question"]
        if not d.tracker.has_room():
            answer = state.get("answer") or DraftAnswer(missing=[question], error="stopped: token budget")
            return {
                "answer": answer,
                "stopped": "token budget",
                "log": [{"node": "generate", "skipped": "token budget"}],
            }
        evidence = unique_by_doc(state["evidence"])
        no_library = [r["sub_query"] for r in state["subquery_results"] if not r["library_found"]]
        draft = d.generator.generate(
            GenerationRequest(
                question=question,
                scope=state["scope"],
                evidence=evidence,
                requirements=d.profile.requirements.thresholds,
                setup=d.profile.requirements.setup,
                feedback=state.get("feedback", ""),
                no_library=no_library,
            )
        )
        return {
            "answer": draft,
            "log": [
                {
                    "node": "generate",
                    "evidence_items": len(draft.evidence_ids),
                    "claims": len(draft.claims),
                    "error": draft.error,
                }
            ],
        }

    def _grounding(self, state: RagState) -> dict[str, Any]:
        d, answer = self.d, state["answer"]
        assert answer is not None
        evidence = evidence_by_id(answer, state["evidence"])
        citations = check_citations(answer, evidence, d.profile.requirements.thresholds, d.pages)
        scores, usage = check_grounded(d.gate, answer, evidence)
        weak = [n for n, s in enumerate(scores) if s < d.settings.gates.grounded_min]
        failed = sorted(set(citations.failed) | set(weak))
        problems = citations.problems + [
            f"claim {n + 1}: the quotes do not support the claim (gate P(yes) = {scores[n]:.2f})" for n in weak
        ]
        unbacked_summary = not answer.claims and bool(answer.summary.strip()) and not answer.error
        if unbacked_summary:
            problems.append("summary: makes statements without any cited claim")
        needs_fix = bool(failed) or unbacked_summary
        checks = {"failed": failed, "problems": problems, "grounded_scores": scores}
        entry = [{"node": "grounding", "claims": len(answer.claims), "failed": failed, "gate_usage": usage}]
        retries = state.get("generation_retries", 0)
        round_retries = state.get("round_retries", 0)
        if (
            needs_fix
            and not answer.error
            and round_retries < d.settings.loop.max_generation_retries
            and d.tracker.has_room()
        ):
            return {
                "checks": checks | {"next": "generate"}, "feedback": "\n".join(problems),
                "generation_retries": retries + 1, "round_retries": round_retries + 1, "log": entry,
            }  # fmt: skip
        if needs_fix:
            removed = [
                answer.claims[n].model_dump() | {"problems": [p for p in problems if p.startswith(f"claim {n + 1}:")]}
                for n in failed
            ]
            # The summary was written before any claim was checked, so it may rest on removed or absent claims. It is
            # withheld (the report says so); the model's text stays in `withheld_summary` for the JSON record.
            answer = answer.model_copy(
                update={
                    "claims": [c for n, c in enumerate(answer.claims) if n not in failed],
                    "removed_claims": removed,
                    "summary": "",
                    "withheld_summary": answer.summary,
                }
            )
        return {"answer": answer, "checks": checks | {"next": "answers"}, "feedback": "", "log": entry}

    def _after_grounding(self, state: RagState) -> str:
        return str(state["checks"]["next"])

    def _answers(self, state: RagState) -> dict[str, Any]:
        d, answer = self.d, state["answer"]
        assert answer is not None
        if answer.error:
            return {
                "checks": state["checks"] | {"answers": None, "next": "finalize"}, "missing": answer.missing,
                "log": [{"node": "answers", "skipped": answer.error}],
            }  # fmt: skip
        score, passed, missing, usage = check_answers(d.gate, state["question"], answer, d.settings.gates.answers_min)
        web_allowed = (
            d.web is not None and state.get("web_rounds", 0) < d.settings.loop.max_web_rounds and d.tracker.has_room()
        )
        # Only content incompleteness (gate score < answers_min) triggers web search; unit-formatting omissions stay in `missing`.
        needs_web = score < d.settings.gates.answers_min
        next_node = "web_fill" if needs_web and web_allowed else "finalize"
        return {
            "checks": state["checks"] | {"answers": {"score": score, "passed": passed}, "next": next_node},
            "missing": missing,
            "log": [{"node": "answers", "score": round(score, 3), "passed": passed, "gate_usage": usage}],
        }

    def _after_answers(self, state: RagState) -> str:
        return str(state["checks"]["next"])

    def _web_fill(self, state: RagState) -> dict[str, Any]:
        d = self.d
        assert d.web is not None
        missing = [m for m in state.get("missing", []) if not m.endswith(UNIT_MISSING_SUFFIX)] or [state["question"]]
        try:
            raw = d.llm.structured(
                system=GAPS_SYSTEM,
                user=f"Question: {state['question']}\nUnresolved parts:\n" + "\n".join(f"- {m}" for m in missing),
                schema=GAPS_SCHEMA,
                step="web_queries",
            )
            queries = [str(q) for q in raw.get("queries", [])][:3] or list(missing)[:3]
        except ProviderError:
            queries = list(missing)[:3]
        found: list[Evidence] = []
        errors: list[str] = []
        for query in queries:
            try:
                results = d.web.search(query, d.settings.web.results)
                graded = grade_relevance(d.gate, query, results, d.settings.gates.relevance_min)
                found += [e.model_copy(update={"sub_query": f"gap: {query}"}) for e in graded.kept]
            except ProviderError as error:
                errors.append(f"{query}: {str(error)[:200]}")
        return {
            "evidence": found,
            "web_rounds": state.get("web_rounds", 0) + 1,
            "round_retries": 0,
            "log": [{"node": "web_fill", "queries": queries, "kept": len(found), "errors": errors}],
        }

    def _finalize(self, state: RagState) -> dict[str, Any]:
        d, answer = self.d, state["answer"]
        assert answer is not None
        evidence = evidence_by_id(answer, state["evidence"])
        citations = check_citations(answer, evidence, d.profile.requirements.thresholds, d.pages)
        now = d.now()
        retries, rounds, stopped = (
            state.get("generation_retries", 0),
            state.get("web_rounds", 0),
            state.get("stopped", ""),
        )
        markdown = render_markdown(
            question=state["question"], scope=state["scope"], answer=answer, citations=citations,
            subquery_results=state["subquery_results"], requirements=d.profile.requirements,
            missing=state.get("missing", []), generation_retries=retries, web_rounds=rounds, stopped=stopped,
            tracker=d.tracker, token_budget=d.settings.token_budget, now=now,
        )  # fmt: skip
        record = build_record(
            question=state["question"], scope=state["scope"], sub_queries=state["sub_queries"],
            subquery_results=state["subquery_results"], answer=answer, citations=citations, checks=state["checks"],
            evidence=evidence, evidence_total=len({e.doc_id for e in state["evidence"]}),
            requirements=d.profile.requirements, tracker=d.tracker, token_budget=d.settings.token_budget,
            generation_retries=retries, web_rounds=rounds, stopped=stopped, log=state["log"],
        )  # fmt: skip
        md_path, json_path = write_answer(d.settings.answers_dir, state["question"], markdown, record, now)
        return {
            "final": {
                "markdown": markdown, "md": str(md_path), "json": str(json_path), "citations": citations,
                "tokens_used": d.tracker.used,
            }
        }  # fmt: skip

    # ---- graph ------------------------------------------------------------------------------------------------

    def _build(self) -> Any:
        graph = StateGraph(RagState)
        graph.add_node("translate", self._translate)
        graph.add_node("subquery", self._subquery, input_schema=BranchState)  # type: ignore[arg-type]
        graph.add_node("generate", self._generate)
        graph.add_node("grounding", self._grounding)
        graph.add_node("answers", self._answers)
        graph.add_node("web_fill", self._web_fill)
        graph.add_node("finalize", self._finalize)
        graph.add_edge(START, "translate")
        graph.add_conditional_edges("translate", self._fan_out, ["subquery"])
        graph.add_edge("subquery", "generate")
        graph.add_edge("generate", "grounding")
        graph.add_conditional_edges("grounding", self._after_grounding, ["generate", "answers"])
        graph.add_conditional_edges("answers", self._after_answers, ["web_fill", "finalize"])
        graph.add_edge("web_fill", "generate")
        graph.add_edge("finalize", END)
        return graph.compile()

    def initial_state(self, question: str) -> RagState:
        return {
            "question": question, "scope": "", "sub_queries": [], "evidence": [], "subquery_results": [], "log": [],
            "answer": None, "checks": {}, "missing": [], "feedback": "", "generation_retries": 0, "round_retries": 0, "web_rounds": 0,
            "stopped": "", "final": {},
        }  # fmt: skip

    def config(self) -> dict[str, Any]:
        return {"max_concurrency": self.d.settings.loop.max_concurrency, "recursion_limit": 50}

    def ask(self, question: str) -> Answer:
        self.d.tracker.records.clear()  # one budget per question
        state: dict[str, Any] = self.graph.invoke(self.initial_state(question), config=self.config())
        final = state["final"]
        return Answer(final["markdown"], Path(final["md"]), Path(final["json"]), state)
