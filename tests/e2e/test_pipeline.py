"""The whole loop on the smoke corpus, offline: a scripted model, lexical gates, a fake web.

These are the S7 checks of the notebook (S7b–S7g) plus the failure paths that a live run rarely hits. The gates are
lexical here, so the thresholds are set for them (``grounded_min`` and ``answers_min`` 0.3); real thresholds come from
calibrating Jev on the 20 test questions.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from rag_lit.domain.models import Evidence
from rag_lit.errors import ConfigError, IndexMismatchError, ProviderError
from rag_lit.pipeline.container import build_pipeline
from rag_lit.pipeline.graph import RagPipeline
from rag_lit.providers.claude_code import ClaudeCodeChatModel
from rag_lit.providers.fakes import FakeWeb, HashingEmbeddings, LexicalGate
from rag_lit.providers.gates import GateScores
from tests.conftest import Index, make_settings
from tests.fakes import FakeStore, ScriptedLLM

NOW = datetime(2026, 12, 13, 12, 0)
ALPHA = "alpha-signs-dataset"
ITEM = re.compile(r'<item id="(E\d+)" origin="(\w+)" source="([^"]*)" title="[^"]*" type="(\w+)" label="([^"]*)"')
DATASET_Q = "For AlphaSigns, what are the hours, signers and frame rate?"
TORSO_Q = "Does any paper report a user study of torso-aware sign rendering?"


def settings(**overrides: Any) -> Any:
    gates = {"relevance_min": 0.5, "grounded_min": 0.3, "answers_min": 0.3} | overrides.pop("gates", {})
    return make_settings(gates=gates, **overrides)


def items(user: str) -> list[dict[str, str]]:
    return [dict(zip(("id", "origin", "source", "type", "label"), m, strict=True)) for m in ITEM.findall(user)]


def claim(
    eid: str,
    quote: str,
    *,
    text: str = "claim",
    value: str = "",
    unit: str = "",
    cells: list[str] | None = None,
    verdict: Any = None,
) -> dict[str, Any]:
    return {
        "text": text, "value": value, "unit": unit, "verdict": verdict,
        "evidence": [{"id": eid, "quote": quote, "cells": cells or [], "read_from_image": False}],
        "setup_match": {"source_setup": "", "project_id": "", "match": "not_applicable"},
    }  # fmt: skip


def answer(*claims: dict[str, Any], summary: str = "summary", missing: list[str] | None = None) -> dict[str, Any]:
    return {"summary": summary, "claims": list(claims), "not_in_library": [], "missing": missing or []}


def sub_query(text: str, *entities: str) -> dict[str, Any]:
    return {
        "scope": "single_lookup",
        "rationale": "",
        "sub_queries": [{"text": text, "entities": list(entities), "evidence_type": "any"}],
    }


ROUTE = {"stores": ["vectorstore"], "reason": ""}
NO_FILTER = {
    "source_ids": [],
    "item_types": [],
    "labels": [],
    "year_min": None,
    "year_max": None,
    "keywords": "",
    "web_query": "w",
}


def dataset_script(generate: Any = None) -> dict[str, Any]:
    def table_answer(system: str, user: str) -> dict[str, Any]:
        table = next(i for i in items(user) if i["label"] == "Table 1")
        return answer(
            claim(
                table["id"],
                "| AlphaSigns | 80 | 11 | 30 |",
                text="AlphaSigns has 80 hours of video",
                value="80",
                unit="hours",
                cells=["80", "11", "30"],
            ),
            summary="AlphaSigns has 80 hours.",
        )

    return {
        "translate": sub_query("AlphaSigns corpus: hours, signers, frame rate", "AlphaSigns"),
        "route": ROUTE,
        "construct": NO_FILTER | {"source_ids": [ALPHA], "keywords": "signers", "web_query": "AlphaSigns corpus"},
        "generate": generate or table_answer,
    }


def pipeline(index: Index, script: dict[str, Any], *, web: Any = None, gate: Any = None, **kw: Any) -> RagPipeline:
    return build_pipeline(
        kw.pop("settings", None) or settings(), store=index.store, embedder=index.embedder, llm=ScriptedLLM(script),
        profile=index.profile,
        gate=gate or LexicalGate(), web=web, now=lambda: NOW, **kw,
    )  # fmt: skip


def logged(state: dict[str, Any], node: str) -> list[dict[str, Any]]:
    return [entry for entry in state["log"] if entry["node"] == node]


# ---- the happy path: S7b, S7e -------------------------------------------------------------------------------------


def test_a_dataset_question_is_answered_with_value_unit_and_a_cited_table_page(smoke_index: Index) -> None:
    result = pipeline(smoke_index, dataset_script()).ask(DATASET_Q)
    md = result.markdown
    assert "## Claims from the library" in md and "1. AlphaSigns has 80 hours of video — **80 hours**" in md
    assert (
        'AlphaSigns: A Continuous ASL Corpus (alpha-signs-dataset), Table 1, p. 2: "| AlphaSigns | 80 | 11 | 30 |" Cells: 80, 11, 30.'
        in md
    )
    assert "Not in library" not in md and "Removed claims" not in md
    final = result.state["final"]
    assert all(r.passed for r in final["citations"].claims)  # S7b
    assert result.state["subquery_results"][0]["library_found"] is True
    assert result.state["generation_retries"] == 0 and result.state["web_rounds"] == 0


def test_the_answer_is_saved_as_markdown_and_json(smoke_index: Index) -> None:
    result = pipeline(smoke_index, dataset_script()).ask(DATASET_Q)
    assert result.md_path.parent == smoke_index.settings.answers_dir
    assert result.md_path.name == "20261213-120000-for-alphasigns-what-are-the-hours-signers-and-fram.md"
    assert result.md_path.read_text() == result.markdown
    record = json.loads(result.json_path.read_text())
    assert record["question"] == DATASET_Q and record["scope"] == "single_lookup" and record["prompt_version"] == "1"
    assert record["citations"]["claims"][0]["cited"][0]["page"] == 2
    assert record["subquery_results"][0]["filters"]["vectorstore"] == {"source_ids": [ALPHA]}
    assert {e["id"] for e in record["evidence"]} <= {f"E{n}" for n in range(1, 31)}


def test_the_stages_see_the_filter_and_keywords_that_the_constructor_made(smoke_index: Index) -> None:
    result = pipeline(smoke_index, dataset_script()).ask(DATASET_Q)
    entry = result.state["subquery_results"][0]
    assert (entry["keywords"], entry["stores"], entry["dropped"], entry["relaxed"]) == (
        "signers",
        ["vectorstore"],
        [],
        [],
    )


# ---- "not in library", web findings, requirements: S7c, S7d --------------------------------------------------------


TORSO_WEB = Evidence(
    doc_id="web:torso", origin="web", source_id="web", item_type="web", title="Torso study", url="https://example.org/torso",
    page_content="A user study of torso-aware sign rendering found that signers preferred a moving torso.",
)  # fmt: skip


STRICT = {"gates": {"relevance_min": 0.6}}  # the lexical gate scores a loosely related intro at exactly 0.5


def torso_script(web_quote: str = "signers preferred a moving torso") -> dict[str, Any]:
    def generate(system: str, user: str) -> dict[str, Any]:
        web = next(i for i in items(user) if i["origin"] == "web")
        return answer(claim(web["id"], web_quote, text="Signers preferred a moving torso"), summary="One web report.")

    return {
        "translate": sub_query("torso-aware sign rendering user study", "torso-aware sign rendering"),
        "route": ROUTE,
        "construct": NO_FILTER | {"web_query": "torso-aware sign rendering user study"},
        "generate": generate,
    }


def test_a_question_the_library_cannot_answer_says_not_in_library_and_keeps_only_web_findings_with_urls(
    smoke_index: Index,
) -> None:
    result = pipeline(smoke_index, torso_script(), web=FakeWeb([TORSO_WEB]), settings=settings(**STRICT)).ask(TORSO_Q)
    md = result.markdown
    assert "## Not in library" in md and "- Not in library: torso-aware sign rendering user study" in md
    assert "## Web findings (web, not in library)" in md and "https://example.org/torso" in md
    assert "## Claims from the library" not in md
    claims = result.state["final"]["citations"].claims
    assert claims and all(c.origin == "web" and all(x.url for x in c.cited) for c in claims)  # S7c
    entry = result.state["subquery_results"][0]
    assert (entry["library_found"], entry["web_kept"]) == (False, 1)
    assert entry["uncovered_entities"] == [
        "torso-aware sign rendering"
    ]  # the coverage rule would add the web even if the router did not


def test_with_no_web_and_no_library_evidence_the_answer_is_empty_but_honest(smoke_index: Index) -> None:
    script = torso_script() | {"generate": answer(summary="", missing=["the study"])}
    no_web = settings(**STRICT, retrieval={"stores": ["vectorstore"]})
    result = pipeline(smoke_index, script, settings=no_web).ask(TORSO_Q)
    assert (
        "(no answer)" in result.markdown
        and "- Not in library: torso-aware" in result.markdown
        and "- the study" in result.markdown
    )
    assert logged(result.state, "subquery")[0]["errors"] == ["web search: not configured"]


def test_a_web_outage_is_logged_and_the_loop_still_finishes(smoke_index: Index) -> None:
    script = torso_script() | {"generate": answer(summary="", missing=["the study"])}
    result = pipeline(
        smoke_index, script, web=FakeWeb(error=ProviderError("exa down")), settings=settings(**STRICT)
    ).ask(TORSO_Q)
    assert "Not in library" in result.markdown
    assert logged(result.state, "subquery")[0]["errors"] == ["web search: exa down"]


def test_a_requirement_without_a_threshold_gets_no_verdict(smoke_index: Index) -> None:
    """S7d. The model tries a pass verdict for REQ-1, which the profile does not know, and for D9, which is report-only."""
    question = "Which thresholds could REQ-1 use, and what does D9 say about frame rate?"

    def generate(system: str, user: str) -> dict[str, Any]:
        table = next(i for i in items(user) if i["label"] == "Table 1")
        return answer(
            claim(table["id"], "| AlphaSigns | 80 | 11 | 30 |", text="AlphaSigns frame rate is 30", value="30", unit="fps", cells=["30"], verdict={"req_id": "REQ-1", "result": "pass"}),
            claim(table["id"], "| AlphaSigns | 80 | 11 | 30 |", text="AlphaSigns signers 11", value="11", unit="signers", cells=["11"], verdict={"req_id": "D9", "result": "fail"}),
        )  # fmt: skip

    script = dataset_script(generate) | {"translate": sub_query("AlphaSigns frame rate signers", "AlphaSigns")}
    result = pipeline(smoke_index, script).ask(question)
    md = result.markdown
    assert "- REQ-1: no threshold in requirements.yaml" in md and "- D9: no threshold in requirements.yaml" in md
    assert (
        "Verdict: REQ-1: no threshold in requirements.yaml" in md
        and "Verdict: D9: no threshold in requirements.yaml" in md
    )
    results = [c.verdict.result for c in result.state["final"]["citations"].claims if c.verdict]  # type: ignore[union-attr]
    assert "pass" not in results and "fail" not in results


def test_a_stated_threshold_is_quoted_in_the_requirements_block(smoke_index: Index) -> None:
    question = "Does AlphaSigns frame rate meet D1?"

    def generate(system: str, user: str) -> dict[str, Any]:
        table = next(i for i in items(user) if i["label"] == "Table 1")
        return answer(
            claim(
                table["id"],
                "| AlphaSigns | 80 | 11 | 30 |",
                text="AlphaSigns frame rate 30",
                value="30",
                unit="fps",
                cells=["30"],
                verdict={"req_id": "D1", "result": "pass"},
            )
        )

    result = pipeline(
        smoke_index, dataset_script(generate) | {"translate": sub_query("AlphaSigns frame rate", "AlphaSigns")}
    ).ask(question)
    assert "- D1: threshold P95 wrist position error" in result.markdown and "Verdict: D1: pass" in result.markdown


# ---- the self-reflection loop ------------------------------------------------------------------------------------


def test_a_claim_with_a_made_up_quote_is_regenerated_with_the_failures_as_feedback(smoke_index: Index) -> None:
    good = dataset_script()["generate"]
    calls: list[str] = []

    def generate(system: str, user: str) -> dict[str, Any]:
        calls.append(user)
        if len(calls) == 1:
            first = items(user)[0]["id"]
            return answer(
                claim(
                    first,
                    "AlphaSigns has 900 hours of video",
                    text="AlphaSigns has 900 hours",
                    value="900",
                    unit="hours",
                )
            )
        return good(system, user)  # type: ignore[no-any-return]

    result = pipeline(smoke_index, dataset_script(generate)).ask(DATASET_Q)
    assert result.state["generation_retries"] == 1 and len(calls) == 2
    assert (
        "Your previous answer failed these checks" in calls[1]
        and "the quote is not in the item text word for word" in calls[1]
    )
    assert "Your previous answer failed" not in calls[0]
    assert "Removed claims" not in result.markdown and "**80 hours**" in result.markdown
    assert "\n## Answer\n\nAlphaSigns has 80 hours.\n" in result.markdown and "withheld" not in result.markdown
    assert [e["failed"] for e in logged(result.state, "grounding")] == [[0], []]


def test_claims_that_still_fail_after_the_allowed_retries_are_removed_and_listed(smoke_index: Index) -> None:
    llm_calls: list[str] = []

    def always_wrong(system: str, user: str) -> dict[str, Any]:
        llm_calls.append(user)
        return answer(claim(items(user)[0]["id"], "a sentence that is nowhere", text="invented fact"), summary="x")

    no_web = settings(retrieval={"stores": ["vectorstore"]})
    result = pipeline(smoke_index, dataset_script(always_wrong), settings=no_web).ask(DATASET_Q)
    assert len(llm_calls) == 3 and result.state["generation_retries"] == 2  # max_generation_retries = 2
    assert (
        "## Removed claims (failed the checks)" in result.markdown
        and "- invented fact — claim 1: E1: the quote is not in the item text" in result.markdown
    )
    assert result.state["final"]["citations"].claims == []  # nothing unchecked reaches the answer
    assert (
        '(summary withheld: 1 claim failed its checks and was removed; see "Removed claims" below)' in result.markdown
    )
    assert "\n## Answer\n\nx\n" not in result.markdown  # the model's summary ("x") is not shown
    saved = json.loads(result.json_path.read_text())["answer"]
    assert (saved["summary"], saved["withheld_summary"]) == ("", "x")  # the record keeps what the model wrote


def test_the_loop_does_not_retry_when_retries_are_switched_off(smoke_index: Index) -> None:
    calls: list[str] = []

    def wrong(system: str, user: str) -> dict[str, Any]:
        calls.append(user)
        return answer(claim(items(user)[0]["id"], "nowhere", text="invented"))

    cfg = settings(loop={"max_generation_retries": 0}, retrieval={"stores": ["vectorstore"]})
    result = pipeline(smoke_index, dataset_script(wrong), settings=cfg).ask(DATASET_Q)
    assert len(calls) == 1 and result.state["generation_retries"] == 0 and "Removed claims" in result.markdown


def test_one_removed_claim_withholds_the_summary_but_the_good_claim_stays(smoke_index: Index) -> None:
    """The summary was written before the claims were checked, so any removal withholds it (docs/decisions.md)."""

    def one_good_one_bad(system: str, user: str) -> dict[str, Any]:
        table = next(i for i in items(user) if i["label"] == "Table 1")
        good = claim(
            table["id"], "| AlphaSigns | 80 | 11 | 30 |", text="AlphaSigns has 80 hours of video", value="80",
            unit="hours", cells=["80"],
        )  # fmt: skip
        bad = claim(table["id"], "AlphaSigns won the best dataset award", text="AlphaSigns won an award")
        return answer(good, bad, summary="AlphaSigns has 80 hours and won an award.")

    cfg = settings(loop={"max_generation_retries": 0})
    result = pipeline(smoke_index, dataset_script(one_good_one_bad), settings=cfg).ask(DATASET_Q)
    md = result.markdown
    assert '(summary withheld: 1 claim failed its checks and was removed; see "Removed claims" below)' in md
    assert (
        "won an award" not in md.split("## Claims from the library")[0]
    )  # nothing before the claims repeats the summary
    assert "1. AlphaSigns has 80 hours of video — **80 hours**" in md  # the checked claim is still reported
    assert "- AlphaSigns won an award — claim 2:" in md


def test_a_claim_that_the_gate_scores_below_grounded_min_is_removed_and_the_summary_withheld(
    smoke_index: Index,
) -> None:
    """The case of the live runs: the quote exists, but the groundedness gate says P(yes) < grounded_min."""

    class Unconvinced(LexicalGate):
        def grounded(self, claims: Any) -> GateScores:
            return GateScores([0.10] * len(claims))

    cfg = settings(loop={"max_generation_retries": 0}, gates={"grounded_min": 0.5})
    result = pipeline(smoke_index, dataset_script(), settings=cfg, gate=Unconvinced()).ask(DATASET_Q)
    assert result.state["final"]["citations"].claims == []
    assert "the quotes do not support the claim (gate P(yes) = 0.10)" in result.markdown
    assert "(summary withheld: 1 claim failed its checks and was removed" in result.markdown
    assert "AlphaSigns has 80 hours." not in result.markdown.split("## Removed claims")[0]


class AnswersGate(LexicalGate):
    """Lexical gates, except that the completeness gate follows a script (default: fail, then pass)."""

    def __init__(self, scores: list[float]) -> None:
        self.scores, self.calls = scores, 0

    def answers(self, question: str, answer: str) -> GateScores:
        score = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1
        return GateScores([score])


def test_an_incomplete_answer_triggers_one_web_round_and_keeps_the_library_evidence(smoke_index: Index) -> None:
    """S7f."""
    script = dataset_script() | {"web_queries": {"queries": ["torso-aware sign rendering user study"]}}
    gate = AnswersGate([0.0, 1.0])
    result = pipeline(smoke_index, script, web=FakeWeb([TORSO_WEB]), gate=gate).ask(DATASET_Q)
    state = result.state
    assert state["web_rounds"] == 1 and gate.calls == 2
    origins = {e.origin for e in state["evidence"]}
    assert origins == {"library", "web"}  # the web items were added, the library items stayed
    assert [e["queries"] for e in logged(state, "web_fill")] == [["torso-aware sign rendering user study"]]
    assert [e["node"] for e in state["log"]].count("generate") == 2


def test_the_web_gets_only_max_web_rounds_even_if_the_answer_never_completes(smoke_index: Index) -> None:
    gate = AnswersGate([0.0])
    script = dataset_script() | {
        "web_queries": ProviderError("limit")
    }  # the gap-query call fails: the unresolved parts are used
    result = pipeline(smoke_index, script, web=FakeWeb([TORSO_WEB]), gate=gate).ask(DATASET_Q)
    assert result.state["web_rounds"] == 1 and gate.calls == 2
    assert logged(result.state, "web_fill")[0]["queries"] == [DATASET_Q]  # the unresolved part, here the whole question


def test_without_a_web_search_an_incomplete_answer_just_finishes(smoke_index: Index) -> None:
    no_web = settings(retrieval={"stores": ["vectorstore"]})
    result = pipeline(smoke_index, dataset_script(), settings=no_web, gate=AnswersGate([0.0])).ask(DATASET_Q)
    assert result.state["web_rounds"] == 0 and logged(result.state, "web_fill") == []


def test_an_unbacked_summary_without_claims_is_retried_then_withheld(smoke_index: Index) -> None:
    calls: list[str] = []

    def invented_summary(system: str, user: str) -> dict[str, Any]:
        calls.append(user)
        return answer(summary="AlphaSigns has 900 hours and won an award.")

    no_web = settings(retrieval={"stores": ["vectorstore"]})
    result = pipeline(smoke_index, dataset_script(invented_summary), settings=no_web).ask(DATASET_Q)
    assert len(calls) == 3 and result.state["generation_retries"] == 2
    assert "Your previous answer failed these checks" in calls[1]
    assert "summary: makes statements without any cited claim" in calls[1]
    assert "900 hours" not in result.markdown
    assert "(summary withheld: no cited claims supported the summary)" in result.markdown
    saved = json.loads(result.json_path.read_text())["answer"]
    assert (saved["summary"], saved["withheld_summary"]) == ("", "AlphaSigns has 900 hours and won an award.")


def test_a_unitless_claim_does_not_trigger_web_search_when_the_answer_is_complete(smoke_index: Index) -> None:
    def no_unit(system: str, user: str) -> dict[str, Any]:
        table = next(i for i in items(user) if i["label"] == "Table 1")
        return answer(claim(table["id"], "| AlphaSigns | 80 | 11 | 30 |", text="AlphaSigns 80", value="80", unit=""))

    web = FakeWeb([TORSO_WEB])
    result = pipeline(smoke_index, dataset_script(no_unit), web=web, gate=AnswersGate([1.0])).ask(DATASET_Q)
    assert result.state["web_rounds"] == 0 and web.queries == []
    assert result.state["checks"]["answers"]["passed"] is False
    assert "## Still missing" in result.markdown and "claim 1 has a value but no unit" in result.markdown


def test_web_fill_excludes_unit_formatting_errors_from_search_queries(smoke_index: Index) -> None:
    def no_unit(system: str, user: str) -> dict[str, Any]:
        table = next(i for i in items(user) if i["label"] == "Table 1")
        return answer(claim(table["id"], "| AlphaSigns | 80 | 11 | 30 |", text="AlphaSigns 80", value="80", unit=""))

    web = FakeWeb([TORSO_WEB])
    script = dataset_script(no_unit) | {"web_queries": ProviderError("limit")}
    result = pipeline(smoke_index, script, web=web, gate=AnswersGate([0.0, 1.0])).ask(DATASET_Q)
    assert result.state["web_rounds"] == 1
    assert web.queries == [DATASET_Q]
    assert not any("no unit" in q for q in web.queries)


def test_cross_document_fans_out_per_source_and_reports_partial_coverage(smoke_index: Index) -> None:
    seen_search_calls: list[tuple[int, Any]] = []

    def construct(system: str, user: str) -> dict[str, Any]:
        if "AlphaSigns" in user:
            return NO_FILTER | {"source_ids": [ALPHA], "keywords": "signers", "web_query": "AlphaSigns"}
        return NO_FILTER | {"web_query": "torso-aware sign rendering user study"}

    def generate(system: str, user: str) -> dict[str, Any]:
        listed = items(user)
        table = next(i for i in listed if i["label"] == "Table 1")
        web_item = next(i for i in listed if i["origin"] == "web")
        return answer(
            claim(table["id"], "| AlphaSigns | 80 | 11 | 30 |", text="AlphaSigns has 80 hours", value="80", unit="hours", cells=["80"]),
            claim(web_item["id"], "signers preferred a moving torso", text="Signers preferred a moving torso"),
            summary="AlphaSigns has 80 hours; one web study found signers preferred a moving torso.",
        )  # fmt: skip

    script = {
        "translate": {
            "scope": "cross_document",
            "rationale": "",
            "sub_queries": [
                {"text": "AlphaSigns hours signers", "entities": ["AlphaSigns"], "evidence_type": "table"},
                {"text": "torso-aware sign rendering user study", "entities": ["torso-aware sign rendering"], "evidence_type": "any"},
            ],
        },
        "route": ROUTE,
        "construct": construct,
        "generate": generate,
    }  # fmt: skip
    pipe = pipeline(smoke_index, script, web=FakeWeb([TORSO_WEB]), settings=settings(**STRICT))
    real_search = pipe.d.searcher.search

    def spy_search(*args: Any, **kwargs: Any) -> Any:
        seen_search_calls.append((args[3], args[5] if len(args) > 5 else kwargs.get("source_ids")))
        return real_search(*args, **kwargs)

    pipe.d.searcher.search = spy_search  # type: ignore[method-assign]
    result = pipe.ask("Compare AlphaSigns and torso-aware sign rendering.")
    assert len(result.state["subquery_results"]) == 2
    by_sq = {r["sub_query"]: r for r in result.state["subquery_results"]}
    assert by_sq["AlphaSigns hours signers"]["library_found"] is True
    assert by_sq["torso-aware sign rendering user study"]["library_found"] is False
    assert by_sq["torso-aware sign rendering user study"]["web_kept"] == 1
    assert all(k == pipe.d.settings.retrieval.k_per_source for k, _ in seen_search_calls)
    assert seen_search_calls[0][1] == [ALPHA]
    assert "## Claims from the library" in result.markdown
    assert "## Web findings (web, not in library)" in result.markdown
    assert "## Not in library" in result.markdown


def test_open_ended_uses_k_open(smoke_index: Index) -> None:
    seen_k: list[int] = []
    script = dataset_script() | {
        "translate": {
            "scope": "open_ended",
            "rationale": "",
            "sub_queries": [{"text": "AlphaSigns hours signers", "entities": ["AlphaSigns"], "evidence_type": "any"}],
        }
    }
    pipe = pipeline(smoke_index, script)
    real_search = pipe.d.searcher.search

    def spy_search(*args: Any, **kwargs: Any) -> Any:
        seen_k.append(args[3])
        return real_search(*args, **kwargs)

    pipe.d.searcher.search = spy_search  # type: ignore[method-assign]
    pipe.ask("Tell me about AlphaSigns.")
    assert seen_k == [pipe.d.settings.retrieval.k_open]


def test_a_generation_error_skips_the_completeness_gate_and_finishes(smoke_index: Index) -> None:
    no_web = settings(retrieval={"stores": ["vectorstore"]})
    result = pipeline(smoke_index, dataset_script(ProviderError("model down")), settings=no_web).ask(DATASET_Q)
    assert result.state["checks"]["answers"] is None
    assert logged(result.state, "answers")[0]["skipped"] == "model down"
    assert result.state["generation_retries"] == 0
    assert "(no answer)" in result.markdown


def test_web_fill_handles_search_outage_and_empty_queries(smoke_index: Index) -> None:
    script = dataset_script() | {"web_queries": {"queries": []}}
    web = FakeWeb(error=ProviderError("exa timeout"))
    result = pipeline(smoke_index, script, web=web, gate=AnswersGate([0.0])).ask(DATASET_Q)
    fill = logged(result.state, "web_fill")[0]
    assert result.state["web_rounds"] == 1
    assert fill["queries"] == [DATASET_Q]
    assert fill["kept"] == 0
    assert fill["errors"] == [f"{DATASET_Q}: exa timeout"]


def test_generation_retries_reset_after_web_fill(smoke_index: Index) -> None:
    good = dataset_script()["generate"]
    calls: list[str] = []

    def flaky(system: str, user: str) -> dict[str, Any]:
        calls.append(user)
        if len(calls) < 5:
            return answer(claim(items(user)[0]["id"], "nowhere", text="bad"), summary="bad summary")
        return good(system, user)  # type: ignore[no-any-return]

    result = pipeline(smoke_index, dataset_script(flaky), web=FakeWeb([TORSO_WEB]), gate=AnswersGate([0.0, 1.0])).ask(
        DATASET_Q
    )
    assert len(calls) == 5
    assert result.state["web_rounds"] == 1
    assert result.state["generation_retries"] == 3
    assert result.state["round_retries"] == 1
    assert "Removed claims" not in result.markdown and "**80 hours**" in result.markdown


# ---- token budget: S7g ---------------------------------------------------------------------------------------------


class FakeClaude:
    """A ``claude -p`` that answers by the system prompt, with a fixed token count per call."""

    def __init__(self, tokens: int = 60) -> None:
        self.tokens, self.steps = tokens, []  # type: ignore[var-annotated]

    def __call__(
        self, command: list[str], stdin: str, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        system = command[command.index("--system-prompt") + 1]
        script = dataset_script()
        if "prepare questions" in system:
            step, payload = "translate", script["translate"]
        elif "route one sub-query" in system:
            step, payload = "route", script["route"]
        elif "search parameters" in system:
            step, payload = "construct", script["construct"]
        else:
            step, payload = "generate", script["generate"](system, stdin)
        self.steps.append(step)
        usage = {
            "input_tokens": self.tokens // 3,
            "output_tokens": self.tokens // 6,
            "cache_creation_input_tokens": self.tokens // 6,
            "cache_read_input_tokens": self.tokens // 3,
        }
        body = {
            "is_error": False,
            "result": "",
            "structured_output": payload,
            "usage": usage,
            "modelUsage": {"fake-model": {}},
            "duration_ms": 5,
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(body), "")


def with_claude(index: Index, runner: FakeClaude, **settings_kw: Any) -> RagPipeline:
    """The real ClaudeCodeChatModel and BudgetTracker, with a fake subprocess."""
    cfg = settings(**settings_kw)
    pipe = build_pipeline(
        cfg,
        store=index.store,
        embedder=index.embedder,
        profile=index.profile,
        gate=LexicalGate(),
        web=None,
        now=lambda: NOW,
    )
    llm = ClaudeCodeChatModel(llm=cfg.llm, tracker=pipe.d.tracker, runner=runner, environ={})
    for stage in (pipe.d.translator, pipe.d.router, pipe.d.constructor, pipe.d.generator):
        stage.llm = llm  # type: ignore[union-attr]
    pipe.d.llm = llm
    return pipe


def test_every_claude_call_is_recorded_per_step_and_the_total_stays_within_the_budget(smoke_index: Index) -> None:
    runner = FakeClaude()
    result = with_claude(smoke_index, runner).ask(DATASET_Q)
    assert runner.steps == ["translate", "route", "construct", "generate"]
    final = result.state["final"]
    assert final["tokens_used"] == 240 <= 200_000
    record = json.loads(result.json_path.read_text())
    assert {u["step"] for u in record["usage"]} == {"translate", "route", "construct", "generate"}
    assert "Claude tokens: 240 of 200000 (translate 60, route 60, construct 60, generate 60)" in result.markdown


def test_the_token_budget_stops_the_loop_before_the_answer_call(smoke_index: Index) -> None:
    runner = FakeClaude(tokens=60)
    result = with_claude(smoke_index, runner, token_budget=150, loop={"budget_reserve": 0}).ask(DATASET_Q)
    assert runner.steps == ["translate", "route", "construct"]  # 180 tokens used; generate would exceed 150
    assert result.state["stopped"] == "token budget" and "stopped: token budget" in result.markdown
    assert "(no answer)" in result.markdown


def test_budget_reserve_stops_before_spending_the_whole_budget(smoke_index: Index) -> None:
    runner = FakeClaude(tokens=60)
    result = with_claude(smoke_index, runner, token_budget=250, loop={"budget_reserve": 100}).ask(DATASET_Q)
    assert runner.steps == ["translate", "route", "construct"]  # 180 + 100 reserve >= 250
    assert result.state["final"]["tokens_used"] == 180
    assert result.state["stopped"] == "token budget"


def test_subquery_is_skipped_when_budget_is_already_exhausted(smoke_index: Index) -> None:
    runner = FakeClaude(tokens=60)
    result = with_claude(smoke_index, runner, token_budget=100, loop={"budget_reserve": 50}).ask(DATASET_Q)
    assert runner.steps == ["translate"]  # 60 + 50 reserve >= 100 before subquery starts
    assert result.state["subquery_results"][0]["skipped"] == "token budget"
    assert "Skipped: token budget." in result.markdown
    assert result.state["stopped"] == "token budget"


def test_a_new_question_starts_with_a_fresh_budget(smoke_index: Index) -> None:
    pipe = with_claude(smoke_index, FakeClaude())
    pipe.ask(DATASET_Q)
    second = pipe.ask(DATASET_Q)
    assert second.state["final"]["tokens_used"] == 240


# ---- offline mode and startup guards ----------------------------------------------------------------------------


def test_the_offline_pipeline_answers_from_the_library_with_no_model_calls(smoke_index: Index) -> None:
    pipe = build_pipeline(
        settings(),
        offline=True,
        store=smoke_index.store,
        embedder=smoke_index.embedder,
        profile=smoke_index.profile,
        now=lambda: NOW,
    )
    result = pipe.ask("What kappa did the annotators reach?")
    assert "kappa of 0.91" in result.markdown and "## Claims from the library" in result.markdown
    assert all(c.passed for c in result.state["final"]["citations"].claims)
    assert logged(result.state, "translate")[0]["error"].startswith(
        "no LLM configured"
    )  # degraded loudly, not silently
    assert "Claude tokens: 0 of 200000" in result.markdown


def test_startup_fails_closed_when_the_index_was_built_with_another_embedder(smoke_index: Index) -> None:
    with pytest.raises(IndexMismatchError):
        build_pipeline(
            settings(),
            store=smoke_index.store,
            embedder=HashingEmbeddings(revision="2"),
            profile=smoke_index.profile,
            llm=ScriptedLLM(),
            gate=LexicalGate(),
        )


def test_startup_refuses_an_empty_library(smoke_index: Index) -> None:
    with pytest.raises(ConfigError, match="empty"):
        build_pipeline(
            settings(),
            store=FakeStore(),
            embedder=smoke_index.embedder,
            profile=smoke_index.profile,
            llm=ScriptedLLM(),
            gate=LexicalGate(),
        )


def test_answers_go_where_the_settings_say(smoke_index: Index, tmp_path: Path) -> None:
    result = pipeline(smoke_index, dataset_script(), settings=settings(data_dir=str(tmp_path / "out"))).ask(DATASET_Q)
    assert result.md_path.parent == tmp_path / "out" / "answers"
