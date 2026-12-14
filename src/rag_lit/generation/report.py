"""The final report: Markdown for the reader and JSON for the record, written to ``data/answers/``.

The "Not in library" lines come from the search record (``subquery_results``), not from the model, so a sub-query for which
the library search kept no item is always reported as not in the library. Web claims are listed apart and labelled
"web, not in library".
"""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from rag_lit.domain.models import Evidence
from rag_lit.generation.guardrails import CitationReport
from rag_lit.generation.prompts import PROMPT_VERSION
from rag_lit.generation.requirements import requirement_lines, setup_line
from rag_lit.generation.schemas import DraftAnswer
from rag_lit.profile import Requirements
from rag_lit.providers.claude_code import BudgetTracker


def _where(c: Any) -> str:
    if c.origin == "web":
        return str(c.url)
    pages = f"p. {c.page}" if c.page else f"pp. {c.page_range[0]}–{c.page_range[1]}"
    return f"{c.label or c.heading_path}, {pages}"


def summary_text(answer: DraftAnswer) -> str:
    """The summary, unless a claim was removed or no cited claim supports it: the model wrote the summary before the
    claims were checked, so it is withheld and the reason is stated."""
    if answer.removed_claims:
        n = len(answer.removed_claims)
        failed = "1 claim failed its checks and was" if n == 1 else f"{n} claims failed their checks and were"
        return f'(summary withheld: {failed} removed; see "Removed claims" below)'
    if answer.withheld_summary:
        return "(summary withheld: no cited claims supported the summary)"
    return answer.summary or "(no answer)"


def render_markdown(
    *,
    question: str,
    scope: str,
    answer: DraftAnswer,
    citations: CitationReport,
    subquery_results: list[dict[str, Any]],
    requirements: Requirements,
    missing: list[str],
    generation_retries: int,
    web_rounds: int,
    stopped: str,
    tracker: BudgetTracker,
    token_budget: int,
    now: datetime,
) -> str:
    lines = [
        f"# {question}", "", f"Scope: {scope}. Written {now:%Y-%m-%d %H:%M}.", "",
        "## Answer", "", summary_text(answer), "",
    ]  # fmt: skip
    for origin, heading in (
        ("library", "## Claims from the library"),
        ("web", "## Web findings (web, not in library)"),
    ):
        rows = [r for r in citations.claims if r.origin == origin]
        if not rows:
            continue
        lines += [heading, ""]
        for k, result in enumerate(rows, start=1):
            claim = answer.claims[result.claim]
            value = f" — **{claim.value} {claim.unit}**".rstrip() if claim.value else ""
            lines.append(f"{k}. {claim.text}{value}")
            for c in result.cited:
                cells = f" Cells: {', '.join(c.cells)}." if c.cells else ""
                image = " (value read from the figure image)" if c.read_from_image else ""
                lines.append(f'   - [{c.id}] {c.title} ({c.source_id}), {_where(c)}: "{c.quote}"{cells}{image}')
            setup = setup_line(claim.setup_match, requirements.setup)
            if setup:
                lines.append(f"   - {setup}")
            if result.verdict:
                lines.append(f"   - Verdict: {result.verdict.req_id}: {result.verdict.result}")
        lines.append("")
    no_library = [r for r in subquery_results if not r.get("library_found")]
    if no_library:
        lines += ["## Not in library", ""]
        for r in no_library:
            searched = ", ".join(r.get("stores", [])) or "none"
            best = "; ".join(f"{label} (P = {score})" for score, label in r.get("best_library_scores", [])) or "none"
            lines.append(
                f"- Not in library: {r['sub_query']} — searched: {searched}; library candidates: "
                f"{r.get('library_candidates', 0)}, none passed the relevance gate; closest: {best}."
                + (f" Skipped: {r['skipped']}." if r.get("skipped") else "")
            )
        lines.append("")
    req_lines = requirement_lines(question, {r.verdict.req_id for r in citations.claims if r.verdict}, requirements)
    if req_lines:
        lines += ["## Requirements", "", *req_lines, ""]
    still_missing = list(dict.fromkeys([*answer.missing, *missing]))
    if still_missing:
        lines += ["## Still missing", "", *[f"- {m}" for m in still_missing], ""]
    if answer.removed_claims:
        lines += ["## Removed claims (failed the checks)", ""]
        lines += [f"- {c['text']} — {'; '.join(c['problems'])}" for c in answer.removed_claims] + [""]
    steps = ", ".join(f"{step} {total}" for step, total in tracker.by_step().items())
    lines += [
        "## Run record", "",
        f"- Generation retries: {generation_retries}; web rounds: {web_rounds}" + (f"; stopped: {stopped}" if stopped else ""),
        f"- Claude tokens: {tracker.used} of {token_budget} ({steps})",
        f"- Prompt version: {PROMPT_VERSION}",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def _default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return str(value)


def build_record(
    *,
    question: str,
    scope: str,
    sub_queries: list[Any],
    subquery_results: list[dict[str, Any]],
    answer: DraftAnswer,
    citations: CitationReport,
    checks: dict[str, Any],
    evidence: dict[str, Evidence],
    evidence_total: int,
    requirements: Requirements,
    tracker: BudgetTracker,
    token_budget: int,
    generation_retries: int,
    web_rounds: int,
    stopped: str,
    log: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "question": question, "scope": scope, "sub_queries": sub_queries, "subquery_results": subquery_results,
        "answer": answer, "citations": citations, "checks": checks,
        "evidence": [
            {"id": eid, "doc_id": e.doc_id, "origin": e.origin, "source_id": e.source_id, "label": e.label,
             "heading_path": e.heading_path, "pages": [e.page_start, e.page_end], "url": e.url, "relevance": e.relevance,
             "sub_query": e.sub_query}
            for eid, e in evidence.items()
        ],
        "evidence_total": evidence_total,
        "requirements": requirements.thresholds, "setup": requirements.setup,
        "usage": tracker.as_dicts(), "tokens_used": tracker.used, "token_budget": token_budget,
        "generation_retries": generation_retries, "web_rounds": web_rounds, "stopped": stopped,
        "prompt_version": PROMPT_VERSION, "log": log,
    }  # fmt: skip


def write_answer(
    directory: Path, question: str, markdown: str, record: dict[str, Any], now: datetime
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{now:%Y%m%d-%H%M%S}-" + re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:50]
    md_path, json_path = directory / f"{stem}.md", directory / f"{stem}.json"
    md_path.write_text(markdown)
    json_path.write_text(json.dumps(record, indent=2, default=_default))
    return md_path, json_path
