"""The checks that every claim must pass before it reaches the final answer.

Mechanical (``check_citations``, no model involved):

- a claim cites at least one evidence item, and every cited id exists;
- each quote is in the cited item's text, compared as lowercase letters and digits (so whitespace, punctuation,
  hyphenation and markdown do not matter);
- each cited table cell is a cell of that table;
- a numeric value is in its quote or cells (unless it was read from a figure image);
- a web item has a URL;
- the page of a library quote is found in the paper's page texts, so the answer can say "p. 7", not just "pp. 6–8".

Model-based (``check_grounded``, ``check_answers``): the gate judges whether the quotes support the claim, and whether the
answer resolves the question. A claim that fails is retried, then removed and listed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_lit.domain.models import Citation, Evidence
from rag_lit.generation.requirements import resolve_verdict
from rag_lit.generation.schemas import DraftAnswer, Verdict
from rag_lit.providers.gates import ClaimCheck, Gate
from rag_lit.text import alnum

PageLookup = Callable[[str], list[str]]  # source_id -> page texts as lowercase letters and digits


@dataclass
class ClaimResult:
    claim: int
    passed: bool
    problems: list[str]
    cited: list[Citation]
    verdict: Verdict | None
    origin: str  # "library" if any cited item is a library item, else "web"


@dataclass
class CitationReport:
    claims: list[ClaimResult] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def check_citations(
    answer: DraftAnswer,
    evidence: Mapping[str, Evidence],
    thresholds: Mapping[str, str],
    pages: PageLookup,
) -> CitationReport:
    report = CitationReport()
    for n, claim in enumerate(answer.claims):
        problems: list[str] = []
        cited: list[Citation] = []
        if not claim.evidence:
            problems.append("cites no evidence")
        for ref in claim.evidence:
            item = evidence.get(ref.id)
            if item is None:
                problems.append(f"{ref.id} is not an evidence id")
                continue
            quote = alnum(ref.quote)
            quote_ok = bool(quote) and quote in alnum(item.page_content)
            table_cells = {alnum(cell) for row in item.rows for cell in row}
            cells_ok = all(alnum(c) in table_cells for c in ref.cells)
            if not quote_ok:
                problems.append(f"{ref.id}: the quote is not in the item text word for word")
            if ref.cells and not cells_ok:
                problems.append(f"{ref.id}: a cited cell is not in the table")
            page: int | None = None
            if item.origin == "library":
                if item.item_type in ("table", "figure"):
                    page = item.page_start
                elif quote_ok and item.page_start is not None:
                    texts = pages(item.source_id)
                    last = item.page_end if item.page_end is not None else item.page_start
                    page = next(
                        (
                            p + 1
                            for p in range(max(0, item.page_start - 1), min(len(texts), last))
                            if quote[:200] in texts[p]
                        ),
                        None,
                    )
            elif not item.url:
                problems.append(f"{ref.id}: the web item has no URL")
            cited.append(
                Citation(
                    id=ref.id, doc_id=item.doc_id, origin=item.origin, source_id=item.source_id, title=item.title,
                    label=item.label, heading_path=item.heading_path, page=page,
                    page_range=(item.page_start, item.page_end), url=item.url, quote=ref.quote, cells=ref.cells,
                    read_from_image=ref.read_from_image, quote_ok=quote_ok, cells_ok=cells_ok,
                )
            )  # fmt: skip
        value = alnum(claim.value)
        held = "".join(alnum(c.quote + " ".join(c.cells)) for c in cited)
        if value and not any(c.read_from_image for c in cited) and value not in held:
            problems.append(f"the value '{claim.value}' is not in the cited quotes or cells")
        report.claims.append(
            ClaimResult(
                claim=n,
                passed=not problems,
                problems=problems,
                cited=cited,
                verdict=resolve_verdict(claim.verdict, thresholds),
                origin="library" if any(c.origin == "library" for c in cited) else "web",
            )
        )
    report.failed = [r.claim for r in report.claims if not r.passed]
    report.problems = [f"claim {r.claim + 1}: {p}" for r in report.claims for p in r.problems]
    return report


def check_grounded(
    gate: Gate, answer: DraftAnswer, evidence: Mapping[str, Evidence]
) -> tuple[list[float], dict[str, Any] | None]:
    """One P(yes) per claim: is every fact of the claim stated in its own quotes?"""
    if not answer.claims:
        return [], None
    checks: list[ClaimCheck] = []
    for claim in answer.claims:
        lines: list[str] = []
        for ref in claim.evidence:
            item = evidence.get(ref.id)
            if item is None:
                continue
            where = item.label or item.heading_path
            line = f'[{ref.id}] {item.title} {where}: "{ref.quote}"'
            if ref.cells:
                line += f" Cells: {ref.cells}"
            if ref.read_from_image:
                line += f" [Generated description of the figure] {item.description}"
            lines.append(line)
        text = claim.text + (f" (value: {claim.value} {claim.unit})" if claim.value else "")
        checks.append(ClaimCheck(text, "\n".join(lines)))
    result = gate.grounded(checks)
    return result.scores, result.usage


def check_answers(
    gate: Gate, question: str, answer: DraftAnswer, answers_min: float
) -> tuple[float, bool, list[str], dict[str, Any] | None]:
    """Does the answer resolve every part of the question? Returns (score, passed, missing parts, gate usage)."""
    rule_missing = [
        f"claim {n + 1} has a value but no unit"
        for n, c in enumerate(answer.claims)
        if c.value.strip() and not c.unit.strip()
    ]
    rendered = "\n".join(
        [answer.summary]
        + [f"- {c.text}" for c in answer.claims]
        + [f"Not in library: {s}" for s in answer.not_in_library]
        + [f"Not found: {s}" for s in answer.missing]
    )
    result = gate.answers(question, rendered)
    score = result.scores[0]
    passed = score >= answers_min and not rule_missing
    missing = [*answer.missing, *rule_missing]
    return score, passed, missing or ([] if passed else [question]), result.usage


def evidence_by_id(answer: DraftAnswer, pool: Sequence[Evidence]) -> dict[str, Evidence]:
    """Map the "E1" ids of an answer back to the evidence items of the run."""
    by_doc = {item.doc_id: item for item in pool}
    return {eid: by_doc[doc_id] for eid, doc_id in answer.evidence_ids.items() if doc_id in by_doc}


class PageIndex:
    """Page texts per paper, read from the store on first use. Callable as a ``PageLookup``."""

    def __init__(self, store: Any, collection: str) -> None:
        self.store, self.collection = store, collection
        self._cache: dict[str, list[str]] = {}

    def __call__(self, source_id: str) -> list[str]:
        if source_id not in self._cache:
            self._cache[source_id] = self.store.page_texts(self.collection, source_id)
        return self._cache[source_id]
