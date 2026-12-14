"""Guardrails, requirement verdicts, prompts, schemas and the report: the parts of S7 that need no model."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from rag_lit.domain.models import Evidence
from rag_lit.errors import ProviderError
from rag_lit.generation.generator import ExtractiveGenerator, GenerationRequest, LLMGenerator
from rag_lit.generation.guardrails import check_answers, check_citations, check_grounded, evidence_by_id
from rag_lit.generation.prompts import answer_system, render_item, render_user_message
from rag_lit.generation.report import build_record, render_markdown, summary_text, write_answer
from rag_lit.generation.requirements import requirement_lines, resolve_verdict, setup_line
from rag_lit.generation.schemas import (
    ANSWER_SCHEMA,
    NO_THRESHOLD,
    Claim,
    DraftAnswer,
    EvidenceRef,
    SetupMatch,
    Verdict,
)  # fmt: skip
from rag_lit.profile import Requirements, load_profile, parse_requirements
from rag_lit.providers.claude_code import BudgetTracker, UsageRecord
from rag_lit.providers.fakes import LexicalGate
from rag_lit.providers.gates import ClaimCheck, GateScores
from rag_lit.settings import REPO_ROOT
from tests.fakes import ScriptedLLM

TABLE = Evidence(
    doc_id="t1", source_id="alpha", item_type="table", title="AlphaSigns", label="Table 1", heading_path="3 Dataset Statistics",
    page_start=2, page_end=2, page_content="Table 1: Comparison.\n\n| Dataset | Hours | Signers |\n| AlphaSigns | 80 | 11 |",
    rows=[["Dataset", "Hours", "Signers"], ["AlphaSigns", "80", "11"]], description="Compares corpora by size.",
)  # fmt: skip
SECTION = Evidence(
    doc_id="s1", source_id="alpha", item_type="section", title="AlphaSigns", heading_path="Alpha > Annotation", page_start=2,
    page_end=3, page_content="Annotators reached a kappa of 0.91 on gloss boundaries. Agreement was measured on 500 sentences.",
)  # fmt: skip
WEB = Evidence(
    doc_id="web:1", origin="web", source_id="web", item_type="web", title="A page", url="https://x.example/p",
    page_content="The frame rate of the dataset is 24 fps.",
)  # fmt: skip
POOL = {"E1": TABLE, "E2": SECTION, "E3": WEB}
PAGES = {"alpha": ["alphasigns80hours", "table1comparison", "annotatorsreachedakappaof091ongloss"]}


def claim(
    text: str = "AlphaSigns has 80 hours", value: str = "80", unit: str = "hours", *refs: EvidenceRef, **kw: Any
) -> Claim:
    refs = refs or (EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", cells=["80", "11"]),)
    return Claim(text=text, value=value, unit=unit, evidence=list(refs), **kw)


def check(*claims: Claim, thresholds: dict[str, str] | None = None):  # type: ignore[no-untyped-def]
    return check_citations(DraftAnswer(claims=list(claims)), POOL, thresholds or {}, lambda s: PAGES.get(s, []))


# ---- citation check ----------------------------------------------------------------------------------------------


def test_a_correct_table_claim_passes_and_cites_the_table_page() -> None:
    report = check(claim())
    (result,) = report.claims
    assert result.passed and report.failed == [] and result.origin == "library"
    (cited,) = result.cited
    assert (cited.label, cited.page, cited.quote_ok, cited.cells_ok) == ("Table 1", 2, True, True)


def test_the_quote_may_differ_in_whitespace_punctuation_and_case() -> None:
    quote = EvidenceRef(id="E1", quote="ALPHASIGNS 80 11", cells=[])
    assert check(claim("x", "80", "hours", quote)).failed == []


@pytest.mark.parametrize(
    "bad, problem",
    [
        (
            claim("x", "80", "hours", EvidenceRef(id="E1", quote="AlphaSigns has 90 hours", cells=[])),
            "quote is not in the item text",
        ),
        (
            claim("x", "80", "hours", EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", cells=["99"])),
            "cited cell is not in the table",
        ),
        (
            claim("x", "81", "hours", EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", cells=["80"])),
            "value '81' is not in the cited quotes",
        ),
        (claim("x", "80", "hours", EvidenceRef(id="E9", quote="q", cells=[])), "E9 is not an evidence id"),
        (Claim(text="x", evidence=[]), "cites no evidence"),
        (
            claim("x", "", "", EvidenceRef(id="E1", quote="", cells=[])),
            "quote is not in the item text",
        ),  # an empty quote proves nothing
        (
            claim("x", "8", "hours", EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", cells=["80"])),
            "value '8' is not in the cited quotes or cells",
        ),  # substring of 80 must not match
        (
            claim(
                "x",
                "24",
                "fps",
                EvidenceRef(id="E1", quote="AlphaSigns", cells=["80"]),
                EvidenceRef(id="E2", quote="kappa"),
            ),
            "value '24' is not in the cited quotes or cells",
        ),
        (
            claim("x", "80", "hours", EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", cells=[""])),
            "cited cell is not in the table",
        ),
        (
            claim("x", "99", "hours", EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", read_from_image=True)),
            "read_from_image is only valid for figure items",
        ),
        (
            claim("x", "0.93", "kappa", EvidenceRef(id="E2", quote="kappa of 0.91", read_from_image=True)),
            "read_from_image is only valid for figure items",
        ),
    ],
)
def test_every_unsupported_claim_is_caught_with_its_reason(bad: Claim, problem: str) -> None:
    report = check(bad)
    assert report.failed == [0] and any(problem in p for p in report.problems)
    assert report.problems[0].startswith("claim 1:")


@pytest.mark.parametrize(
    "value, quote, should_pass",
    [
        ("8", "AlphaSigns has 80 hours", False),
        ("3.4", "mean score was 340 ms", False),
        ("3.4", "mean score was 3.40", False),
        ("3.4", "mean score was 3.4.", True),
        ("-3.4", "mean score was 3.4", False),
        ("3.4", "delta was -3.4", False),
        ("3.4", "delta was \u22123.4", False),
        ("-3.4", "delta was \u22123.4", True),
        ("2000", "2,000 signers recorded", True),
        ("12%", "error fell by 120%", False),
        ("-5%", "change of 5%", False),
        ("1-5", "score 15 points", False),
        ("1-5", "scale 1\u20135", True),
    ],
)
def test_numeric_value_checks_respect_boundaries_signs_and_formatting(
    value: str, quote: str, should_pass: bool
) -> None:
    item = Evidence(doc_id="s-num", source_id="alpha", item_type="section", page_content=quote)
    ans = DraftAnswer(claims=[Claim(text="c", value=value, unit="u", evidence=[EvidenceRef(id="E1", quote=quote)])])
    report = check_citations(ans, {"E1": item}, {}, lambda s: [])
    assert (report.failed == []) is should_pass


def test_value_cannot_be_formed_by_concatenating_quote_and_cell() -> None:
    item = Evidence(
        doc_id="t-cat", source_id="alpha", item_type="table", label="Table 9",
        page_content="Study 2\n| 4 |", rows=[["Id", "Val"], ["2", "4"]],
    )  # fmt: skip
    ans = DraftAnswer(
        claims=[Claim(text="24", value="24", unit="u", evidence=[EvidenceRef(id="E1", quote="Study 2", cells=["4"])])]
    )
    report = check_citations(ans, {"E1": item}, {}, lambda s: [])
    assert report.failed == [0] and "value '24'" in report.problems[0]


@pytest.mark.parametrize(
    "quote, cells, should_pass",
    [
        ("| AlphaSigns | 80 | 11 |", ["80", "11"], True),
        ("| AlphaSigns | 80 | 11 |", ["Hours", "80"], True),
        ("| AlphaSigns | 80 | 11 |", ["984"], False),
        ("| AlphaSigns | 80 | 11 |", ["80", "984"], False),
        ("| AlphaSigns | 80 | 11 |", ["AlphaSigns", "984"], False),
        ("Table 1: Comparison.", ["80", "11"], True),
        ("Table 1: Comparison.", ["80", "984"], False),
        ("| AlphaSigns | 80 | 11 |\n| WebSigns | 984 | 2,000 |", ["80", "984"], True),
    ],
)
def test_table_cells_must_match_a_single_row_or_be_in_the_quote(
    quote: str, cells: list[str], should_pass: bool
) -> None:
    two_row_table = TABLE.model_copy(
        update={
            "page_content": "Table 1: Comparison.\n\n| Dataset | Hours | Signers |\n| AlphaSigns | 80 | 11 |\n| WebSigns | 984 | 2,000 |",
            "rows": [["Dataset", "Hours", "Signers"], ["AlphaSigns", "80", "11"], ["WebSigns", "984", "2,000"]],
        }
    )
    ans = DraftAnswer(claims=[Claim(text="c", evidence=[EvidenceRef(id="E1", quote=quote, cells=cells)])])
    report = check_citations(ans, {"E1": two_row_table}, {}, lambda s: [])
    assert (report.failed == []) is should_pass


def test_read_from_image_on_non_figure_does_not_bypass_value_check() -> None:
    report = check(
        claim("x", "999", "hours", EvidenceRef(id="E1", quote="| AlphaSigns | 80 | 11 |", read_from_image=True))
    )
    assert report.failed == [0]
    assert any("read_from_image is only valid for figure items" in p for p in report.problems)
    assert any("value '999' is not in the cited quotes or cells" in p for p in report.problems)


def test_a_value_read_from_a_figure_image_need_not_be_in_the_quote() -> None:
    figure = Evidence(
        doc_id="f1",
        source_id="alpha",
        item_type="figure",
        label="Figure 2",
        page_start=3,
        page_end=3,
        page_content="Figure 2: Accuracy by model.",
    )
    answer = DraftAnswer(
        claims=[
            Claim(
                text="x",
                value="0.93",
                unit="acc",
                evidence=[EvidenceRef(id="E1", quote="Figure 2: Accuracy by model.", read_from_image=True)],
            )
        ]
    )
    assert check_citations(answer, {"E1": figure}, {}, lambda s: []).failed == []


def test_a_section_quote_gets_the_page_that_holds_it() -> None:
    answer = DraftAnswer(
        claims=[Claim(text="kappa", evidence=[EvidenceRef(id="E2", quote="Annotators reached a kappa of 0.91")])]
    )
    (result,) = check_citations(answer, POOL, {}, lambda s: PAGES[s]).claims
    assert result.passed and result.cited[0].page == 3 and result.cited[0].page_range == (2, 3)


def test_a_quote_that_no_page_holds_keeps_the_page_range() -> None:
    answer = DraftAnswer(
        claims=[Claim(text="kappa", evidence=[EvidenceRef(id="E2", quote="Agreement was measured on 500 sentences")])]
    )
    (result,) = check_citations(answer, POOL, {}, lambda s: PAGES[s]).claims
    assert result.passed and result.cited[0].page is None


def test_web_claims_need_a_url_and_are_labelled_web() -> None:
    (result,) = check(
        Claim(
            text="24 fps",
            value="24",
            unit="fps",
            evidence=[EvidenceRef(id="E3", quote="frame rate of the dataset is 24 fps")],
        )
    ).claims
    assert result.passed and result.origin == "web" and result.cited[0].url == "https://x.example/p"
    no_url = {"E3": WEB.model_copy(update={"url": ""})}
    answer = DraftAnswer(claims=[Claim(text="x", evidence=[EvidenceRef(id="E3", quote="24 fps")])])
    assert "no URL" in check_citations(answer, no_url, {}, lambda s: []).problems[0]


def test_a_claim_with_both_library_and_web_evidence_counts_as_library() -> None:
    (result,) = check(
        claim("x", "", "", EvidenceRef(id="E1", quote="AlphaSigns"), EvidenceRef(id="E3", quote="24 fps"))
    ).claims
    assert result.origin == "library"


# ---- thresholds and setup ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "req_id, expected",
    [
        ("D1", "pass"),
        ("REQ-1", NO_THRESHOLD),
        ("D9", NO_THRESHOLD),
    ],  # D9 is report-only: no threshold in requirements.yaml
)
def test_a_pass_or_fail_verdict_survives_only_with_a_stated_threshold(req_id: str, expected: str) -> None:
    thresholds = {"D1": "P95 wrist error <= 1 cm"}
    assert resolve_verdict(Verdict(req_id=req_id, result="pass"), thresholds).result == expected  # type: ignore[union-attr]
    report = check(claim(verdict=Verdict(req_id=req_id, result="pass")), thresholds=thresholds)
    assert report.claims[0].verdict.result == expected  # type: ignore[union-attr]
    assert resolve_verdict(None, thresholds) is None


def test_requirement_lines_report_the_threshold_or_its_absence() -> None:
    requirements = Requirements(thresholds={"D1": "<= 1 cm"}, ids=["D1", "D9"])
    lines = requirement_lines("Does it meet D1? And what about D9 or REQ-1?", set(), requirements)
    assert lines == ["- D1: threshold <= 1 cm", f"- D9: {NO_THRESHOLD}", f"- REQ-1: {NO_THRESHOLD}"]
    assert requirement_lines("Unrelated question about hours", set(), requirements) == []
    assert requirement_lines("q", {"D9"}, requirements) == [f"- D9: {NO_THRESHOLD}"]  # a verdict id is always reported


def test_setup_match_line_names_the_project_setup_or_says_it_is_missing() -> None:
    setup = {"HW-1": "Apple M5, 24 GB unified memory"}
    line = setup_line(SetupMatch(source_setup="NVIDIA A100", project_id="HW-1", match="no"), setup)
    assert line == 'Setup: source "NVIDIA A100" vs HW-1 (Apple M5, 24 GB unified memory): no'
    assert "not in requirements.yaml" in str(
        setup_line(SetupMatch(source_setup="x", project_id="HW-9", match="unknown"), setup)
    )
    assert setup_line(SetupMatch(), setup) is None


def test_the_shipped_profile_reads_thresholds_and_setup_from_requirements_yaml() -> None:
    profile = load_profile(REPO_ROOT / "profiles" / "text2sign")
    req = profile.requirements
    assert "D1" in req.thresholds and "D9" in req.ids and "D9" not in req.thresholds and "D10" not in req.thresholds
    assert req.setup["HW-1"] == "Apple M5, 24 GB unified memory"
    assert len(req.ids) == 15 and len(req.thresholds) == 13  # D1–D10, K1, K2a, K2b, K3, K4; D9 and D10 are report-only
    assert profile.topic == "sign language generation" and len(profile.example_questions) == 6


def test_parse_requirements_ignores_blank_thresholds_and_non_dict_setup_items() -> None:
    parsed = parse_requirements(
        {
            "requirements": [{"id": "A", "threshold": "  "}, {"id": "B", "threshold": "x"}],
            "setup": {"hw": [{"id": "H", "value": "v"}, "junk", {"id": "E", "value": ""}]},
        }
    )
    assert (parsed.thresholds, parsed.setup, parsed.ids) == ({"B": "x"}, {"H": "v"}, ["A", "B"])


# ---- gates over claims ------------------------------------------------------------------------------------------


def test_grounding_sends_each_claim_with_its_own_quotes_to_the_gate() -> None:
    seen: list[list[ClaimCheck]] = []

    class Spy(LexicalGate):
        def grounded(self, claims: Any) -> GateScores:
            seen.append(list(claims))
            return GateScores([1.0] * len(claims), {"n": 1})

    answer = DraftAnswer(claims=[claim(), claim("sec", "", "", EvidenceRef(id="E2", quote="kappa of 0.91"))])
    scores, usage = check_grounded(Spy(), answer, POOL)
    assert scores == [1.0, 1.0] and usage == {"n": 1}
    first, second = seen[0]
    assert (
        first.claim == "AlphaSigns has 80 hours (value: 80 hours)"
        and "[E1] AlphaSigns Table 1: \"| AlphaSigns | 80 | 11 |\" Cells: ['80', '11']" in first.evidence
    )
    assert second.claim == "sec" and "[E2]" in second.evidence and "Alpha > Annotation" in second.evidence
    assert check_grounded(Spy(), DraftAnswer(), POOL) == ([], None)


def test_the_completeness_gate_also_demands_a_unit_for_every_value() -> None:
    gate = LexicalGate()
    ok = DraftAnswer(summary="AlphaSigns has 80 hours of video", claims=[claim()])
    assert check_answers(gate, "How many hours does AlphaSigns have?", ok, 0.5)[1] is True
    no_unit = DraftAnswer(summary="AlphaSigns has 80 hours of video", claims=[claim(unit="")])
    score, passed, missing, _ = check_answers(gate, "How many hours does AlphaSigns have?", no_unit, 0.5)
    assert not passed and missing == ["claim 1 has a value but no unit"] and score > 0.5
    empty = DraftAnswer(summary="")
    assert check_answers(gate, "How many hours?", empty, 0.5)[2] == [
        "How many hours?"
    ]  # nothing missing was named: the question is


def test_evidence_ids_map_back_to_the_pool() -> None:
    answer = DraftAnswer(evidence_ids={"E1": "t1", "E2": "gone"})
    assert evidence_by_id(answer, [TABLE, SECTION]) == {"E1": TABLE}


# ---- schema, prompts, generators ---------------------------------------------------------------------------------


def test_the_hand_written_schema_matches_the_pydantic_models() -> None:
    props = ANSWER_SCHEMA["properties"]
    assert set(props) == {"summary", "claims", "not_in_library", "missing"} <= set(DraftAnswer.model_fields)
    claim_schema = props["claims"]["items"]
    assert set(claim_schema["properties"]) == set(claim_schema["required"]) == set(Claim.model_fields)
    ref_schema = claim_schema["properties"]["evidence"]["items"]
    assert set(ref_schema["properties"]) == set(EvidenceRef.model_fields)
    assert set(claim_schema["properties"]["setup_match"]["properties"]) == set(SetupMatch.model_fields)
    assert claim_schema["properties"]["verdict"]["anyOf"][1]["properties"]["result"]["enum"] == ["pass", "fail"]


def test_the_system_prompt_takes_its_topic_from_the_profile() -> None:
    assert "feasibility research on tax law" in answer_system("tax law") and "sign language" not in answer_system(
        "tax law"
    )


def test_user_message_lists_requirements_setup_gaps_evidence_and_feedback() -> None:
    message = render_user_message(
        "Q?", "cross_document", {"E1": TABLE}, {"D1": "<= 1 cm"}, {"HW-1": "M5"}, ["torso study"], "claim 1: bad quote"
    )
    assert 'Project requirements with thresholds (requirements.yaml): {"D1": "<= 1 cm"}' in message
    assert 'Project setup: {"HW-1": "M5"}' in message and "- torso study" in message
    assert message.endswith(
        "Your previous answer failed these checks. Write the whole answer again and fix them:\nclaim 1: bad quote"
    )
    assert "requirements.yaml): none" in render_user_message("Q?", "s", {}, {}, {}, [])
    assert "Sub-queries without library evidence:\nnone" in render_user_message("Q?", "s", {}, {}, {}, [])


def test_a_table_is_rendered_with_its_label_pages_and_a_generated_summary_marker() -> None:
    item = render_item("E1", TABLE)
    assert 'id="E1" origin="library" source="alpha"' in item and 'label="Table 1"' in item and 'pages="2-2"' in item
    assert "[Generated summary, not paper text] Compares corpora by size." in item
    assert "[Generated" not in render_item("E2", SECTION) and 'url="https://x.example/p"' in render_item("E3", WEB)


def test_llm_generator_returns_the_validated_draft_with_evidence_ids() -> None:
    raw = {"summary": "s", "claims": [], "not_in_library": ["x"], "missing": []}
    llm = ScriptedLLM({"generate": raw})
    draft = LLMGenerator(llm, load_profile(REPO_ROOT / "profiles" / "text2sign")).generate(
        GenerationRequest("Q?", "single_lookup", [TABLE, SECTION])
    )
    assert draft.evidence_ids == {"E1": "t1", "E2": "s1"} and draft.error is None and draft.not_in_library == ["x"]
    assert llm.calls[0]["answer"] is True and llm.calls[0]["step"] == "generate"


@pytest.mark.parametrize("raised, text", [(ProviderError("limit"), "limit"), (None, "invalid structured output")])
def test_a_failed_generation_is_a_draft_with_an_error_not_an_exception(raised: Exception | None, text: str) -> None:
    llm = ScriptedLLM({"generate": raised or {"summary": 5}})
    draft = LLMGenerator(llm, load_profile(REPO_ROOT / "profiles" / "text2sign")).generate(
        GenerationRequest("Q?", "s", [TABLE], no_library=["a"])
    )
    assert text in str(draft.error) and draft.claims == [] and draft.missing == ["Q?"] and draft.not_in_library == ["a"]


def test_the_extractive_generator_quotes_real_sentences_that_pass_the_citation_check() -> None:
    request = GenerationRequest("What kappa did the annotators reach?", "single_lookup", [TABLE, SECTION, WEB])
    draft = ExtractiveGenerator().generate(request)
    assert [c.evidence[0].id for c in draft.claims] == ["E2"] and draft.missing == []
    assert check_citations(draft, POOL, {}, lambda s: PAGES.get(s, [])).failed == []
    nothing = ExtractiveGenerator().generate(GenerationRequest("zebra giraffe?", "s", [SECTION]))
    assert nothing.claims == [] and nothing.missing == ["zebra giraffe?"]


# ---- report ----------------------------------------------------------------------------------------------------


def report_for(
    answer: DraftAnswer, results: list[dict[str, Any]], question: str = "How many hours?"
) -> tuple[str, dict[str, Any]]:
    citations = check_citations(answer, POOL, {"D1": "<= 1 cm"}, lambda s: PAGES.get(s, []))
    tracker = BudgetTracker(1000)
    tracker.add(UsageRecord("translate", "m", input_tokens=100))
    requirements = Requirements(thresholds={"D1": "<= 1 cm"}, setup={"HW-1": "M5"}, ids=["D1", "D9"])
    now = datetime(2026, 12, 13, 12, 30)
    markdown = render_markdown(
        question=question, scope="single_lookup", answer=answer, citations=citations, subquery_results=results,
        requirements=requirements, missing=["something"], generation_retries=1, web_rounds=0, stopped="", tracker=tracker,
        token_budget=1000, now=now,
    )  # fmt: skip
    record = build_record(
        question=question, scope="single_lookup", sub_queries=[], subquery_results=results, answer=answer, citations=citations,
        checks={}, evidence=evidence_by_id(DraftAnswer(evidence_ids={"E1": "t1"}), [TABLE]), evidence_total=1,
        requirements=requirements, tracker=tracker, token_budget=1000, generation_retries=1, web_rounds=0, stopped="", log=[],
    )  # fmt: skip
    return markdown, record


def test_the_report_separates_library_claims_web_findings_and_gaps() -> None:
    answer = DraftAnswer(
        summary="AlphaSigns has 80 hours.",
        claims=[
            claim(setup_match=SetupMatch(source_setup="studio", project_id="HW-1", match="no")),
            Claim(text="24 fps", value="24", unit="fps", evidence=[EvidenceRef(id="E3", quote="24 fps")]),
        ],
        missing=["a missing part"],
        removed_claims=[{"text": "bad claim", "problems": ["claim 3: quote"]}],
    )
    markdown, _ = report_for(
        answer,
        [
            {
                "sub_query": "torso study",
                "library_found": False,
                "stores": ["vectorstore"],
                "library_candidates": 4,
                "best_library_scores": [[0.31, "Table 1"]],
            }
        ],
        "Does D1 hold? What about D9?",
    )
    for expected in (
        "# Does D1 hold? What about D9?", "Scope: single_lookup. Written 2026-12-13 12:30.", "## Claims from the library",
        "1. AlphaSigns has 80 hours — **80 hours**", '[E1] AlphaSigns (alpha), Table 1, p. 2: "| AlphaSigns | 80 | 11 |" Cells: 80, 11.',
        'Setup: source "studio" vs HW-1 (M5): no', "## Web findings (web, not in library)", "https://x.example/p",
        "- Not in library: torso study — searched: vectorstore; library candidates: 4, none passed the relevance gate; closest: Table 1 (P = 0.31).",
        "## Requirements", "- D1: threshold <= 1 cm", f"- D9: {NO_THRESHOLD}", "## Still missing", "- a missing part", "- something",
        "## Removed claims (failed the checks)", "- bad claim — claim 3: quote", "Claude tokens: 100 of 1000 (translate 100)", "Prompt version: 1",
    ):  # fmt: skip
        assert expected in markdown, expected
    assert (
        markdown.index("## Claims from the library")
        < markdown.index("## Web findings")
        < markdown.index("## Not in library")
    )


def test_a_run_without_claims_still_says_what_it_searched() -> None:
    markdown, _ = report_for(DraftAnswer(), [{"sub_query": "x", "library_found": False, "skipped": "token budget"}])
    assert "(no answer)" in markdown and "Skipped: token budget." in markdown and "## Claims" not in markdown


def test_the_answer_files_are_named_by_time_and_question_and_the_json_holds_the_record(tmp_path: Path) -> None:
    markdown, record = report_for(DraftAnswer(summary="s", claims=[claim()]), [])
    md_path, json_path = write_answer(
        tmp_path / "answers", "Does the corpus have 80 hours?!", markdown, record, datetime(2026, 12, 13, 12, 30, 5)
    )
    assert md_path.name == "20261213-123005-does-the-corpus-have-80-hours.md" and md_path.read_text() == markdown
    import json

    saved = json.loads(json_path.read_text())
    assert (
        saved["prompt_version"] == "1" and saved["tokens_used"] == 100 and saved["answer"]["claims"][0]["value"] == "80"
    )
    assert saved["citations"]["claims"][0]["cited"][0]["label"] == "Table 1" and saved["evidence"][0]["id"] == "E1"


@pytest.mark.parametrize(
    "answer, expected",
    [
        (DraftAnswer(summary="Fine."), "Fine."),
        (DraftAnswer(), "(no answer)"),
        (DraftAnswer(summary="Resting on a removed claim.", removed_claims=[{"text": "c", "problems": []}]), None),
        (DraftAnswer(removed_claims=[{"text": "a"}, {"text": "b"}, {"text": "c"}]), None),
    ],
)
def test_the_summary_is_shown_unless_a_claim_was_removed(answer: DraftAnswer, expected: str | None) -> None:
    shown = summary_text(answer)
    if expected is not None:
        assert shown == expected
    else:
        assert (
            shown.startswith("(summary withheld: ") and "Resting" not in shown and 'see "Removed claims" below' in shown
        )
    assert ("1 claim failed its checks and was removed" in shown) == (len(answer.removed_claims) == 1)
    assert ("3 claims failed their checks and were removed" in shown) == (len(answer.removed_claims) == 3)


def test_summary_withheld_without_removed_claims_states_the_reason() -> None:
    shown = summary_text(DraftAnswer(withheld_summary="Unbacked summary."))
    assert shown == "(summary withheld: no cited claims supported the summary)"
    assert "Unbacked" not in shown
