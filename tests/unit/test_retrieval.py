"""Stages S3–S6 with a scripted model and the smoke corpus in a FakeStore. Ports of EXAMPLE_QUESTIONS, ROUTE_TESTS and
CONSTRUCT_TESTS from the notebooks, plus the cases that the notebooks only displayed for review."""

from __future__ import annotations

from typing import Any

import pytest

from rag_lit.domain.models import Evidence, SearchFilter
from rag_lit.errors import ProviderError
from rag_lit.providers.fakes import LexicalGate
from rag_lit.providers.gates import ClaimCheck, GateScores
from rag_lit.retrieval.construct import QueryConstructor, relax_filter, validate_proposal
from rag_lit.retrieval.router import Router, build_route_system
from rag_lit.retrieval.search import LibrarySearcher, gate_text, grade_relevance
from rag_lit.retrieval.translate import QueryTranslator
from rag_lit.retrieval.types import SubQuery
from tests.conftest import Index, make_settings
from tests.fakes import ScriptedLLM

ALPHA, BETA, GAMMA = "alpha-signs-dataset", "beta-avatar-study", "gamma-hand-model"


def sq(text: str, *entities: str, evidence: str = "any") -> SubQuery:
    return SubQuery(text=text, entities=list(entities), evidence_type=evidence)  # type: ignore[arg-type]


# ---- S3 translate -----------------------------------------------------------------------------------------------


def translator(index: Index, script: dict[str, Any]) -> tuple[QueryTranslator, ScriptedLLM]:
    llm = ScriptedLLM(script)
    return QueryTranslator(llm, index.settings, index.profile), llm


GOOD = {
    "scope": "cross_document",
    "rationale": "three datasets",
    "sub_queries": [
        {"text": "How2Sign: hours, signers, fps", "entities": ["How2Sign"], "evidence_type": "table"},
        {"text": "OpenASL: hours, signers, fps", "entities": ["OpenASL"], "evidence_type": "table"},
    ],
}


def test_translation_returns_scope_and_sub_queries(smoke_index: Index) -> None:
    stage, llm = translator(smoke_index, {"translate": GOOD})
    result = stage.translate("For How2Sign and OpenASL, what are the hours?")
    assert (result.scope, result.error) == ("cross_document", None)
    assert [s.entities for s in result.sub_queries] == [["How2Sign"], ["OpenASL"]]
    call = llm.calls[0]
    assert call["user"] == "Question: For How2Sign and OpenASL, what are the hours?"
    assert (
        "sign language generation" in call["system"] and "at most 5 sub-queries" in call["system"]
    )  # from the profile and settings


def test_the_domain_comes_from_the_profile_not_from_the_code(smoke_index: Index) -> None:
    profile = smoke_index.profile.model_copy(update={"domain": "quarterly reports of listed companies"})
    stage = QueryTranslator(ScriptedLLM({"translate": GOOD}), smoke_index.settings, profile)
    assert "quarterly reports of listed companies" in stage.system and "sign language" not in stage.system


def test_sub_queries_are_capped_at_max_sub_queries(smoke_index: Index) -> None:
    many = {**GOOD, "sub_queries": [{"text": f"q{n}", "entities": [], "evidence_type": "any"} for n in range(9)]}
    stage = QueryTranslator(
        ScriptedLLM({"translate": many}), make_settings(loop={"max_sub_queries": 3}), smoke_index.profile
    )
    assert [s.text for s in stage.translate("q").sub_queries] == ["q0", "q1", "q2"]


@pytest.mark.parametrize(
    "script, error",
    [
        ({"translate": ProviderError("claude -p (translate): usage limit")}, "usage limit"),
        ({"translate": {"scope": "cross_document", "rationale": "", "sub_queries": []}}, "no sub-query returned"),
        (
            {"translate": {"scope": "weird", "rationale": "", "sub_queries": [{"text": "x"}]}},
            "invalid structured output",
        ),
        ({}, "no script"),
    ],
)
def test_a_failed_translation_degrades_to_the_original_question(
    smoke_index: Index, script: dict[str, Any], error: str
) -> None:
    stage, _ = translator(smoke_index, script)
    result = stage.translate("Does any paper report X?")
    assert result.scope == "open_ended" and [s.text for s in result.sub_queries] == ["Does any paper report X?"]
    assert result.error is not None and error in result.error


# ---- S4 router --------------------------------------------------------------------------------------------------


def router(index: Index, script: dict[str, Any], **settings: Any) -> Router:
    return Router(ScriptedLLM(script), index.store, index.collection, index.catalog, make_settings(**settings))


def pick(*stores: str) -> dict[str, Any]:
    return {"route": {"stores": list(stores), "reason": "because"}}


def test_a_covered_entity_stays_on_the_library(smoke_index: Index) -> None:
    result = router(smoke_index, pick("vectorstore")).route(
        sq("AlphaSigns: frame rate", "AlphaSigns", evidence="table"), "single_lookup"
    )
    assert result.stores == ["vectorstore"] and result.uncovered_entities == [] and result.error is None
    assert result.entity_sources["AlphaSigns"][ALPHA] > 0 and result.reason == "because"


def test_a_work_that_the_library_lacks_adds_websearch_even_if_the_model_did_not_pick_it(smoke_index: Index) -> None:
    """S4b, the coverage rule: a missing work always goes to the web."""
    result = router(smoke_index, pick("vectorstore")).route(
        sq("User study of torso-aware sign rendering", "torso-aware sign rendering"), "single_lookup"
    )
    assert result.stores == ["vectorstore", "websearch"] and result.uncovered_entities == ["torso-aware sign rendering"]


def test_an_entity_that_is_only_a_catalog_id_or_title_counts_as_covered(smoke_index: Index) -> None:
    result = router(smoke_index, pick("vectorstore")).route(
        sq("Beta avatar study overview", "beta avatar study"), "open_ended"
    )
    assert result.uncovered_entities == [] and "websearch" not in result.stores


@pytest.mark.parametrize(
    "entity, should_cover",
    [
        ("Evaluating Signing Avatars with Deaf Participants", True),
        ("Evaluating Signing Avatars", True),
        ("beta-avatar-study", True),
        ("sign", False),
        ("model", False),
        ("data", False),
        ("datasetalpha", False),
    ],
)
def test_catalog_matching_avoids_short_and_cross_seam_substrings(
    smoke_index: Index, entity: str, should_cover: bool
) -> None:
    assert smoke_index.catalog.matches_entity(entity) is should_cover


def test_router_sends_cross_seam_catalog_substring_to_websearch(smoke_index: Index) -> None:
    result = router(smoke_index, pick("vectorstore")).route(sq("datasetalpha study", "datasetalpha"), "single_lookup")
    assert result.uncovered_entities == ["datasetalpha"] and "websearch" in result.stores


def test_matching_ignores_case_spaces_and_punctuation(smoke_index: Index) -> None:
    result = router(smoke_index, pick("vectorstore")).route(sq("x", "ALPHA signs"), "open_ended")
    assert result.uncovered_entities == []  # "alphasigns" occurs in the text although it is spelled "AlphaSigns" there


def test_an_entity_with_no_letters_or_digits_is_never_uncovered(smoke_index: Index) -> None:
    assert router(smoke_index, pick("vectorstore")).route(sq("x", "--"), "open_ended").uncovered_entities == []


def test_a_failed_call_falls_back_to_vectorstore_and_keeps_the_coverage_rule(smoke_index: Index) -> None:
    result = router(smoke_index, {"route": ProviderError("down")}).route(sq("q", "NoSuchSystem"), "open_ended")
    assert result.stores == ["vectorstore", "websearch"] and result.error == "down"


@pytest.mark.parametrize("raw", [{"stores": [], "reason": "x"}, {"stores": ["imagestore"], "reason": "x"}])
def test_no_usable_store_means_vectorstore(smoke_index: Index, raw: dict[str, Any]) -> None:
    """The model returns nothing, or only a store that is switched off in [rag.retrieval] stores."""
    result = router(smoke_index, {"route": raw}).route(sq("q"), "open_ended")
    assert result.stores == ["vectorstore"] and result.error == "no store returned"


def test_stores_come_back_in_a_fixed_order_and_imagestore_needs_to_be_enabled(smoke_index: Index) -> None:
    on = router(
        smoke_index,
        pick("websearch", "imagestore", "vectorstore"),
        retrieval={"stores": ["vectorstore", "imagestore", "websearch"]},
    )
    assert on.route(sq("q"), "open_ended").stores == ["vectorstore", "imagestore", "websearch"]
    assert "imagestore" in on.system and "imagestore" not in router(smoke_index, pick("vectorstore")).system


def test_websearch_can_be_switched_off(smoke_index: Index) -> None:
    off = router(smoke_index, pick("vectorstore"), retrieval={"stores": ["vectorstore"]})
    assert off.route(sq("q", "NoSuchSystem"), "open_ended").stores == ["vectorstore"]


def test_the_prompt_carries_the_catalog_card_and_the_schema_lists_enabled_stores(smoke_index: Index) -> None:
    stage = router(smoke_index, pick("vectorstore"))
    assert smoke_index.catalog.card() in stage.system and "Table 1" in stage.system
    assert stage.schema["properties"]["stores"]["items"]["enum"] == ["vectorstore", "websearch"]
    assert build_route_system(["vectorstore"], "CARD").endswith("Library catalog:\nCARD")


# ---- S5 construct -----------------------------------------------------------------------------------------------


def constructor(index: Index, script: dict[str, Any]) -> QueryConstructor:
    return QueryConstructor(ScriptedLLM(script), index.store, index.collection, index.catalog, index.settings)


def proposal(**kw: Any) -> dict[str, Any]:
    base = {
        "source_ids": [],
        "item_types": [],
        "labels": [],
        "year_min": None,
        "year_max": None,
        "keywords": "",
        "web_query": "w",
    }
    return {"construct": base | kw}


def test_a_named_paper_and_table_label_become_a_filter(smoke_index: Index) -> None:
    """S5a: 'AlphaSigns Table 1 ...' gives a vectorstore filter with the source id and the table kind."""
    result = constructor(
        smoke_index,
        proposal(
            source_ids=[ALPHA],
            item_types=["table"],
            labels=["Table 1"],
            keywords="signers hours frame rate",
            web_query="AlphaSigns hours",
        ),
    ).construct(sq("AlphaSigns Table 1", "AlphaSigns", evidence="table"), ["vectorstore"])
    assert result.filters["vectorstore"] == SearchFilter(
        source_ids=(ALPHA,), item_types=("table",), labels=("Table 1",)
    )
    assert (result.source_ids, result.keywords, result.web_query, result.dropped, result.relaxed) == (
        [ALPHA],
        "signers hours frame",
        "AlphaSigns hours",
        [],
        [],
    )


def test_an_unknown_paper_leaves_no_source_condition(smoke_index: Index) -> None:
    """S5b."""
    result = constructor(smoke_index, proposal(source_ids=["SignDiff-2027"])).construct(
        sq("SignDiff-2027 study", "SignDiff-2027"), ["vectorstore", "websearch"]
    )
    assert result.filters == {"vectorstore": SearchFilter()} and result.dropped == ["source_id SignDiff-2027"]


def test_a_label_that_the_named_paper_does_not_have_is_dropped_and_listed(smoke_index: Index) -> None:
    result = constructor(smoke_index, proposal(source_ids=[BETA], labels=["Table 1"])).construct(
        sq("q"), ["vectorstore"]
    )
    assert result.dropped == ["label Table 1"] and result.filters["vectorstore"].labels == ()


def test_labels_need_exactly_one_source(smoke_index: Index) -> None:
    result = constructor(smoke_index, proposal(source_ids=[ALPHA, BETA], labels=["Table 1"])).construct(
        sq("q"), ["vectorstore"]
    )
    assert result.filters["vectorstore"].labels == () and result.filters["vectorstore"].source_ids == (ALPHA, BETA)
    assert result.dropped == ["label Table 1 (needs exactly one source)"]


def test_duplicate_source_id_still_allows_its_label(smoke_index: Index) -> None:
    result = constructor(smoke_index, proposal(source_ids=[ALPHA, ALPHA], labels=["Table 1"])).construct(
        sq("q"), ["vectorstore"]
    )
    assert result.filters["vectorstore"].source_ids == (ALPHA,)
    assert result.filters["vectorstore"].labels == ("Table 1",)
    assert result.dropped == []


def test_untitled_table_label_is_kept_for_vectorstore(smoke_index: Index) -> None:
    result = constructor(smoke_index, proposal(source_ids=[GAMMA], labels=["Untitled table 1"])).construct(
        sq("q"), ["vectorstore"]
    )
    assert result.filters["vectorstore"].labels == ("Untitled table 1",)
    assert result.dropped == []


def test_a_filter_that_matches_nothing_loses_its_label_first(smoke_index: Index) -> None:
    """Sections never carry a table label, so section + 'Table 2' matches no child; the label is removed, then it works."""
    result = constructor(
        smoke_index, proposal(source_ids=[BETA], item_types=["section"], labels=["Table 2"])
    ).construct(sq("q"), ["vectorstore"])
    assert result.filters["vectorstore"] == SearchFilter(source_ids=(BETA,), item_types=("section",))
    assert result.relaxed == ["vectorstore: no child matches the filter (full); condition removed"]


def test_a_filter_that_still_matches_nothing_is_cleared(smoke_index: Index) -> None:
    result = constructor(smoke_index, proposal(source_ids=[BETA], year_min=2030)).construct(sq("q"), ["vectorstore"])
    assert result.filters["vectorstore"] == SearchFilter() and len(result.relaxed) == 1


def test_item_types_apply_to_the_text_store_and_figure_labels_to_the_image_store(smoke_index: Index) -> None:
    result = constructor(
        smoke_index, proposal(source_ids=[ALPHA], item_types=["table", "figure"], labels=["Table 1"])
    ).construct(sq("q"), ["vectorstore", "imagestore"])
    assert result.filters["vectorstore"].item_types == ("table",)  # "figure" is not a text-store type
    assert result.filters["imagestore"] == SearchFilter()  # no figures indexed in the PoC: relaxed to no filter
    assert any(note.startswith("imagestore") for note in result.relaxed)


def test_inverted_years_are_dropped(smoke_index: Index) -> None:
    result = constructor(smoke_index, proposal(year_min=2024, year_max=2020)).construct(sq("q"), ["vectorstore"])
    assert result.dropped == ["years 2024–2020"] and result.filters["vectorstore"] == SearchFilter()


def test_construction_degrades_when_the_call_fails(smoke_index: Index) -> None:
    result = constructor(smoke_index, {"construct": ProviderError("limit")}).construct(
        sq("find x"), ["vectorstore", "websearch"]
    )
    assert (
        result.filters == {"vectorstore": SearchFilter()} and result.web_query == "find x" and result.error == "limit"
    )


def test_an_empty_web_query_falls_back_to_the_sub_query_text(smoke_index: Index) -> None:
    assert (
        constructor(smoke_index, proposal(web_query="  ")).construct(sq("the text"), ["websearch"]).web_query
        == "the text"
    )


def test_validate_proposal_is_pure(smoke_index: Index) -> None:
    checked = validate_proposal(
        {
            "source_ids": [ALPHA, "Nope"],
            "labels": ["Table 1", "Table 9"],
            "item_types": ["table"],
            "year_min": None,
            "year_max": 2023,
        },
        smoke_index.catalog,
    )
    assert (checked.sources, checked.labels, checked.dropped, checked.year_max) == (
        [ALPHA],
        ["Table 1"],
        ["source_id Nope", "label Table 9"],
        2023,
    )


@pytest.mark.parametrize(
    "matching, expected_filter, notes",
    [
        ({"full"}, "full", 0),
        ({"without labels"}, "without labels", 1),
        (set(), "none", 2),
    ],
)
def test_relax_filter_ladder(matching: set[str], expected_filter: str, notes: int) -> None:
    full = SearchFilter(source_ids=("a",), labels=("Table 1",))
    without = SearchFilter(source_ids=("a",))
    by_name = {"full": full, "without labels": without, "none": SearchFilter()}
    result, log = relax_filter(full, lambda f: 1 if any(by_name[m] == f for m in matching) else 0, "vectorstore")
    assert result == by_name[expected_filter] and len(log) == notes


def test_relax_filter_skips_the_label_step_when_there_is_no_label() -> None:
    _, log = relax_filter(SearchFilter(source_ids=("a",)), lambda f: 0, "vectorstore")
    assert len(log) == 1  # only the full filter is reported; there was no label to drop


# ---- S6 search and the relevance gate ---------------------------------------------------------------------------


def searcher(index: Index, **kw: Any) -> LibrarySearcher:
    return LibrarySearcher(index.store, index.embedder, index.settings, index.collection, **kw)


def test_search_returns_evidence_with_rank_store_and_query(smoke_index: Index) -> None:
    found = searcher(smoke_index).search(
        "hours and signers of continuous ASL corpora", "vectorstore", SearchFilter(), 4, keywords="signers"
    )
    assert found and [e.rank for e in found] == list(range(1, len(found) + 1))
    top = found[0]
    assert (top.label, top.source_id, top.item_type, top.origin, top.store) == (
        "Table 1",
        ALPHA,
        "table",
        "library",
        "vectorstore",
    )
    assert (
        top.rows[0][0] == "Dataset" and top.query.startswith("hours and signers") and top.title.startswith("AlphaSigns")
    )


def test_search_finds_the_known_table_in_the_top_five(smoke_index: Index) -> None:
    """S6b / S2 M9d on the smoke corpus."""
    found = searcher(smoke_index).search(
        "existing ASL corpora: size in hours, number of signers", "vectorstore", SearchFilter(), 5, keywords="signers"
    )
    assert any(e.source_id == ALPHA and e.label == "Table 1" for e in found)


def test_per_source_quota_gives_every_source_its_own_results(smoke_index: Index) -> None:
    """S6d."""
    ids = smoke_index.catalog.source_ids
    found = searcher(smoke_index).search(
        "evaluation metrics and results", "vectorstore", SearchFilter(), 1, source_ids=ids
    )
    assert sorted(e.source_id for e in found) == sorted(ids)
    two = searcher(smoke_index).search(
        "evaluation metrics and results", "vectorstore", SearchFilter(), 2, source_ids=ids
    )
    counts = {s: sum(e.source_id == s for e in two) for s in ids}
    assert max(counts.values()) <= 2 and all(counts.values())


def test_the_quota_respects_the_filters_own_sources(smoke_index: Index) -> None:
    found = searcher(smoke_index).search(
        "results", "vectorstore", SearchFilter(source_ids=(ALPHA,)), 3, source_ids=[ALPHA, BETA]
    )
    assert found and {e.source_id for e in found} == {ALPHA}


def test_the_image_store_has_no_figures_in_the_poc(smoke_index: Index) -> None:
    assert searcher(smoke_index).search("pipeline figure", "imagestore", SearchFilter(), 3) == []


def test_a_reranker_reorders_the_candidates(smoke_index: Index) -> None:
    class Reverse:
        def rerank(self, query: str, documents: Any) -> list[float]:
            return [float(i) for i in range(len(documents))]  # the last candidate wins

    plain = searcher(smoke_index).search("signers", "vectorstore", SearchFilter(), 2)
    reranked = searcher(smoke_index, reranker=Reverse()).search("signers", "vectorstore", SearchFilter(), 2)
    assert len(plain) == len(reranked) == 2 and reranked[0].doc_id != plain[0].doc_id


def evidence(text: str, description: str = "") -> Evidence:
    return Evidence(doc_id=text[:6], source_id="s", item_type="section", page_content=text, description=description)


def test_grade_relevance_keeps_documents_at_or_above_the_threshold() -> None:
    docs = [evidence("The corpus has 80 hours and 11 signers"), evidence("Bake bread with flour and butter")]
    graded = grade_relevance(LexicalGate(), "hours and signers of the corpus", docs, 0.5)
    assert [d.page_content[:10] for d in graded.kept] == ["The corpus"] and graded.kept[0].relevance == 1.0
    assert graded.scores[0] > 0.5 > graded.scores[1]


def test_the_threshold_is_inclusive_and_all_scores_are_returned_for_calibration() -> None:
    class Fixed:
        def relevance(self, query: str, documents: Any) -> GateScores:
            return GateScores([0.5, 0.49, 0.9])

        def grounded(self, claims: Any) -> GateScores:
            raise AssertionError

        def answers(self, question: str, answer: str) -> GateScores:
            raise AssertionError

    graded = grade_relevance(Fixed(), "q", [evidence("aaaaaa1"), evidence("bbbbbb2"), evidence("cccccc3")], 0.5)
    assert [d.page_content for d in graded.kept] == ["aaaaaa1", "cccccc3"] and graded.scores == [0.5, 0.49, 0.9]


def test_generated_descriptions_reach_the_gate_marked_as_generated_and_no_candidates_means_no_call() -> None:
    seen: list[list[str]] = []

    class Spy:
        def relevance(self, query: str, documents: Any) -> GateScores:
            seen.append(list(documents))
            return GateScores([1.0] * len(documents))

        def grounded(self, claims: Any) -> GateScores:
            raise AssertionError

        def answers(self, question: str, answer: str) -> GateScores:
            raise AssertionError

    grade_relevance(Spy(), "q", [evidence("table text", "compares corpora")], 0.5)
    assert seen == [["table text\n[Generated description, not paper text] compares corpora"]]
    assert grade_relevance(Spy(), "q", [], 0.5).kept == [] and len(seen) == 1
    assert gate_text(evidence("x")) == "x"
    _ = ClaimCheck
