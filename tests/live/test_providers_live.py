"""One real call per provider. Ports of S3 (claude -p), S6a (Jev contract), S6e (Exa) and the S2 embedder probe."""

from __future__ import annotations

import math
import os

import pytest

from rag_lit.doctor import embedder_revision
from rag_lit.providers.claude_code import BudgetTracker, ClaudeCodeChatModel, claude_auth_status
from rag_lit.providers.embeddings import LocalSTEmbeddings
from rag_lit.providers.gates import JevGate
from rag_lit.providers.web import ExaSearch
from rag_lit.settings import Settings
from tests.live.conftest import need_claude, need_key


def test_claude_code_returns_a_structured_object_and_records_tokens() -> None:
    need_claude()
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    status = claude_auth_status(settings.llm.claude_bin, os.environ)
    if not status.get("loggedIn"):
        pytest.skip("claude is not logged in (run `claude auth login`)")
    assert status["authMethod"] == "claude.ai"  # subscription login, not an API key
    tracker = BudgetTracker(budget=200_000)
    llm = ClaudeCodeChatModel(llm=settings.llm, tracker=tracker)
    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    out = llm.structured(system="Return the requested number.", user="Return x = 7.", schema=schema, step="live")
    assert out == {"x": 7}
    assert tracker.used > 0 and tracker.by_step().keys() == {"live"}


def test_jev_scores_a_relevant_document_above_an_off_topic_one() -> None:
    """S6a: the answers are probabilities in [0, 1]; relevant >= relevance_min > off-topic."""
    need_key("TYPESAFE_API_KEY")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    docs = [
        "How2Sign is a multimodal ASL dataset. All videos were recorded at 30 frames per second with a resolution of 1280 x 720.",
        "Mix the flour with butter and sugar, then bake the bread at 180 degrees for 40 minutes.",
        "Several ASL datasets exist; they differ in vocabulary size, number of signers and annotation type.",
    ]
    result = JevGate(settings.gates.model).relevance("What frame rate are the How2Sign videos recorded at?", docs)
    assert all(0.0 <= s <= 1.0 for s in result.scores)
    assert result.scores[0] >= settings.gates.relevance_min > result.scores[1]
    print("Jev P(yes) relevant / off-topic / borderline:", [round(s, 3) for s in result.scores])


def test_jev_checks_groundedness_and_completeness() -> None:
    need_key("TYPESAFE_API_KEY")
    from rag_lit.providers.gates import ClaimCheck

    gate = JevGate()
    grounded = gate.grounded(
        [
            ClaimCheck(
                "How2Sign videos are 30 fps", '[E1] How2Sign: "All videos were recorded at 30 frames per second"'
            ),
            ClaimCheck(
                "How2Sign videos are 60 fps", '[E1] How2Sign: "All videos were recorded at 30 frames per second"'
            ),
        ]
    )
    assert grounded.scores[0] > 0.5 > grounded.scores[1]
    done = gate.answers("What frame rate is How2Sign?", "How2Sign is recorded at 30 fps.").scores[0]
    todo = gate.answers(
        "What frame rate and how many signers does How2Sign have?", "How2Sign is recorded at 30 fps."
    ).scores[0]
    assert done > todo


def test_exa_returns_results_with_url_and_text() -> None:
    need_key("EXA_API_KEY")
    found = ExaSearch().search("How2Sign dataset hours signers frame rate", 3)
    assert found and all(e.url and e.page_content and e.origin == "web" for e in found)


def test_bge_m3_on_mps_gives_unit_vectors_of_width_1024_and_ranks_by_meaning() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    emb = LocalSTEmbeddings(
        settings.embedder.repo, embedder_revision(settings), device="mps", dim=settings.embedder.dim
    )
    query, near, far = emb.embed_documents(
        [
            "What frame rate are the How2Sign videos?",
            "All videos were recorded at 30 frames per second.",
            "Bake the bread for 40 minutes.",
        ]
    )
    assert len(query) == 1024 and math.isclose(sum(x * x for x in query), 1.0, rel_tol=1e-3)
    dot = lambda u, v: sum(a * b for a, b in zip(u, v, strict=True))  # noqa: E731
    assert dot(query, near) > dot(query, far)
