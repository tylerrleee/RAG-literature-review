from __future__ import annotations

import builtins
import json
import math
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from rag_lit.errors import ProviderError
from rag_lit.providers.embeddings import LocalSTEmbeddings
from rag_lit.providers.fakes import FakeWeb, HashingEmbeddings, LexicalGate, overlap
from rag_lit.providers.gates import ClaimCheck, JevGate
from rag_lit.providers.rerankers import LexicalReranker
from rag_lit.providers.web import ExaSearch

# ---- Jev gate ----------------------------------------------------------------------------------------------------


class FakeJev:
    """Records the request and answers with one P(yes) per question."""

    def __init__(self, scores: dict[str, float] | None = None, error: Exception | None = None) -> None:
        self.scores, self.error, self.requests = scores or {}, error, []

    def system_one(self, *, state: dict[str, Any], questions: dict[str, Any], model: str) -> Any:
        self.requests.append({"state": state, "questions": questions, "model": model})
        if self.error:
            raise self.error
        nouls = {name: SimpleNamespace(noul=self.scores.get(name, 0.5)) for name in questions}
        return SimpleNamespace(nouls=nouls, usage=SimpleNamespace(model_dump=lambda: {"tokens": 7}))


@pytest.fixture(autouse=True)
def fake_typesafe_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """JevGate imports Noul from typesafe_sdk; give it a stand-in when the extra is not installed."""
    import sys

    module = SimpleNamespace(
        Noul=lambda instructions: SimpleNamespace(instructions=instructions), TypeSafeClient=lambda **kw: FakeJev()
    )
    monkeypatch.setitem(sys.modules, "typesafe_sdk", module)


def test_relevance_sends_one_question_per_document_and_returns_scores_in_order() -> None:
    jev = FakeJev({"d0": 0.9, "d1": 0.1})
    result = JevGate("jev-test", jev).relevance("frame rate of How2Sign", ["How2Sign runs at 24 fps", "bread recipe"])
    assert result.scores == [0.9, 0.1] and result.usage == {"tokens": 7}
    request = jev.requests[0]
    assert request["model"] == "jev-test"
    assert request["state"] == {
        "query": "frame rate of How2Sign",
        "documents": {"d0": "How2Sign runs at 24 fps", "d1": "bread recipe"},
    }
    assert list(request["questions"]) == ["d0", "d1"]
    assert "Answer yes only if it is about the subject" in request["questions"]["d0"].instructions


def test_documents_are_cut_to_4000_characters() -> None:
    jev = FakeJev()
    JevGate(client=jev).relevance("q", ["x" * 9000])
    assert len(jev.requests[0]["state"]["documents"]["d0"]) == 4000


def test_grounded_checks_each_claim_against_its_own_evidence() -> None:
    jev = FakeJev({"c0": 0.8, "c1": 0.2})
    result = JevGate(client=jev).grounded([ClaimCheck("80 hours", "[E1] 80 hours"), ClaimCheck("11 signers", "")])
    assert result.scores == [0.8, 0.2]
    assert jev.requests[0]["state"]["evidence"] == {"c0": "[E1] 80 hours", "c1": "(no evidence)"}


def test_answers_is_one_question() -> None:
    jev = FakeJev({"resolves": 0.7})
    assert JevGate(client=jev).answers("q?", "a.").scores == [0.7]


def test_empty_inputs_make_no_request() -> None:
    jev = FakeJev()
    gate = JevGate(client=jev)
    assert gate.relevance("q", []).scores == [] and gate.grounded([]).scores == []
    assert jev.requests == []


def test_sdk_errors_become_provider_errors() -> None:
    with pytest.raises(ProviderError, match="Jev: TimeoutError"):
        JevGate(client=FakeJev(error=TimeoutError("slow"))).relevance("q", ["d"])


# ---- lexical stand-ins ---------------------------------------------------------------------------------------------


def test_lexical_gate_scores_overlap_and_separates_on_topic_from_off_topic() -> None:
    gate = LexicalGate()
    scores = gate.relevance(
        "hours and signers of the corpus", ["The corpus has 80 hours and 11 signers", "Bake bread with flour"]
    ).scores
    assert scores[0] > 0.5 > scores[1]
    assert gate.grounded([ClaimCheck("corpus has 80 hours", "The corpus has 80 hours of video")]).scores[0] == 1.0
    assert overlap("", "anything") == 0.0


def test_lexical_reranker_prefers_the_overlapping_document() -> None:
    scores = LexicalReranker().rerank("avatar comprehension scores", ["scores of avatar comprehension", "hand pose"])
    assert scores[0] > scores[1]


# ---- Exa -----------------------------------------------------------------------------------------------------------


def exa(handler: Any, key: str | None = "k") -> ExaSearch:
    return ExaSearch(key, max_characters=500, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_exa_maps_results_to_web_evidence_and_sends_the_documented_request() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"], seen["body"] = request.headers, json.loads(request.content)
        return httpx.Response(
            200,
            json={"results": [
                {"url": "https://a.example/x", "title": "A", "text": "page text", "publishedDate": "2024-01-01"},
                {"url": "https://b.example/y", "title": "B", "text": ""},  # no text: dropped
            ]},
        )  # fmt: skip

    (item,) = exa(handler).search("how2sign hours", 3)
    assert seen["headers"]["x-api-key"] == "k"
    assert seen["body"] == {"query": "how2sign hours", "numResults": 3, "contents": {"text": {"maxCharacters": 500}}}
    assert (item.origin, item.source_id, item.url, item.title, item.page_content) == (
        "web",
        "web",
        "https://a.example/x",
        "A",
        "page text",
    )
    assert item.doc_id.startswith("web:") and item.store == "websearch" and item.published == "2024-01-01"


def test_exa_without_a_key_or_with_an_http_error_is_a_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProviderError, match="EXA_API_KEY"):
        exa(lambda r: httpx.Response(200, json={}), key=None).search("q", 1)
    with pytest.raises(ProviderError, match="Exa: HTTPStatusError"):
        exa(lambda r: httpx.Response(401, json={"error": "no"})).search("q", 1)
    with pytest.raises(ProviderError, match="Exa"):
        exa(lambda r: httpx.Response(200, content=b"not json")).search("q", 1)


def test_exa_reads_the_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", "from-env")
    seen: list[str] = []
    exa(lambda r: (seen.append(r.headers["x-api-key"]), httpx.Response(200, json={"results": []}))[1], key=None).search(
        "q", 1
    )
    assert seen == ["from-env"]


def test_fake_web_records_queries_and_can_fail() -> None:
    web = FakeWeb(error=ProviderError("down"))
    with pytest.raises(ProviderError):
        web.search("q", 1)
    assert web.queries == ["q"]


# ---- embeddings ----------------------------------------------------------------------------------------------------


def test_hashing_embeddings_are_deterministic_unit_vectors_of_the_requested_width() -> None:
    emb = HashingEmbeddings(dim=64)
    a, b = emb.embed_query("avatar comprehension scores"), emb.embed_query("avatar comprehension scores")
    assert a == b and len(a) == 64 and math.isclose(sum(x * x for x in a), 1.0)


def test_hashing_embeddings_put_shared_words_closer_than_unrelated_text() -> None:
    emb = HashingEmbeddings()
    query = emb.embed_query("number of signers in the corpus")
    near, far = emb.embed_query("the corpus has eleven signers"), emb.embed_query("bake bread with flour")
    dot = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert dot(query, near) > dot(query, far)


def test_a_text_with_no_content_words_still_gets_a_valid_vector() -> None:
    vector = HashingEmbeddings(dim=8).embed_query("the of and")
    assert math.isclose(sum(x * x for x in vector), 1.0)


def test_check_width_rejects_a_wrong_model() -> None:
    with pytest.raises(ProviderError, match="width 3"):
        HashingEmbeddings(dim=8).check_width([[0.0, 0.0, 0.0]])


def test_fingerprint_names_model_revision_and_width() -> None:
    fingerprint = HashingEmbeddings(dim=32, repo="r", revision="v").fingerprint()
    assert (fingerprint.embedder_repo, fingerprint.embedder_revision, fingerprint.embedding_dim) == ("r", "v", 32)


def test_local_embeddings_say_which_extra_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sentence_transformers":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ProviderError, match="extra local-models"):
        LocalSTEmbeddings("BAAI/bge-m3", "rev").embed_query("x")
