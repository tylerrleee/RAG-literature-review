"""The three quality gates of the loop (docs/design.md §3), behind one interface.

| Gate      | Question it answers                                  | Scores returned           |
|-----------|------------------------------------------------------|---------------------------|
| relevance | Does this document help answer the query?            | one P(yes) per document   |
| grounded  | Is this claim fully supported by its quotes?         | one P(yes) per claim      |
| answers   | Does the answer resolve every part of the question?  | one P(yes)                |

``JevGate`` asks TypeSafe Jev (a model that returns calibrated probabilities for typed yes/no questions). ``LexicalGate``
(``providers/fakes.py``) is the offline stand-in. Thresholds live in ``[rag.gates]``; they are proposals until calibrated.
A gate that fails raises ``ProviderError``. The loop does not guess a score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rag_lit.errors import ProviderError

JEV_DOC_CHARS = 4000


@dataclass
class GateScores:
    scores: list[float]
    usage: dict[str, Any] | None = None


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    evidence: str


class Gate(Protocol):
    def relevance(self, query: str, documents: Sequence[str]) -> GateScores: ...

    def grounded(self, claims: Sequence[ClaimCheck]) -> GateScores: ...

    def answers(self, question: str, answer: str) -> GateScores: ...


class JevGate:
    def __init__(self, model: str = "jev-latest", client: Any = None) -> None:
        self.model = model
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from typesafe_sdk import TypeSafeClient
            except ImportError as error:
                raise ProviderError("typesafe-sdk is not installed", hint="uv sync --extra typesafe") from error
            self._client = TypeSafeClient(timeout=60.0)  # one request holds many documents
        return self._client

    def _ask(self, state: dict[str, Any], questions: dict[str, str]) -> GateScores:
        try:
            from typesafe_sdk import Noul

            response = self.client.system_one(
                state=state,
                questions={name: Noul(instructions=text) for name, text in questions.items()},
                model=self.model,
            )
            scores = [float(response.nouls[name].noul) for name in questions]
            return GateScores(scores, response.usage.model_dump())
        except ProviderError:
            raise
        except Exception as error:  # SDK errors are not ours to enumerate
            raise ProviderError(f"Jev: {type(error).__name__}: {str(error)[:200]}") from error

    def relevance(self, query: str, documents: Sequence[str]) -> GateScores:
        if not documents:
            return GateScores([])
        state = {"query": query, "documents": {f"d{n}": d[:JEV_DOC_CHARS] for n, d in enumerate(documents)}}
        questions = {
            f"d{n}": f"Does document d{n} contain information that helps to answer the query? "
            "Answer yes only if it is about the subject of the query, not only about a related subject."
            for n in range(len(documents))
        }
        return self._ask(state, questions)

    def grounded(self, claims: Sequence[ClaimCheck]) -> GateScores:
        if not claims:
            return GateScores([])
        state: dict[str, Any] = {
            "claims": {f"c{n}": c.claim for n, c in enumerate(claims)},
            "evidence": {f"c{n}": c.evidence or "(no evidence)" for n, c in enumerate(claims)},
        }
        questions = {
            f"c{n}": f"Is claim c{n} fully supported by its evidence (evidence.c{n})? "
            "Answer yes only if every fact in the claim is stated in the evidence."
            for n in range(len(claims))
        }
        return self._ask(state, questions)

    def answers(self, question: str, answer: str) -> GateScores:
        return self._ask(
            {"question": question, "answer": answer},
            {
                "resolves": "Does the answer resolve every part of the question? Count a part as resolved "
                "when the answer gives it or states that it is not in the library or not reported."
            },
        )
