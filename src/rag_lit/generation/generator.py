"""Answer generation.

``LLMGenerator`` calls the answer model with the evidence and the project requirements. ``ExtractiveGenerator`` is the
offline stand-in: it quotes the sentence of each evidence item that best overlaps the question, so the whole loop (and its
citation check) runs without a model. A failed call returns a draft with ``error`` set and no claims; it never raises.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import ValidationError

from rag_lit.domain.models import Evidence
from rag_lit.errors import ProviderError
from rag_lit.generation.prompts import MAX_EVIDENCE_ITEMS, answer_system, render_user_message
from rag_lit.generation.schemas import ANSWER_SCHEMA, Claim, DraftAnswer, EvidenceRef
from rag_lit.profile import Profile
from rag_lit.providers.fakes import best_overlap_sentence, overlap
from rag_lit.providers.llm import StructuredLLM


@dataclass
class GenerationRequest:
    question: str
    scope: str
    evidence: Sequence[Evidence]
    requirements: Mapping[str, str] = field(default_factory=dict)
    setup: Mapping[str, str] = field(default_factory=dict)
    feedback: str = ""
    no_library: Sequence[str] = ()


class AnswerGenerator(Protocol):
    def generate(self, request: GenerationRequest) -> DraftAnswer: ...


def number_evidence(evidence: Sequence[Evidence]) -> dict[str, Evidence]:
    return {f"E{n + 1}": item for n, item in enumerate(evidence[:MAX_EVIDENCE_ITEMS])}


def failed_draft(request: GenerationRequest, error: str) -> DraftAnswer:
    return DraftAnswer(not_in_library=list(request.no_library), missing=[request.question], error=error)


class LLMGenerator:
    def __init__(self, llm: StructuredLLM, profile: Profile) -> None:
        self.llm = llm
        self.system = answer_system(profile.topic)

    def generate(self, request: GenerationRequest) -> DraftAnswer:
        items = number_evidence(request.evidence)
        user = render_user_message(
            request.question,
            request.scope,
            items,
            request.requirements,
            request.setup,
            request.no_library,
            request.feedback,
        )
        try:
            raw = self.llm.structured(system=self.system, user=user, schema=ANSWER_SCHEMA, step="generate", answer=True)
            draft = DraftAnswer.model_validate(raw)
        except ProviderError as error:
            return failed_draft(request, str(error))
        except ValidationError as error:
            return failed_draft(request, f"invalid structured output: {error.errors()[0]['msg']}")
        return draft.model_copy(update={"evidence_ids": {eid: item.doc_id for eid, item in items.items()}})


class ExtractiveGenerator:
    """One claim per evidence item whose best sentence shares at least ``min_overlap`` of the question's words."""

    def __init__(self, min_overlap: float = 0.2) -> None:
        self.min_overlap = min_overlap

    def generate(self, request: GenerationRequest) -> DraftAnswer:
        items = number_evidence(request.evidence)
        claims: list[Claim] = []
        for eid, item in items.items():
            sentence = best_overlap_sentence(request.question, item.page_content)
            if overlap(request.question, sentence) >= self.min_overlap:
                claims.append(Claim(text=sentence, evidence=[EvidenceRef(id=eid, quote=sentence)]))
        return DraftAnswer(
            summary=claims[0].text if claims else "",
            claims=claims,
            not_in_library=list(request.no_library),
            missing=[] if claims else [request.question],
            evidence_ids={eid: item.doc_id for eid, item in items.items()},
        )
