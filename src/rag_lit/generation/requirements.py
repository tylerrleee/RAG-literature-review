"""Project requirements in an answer: threshold verdicts and setup matches (user story criteria 4 and 5).

- A pass or fail judgment uses only a threshold that the profile's ``requirements.yaml`` states. If the model gives a
  verdict for a requirement with no threshold, the verdict is replaced by "no threshold in requirements.yaml".
- The answer says whether the source's setup matches the project setup (for example HW-1: Apple M5, 24 GB). The project
  setup text comes from the profile; an id that is not in it is reported as "not in requirements.yaml".
"""

from __future__ import annotations

from collections.abc import Mapping

from rag_lit.generation.schemas import NO_THRESHOLD, SetupMatch, Verdict
from rag_lit.profile import Requirements


def resolve_verdict(verdict: Verdict | None, thresholds: Mapping[str, str]) -> Verdict | None:
    if verdict is None or verdict.req_id in thresholds:
        return verdict
    return Verdict(req_id=verdict.req_id, result=NO_THRESHOLD)


def setup_line(match: SetupMatch, setup: Mapping[str, str]) -> str | None:
    if match.match == "not_applicable":
        return None
    project = (
        setup.get(match.project_id, "not in requirements.yaml") if match.project_id else "not in requirements.yaml"
    )
    return f'Setup: source "{match.source_setup}" vs {match.project_id or "project"} ({project}): {match.match}'


def requirement_lines(question: str, verdict_ids: set[str], requirements: Requirements) -> list[str]:
    """The "Requirements" block: every requirement that the question or a verdict names, with its threshold or the
    statement that none exists."""
    ids = sorted(set(requirements.mentioned_ids(question)) | verdict_ids)
    return [
        f"- {req}: threshold {requirements.thresholds[req]}"
        if req in requirements.thresholds
        else f"- {req}: {NO_THRESHOLD}"
        for req in ids
    ]
