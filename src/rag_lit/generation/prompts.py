"""Answer prompts. ``PROMPT_VERSION`` goes into every answer record, so a changed prompt is visible in the results.

The system prompt is fixed text, so Claude Code caches it. The question, the requirement and setup dicts, the coverage
list and the evidence go in the user message.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from rag_lit.domain.models import Evidence

PROMPT_VERSION = "1"
MAX_EVIDENCE_ITEMS = 30  # evidence items sent to the model, in retrieval order

ANSWER_SYSTEM = """You write answers for a literature library that supports feasibility research on {topic}. Answer only from the evidence items in the user message.

Evidence items:
- Each item has an id (E1, E2, ...), an origin ("library" = a paper in the library; "web" = a web page found by search, not in the library), its source, location and text.
- Text marked "[Generated description, not paper text]" or "[Generated summary, not paper text]" was written by a model. Use it only to find your way. Never quote it, and never state a fact that only it contains.
- Figure items come with their image. You may read a value from the image; then set read_from_image to true and quote the figure caption.

Claims:
- Write one claim per fact. Each claim cites at least one evidence item.
- quote: copy a passage from the cited item text character for character, at most about 40 words. It must contain the fact of the claim, and for a numeric claim the value. For a table item, also copy the table cells that hold the value into "cells", exactly as written.
- value and unit: for a numeric claim, the value as written in the source and its unit (for example "80" and "hours"). For other claims, empty strings.
- A claim that cites only web items is a web finding. Write web findings only for parts that the library evidence does not answer.
- Do not use general knowledge. If the evidence does not answer a part of the question, list that part in "missing". Do not guess.

Sub-queries without library evidence:
- The user message lists the sub-queries for which the library search kept no item. Put each of them in "not_in_library".

Setup match:
- For a claim about speed, memory, hardware, data or another condition, compare the setup of the source with the project setup items in the user message (for example HW-1). Give source_setup (the condition that the source states), project_id (the project setup id that it is compared with, or "") and match (yes, partial, no or unknown). When no setup applies, use match "not_applicable" and empty strings.

Pass or fail:
- Give a verdict only when the question asks whether something meets a requirement AND the requirement id is in the list "Project requirements with thresholds" in the user message. Then compare the cited value with that threshold. In every other case, verdict is null. Never invent or assume a threshold.

summary: two to four sentences that answer the question from the claims, in plain words."""

GAPS_SYSTEM = (
    "You write web search queries for the parts of a question that a literature answer did not resolve. "
    "Return at most 3 short queries. Name the entity, the metric and the unit. Do not answer."
)


def answer_system(topic: str) -> str:
    return ANSWER_SYSTEM.format(topic=topic)


def _attr(value: object) -> str:
    return str(value).replace('"', "'").replace("\n", " ")


def render_item(eid: str, item: Evidence) -> str:
    kind = "figure" if item.item_type == "figure" else "table" if item.item_type == "table" else None
    extra = ""
    if item.description:
        what = "description" if kind == "figure" else "summary"
        extra = f"\n[Generated {what}, not paper text] {item.description}"
    pages = (
        f"{item.page_start if item.page_start is not None else ''}-{item.page_end if item.page_end is not None else ''}"
    )
    return (
        f'<item id="{eid}" origin="{item.origin}" source="{_attr(item.source_id)}" title="{_attr(item.title)}" '
        f'type="{item.item_type}" label="{_attr(item.label)}" location="{_attr(item.heading_path)}" '
        f'pages="{pages}" url="{_attr(item.url)}">\n{item.page_content}{extra}\n</item>'
    )


def render_user_message(
    question: str,
    scope: str,
    items: Mapping[str, Evidence],
    requirements: Mapping[str, str],
    setup: Mapping[str, str],
    no_library: Sequence[str],
    feedback: str = "",
) -> str:
    head = (
        f"Question: {question}\nScope: {scope}\n\n"
        f"Project requirements with thresholds (requirements.yaml): {json.dumps(dict(requirements)) if requirements else 'none'}\n"
        f"Project setup: {json.dumps(dict(setup)) if setup else 'none'}\n\n"
        "Sub-queries without library evidence:\n"
        + ("\n".join(f"- {s}" for s in no_library) or "none")
        + "\n\nEvidence items:"
    )
    parts = [head, *(render_item(eid, item) for eid, item in items.items())]
    if feedback:
        parts.append(
            "Your previous answer failed these checks. Write the whole answer again and fix them:\n" + feedback
        )
    return "\n".join(parts)
