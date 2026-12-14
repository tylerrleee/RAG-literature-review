"""A profile is the domain pack: what the library is about, the project setup and the thresholds that judge a result.

``profiles/<name>/`` holds ``profile.toml`` (name, topic, domain text for the prompts), ``requirements.yaml`` (setup
items and requirements with thresholds) and ``example_questions.txt``. The code reads wording and thresholds from the
profile. A second library (for example the financial-analyst persona in docs/user_story.md) is a second folder, not a
code change.

Threshold rule (user story criterion 5): a pass or fail judgment uses only a threshold that ``requirements.yaml`` states.
``Requirements.thresholds`` holds only the requirements that have one; report-only requirements (empty threshold) are in
``ids`` but not in ``thresholds``, so the answer says "no threshold in requirements.yaml".
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from rag_lit.errors import ConfigError

GENERIC_REQUIREMENT_ID = re.compile(r"\bREQ-\d+\b")


class Requirements(BaseModel):
    thresholds: dict[str, str] = Field(default_factory=dict)  # id -> threshold text, only requirements that state one
    setup: dict[str, str] = Field(default_factory=dict)  # id -> value, for example HW-1
    ids: list[str] = Field(default_factory=list)  # every requirement id, with or without a threshold

    def mentioned_ids(self, question: str) -> list[str]:
        """Requirement ids that a question names: known ids, and anything that looks like ``REQ-<n>``."""
        known = [i for i in self.ids if re.search(rf"(?<![A-Za-z0-9-]){re.escape(i)}(?![A-Za-z0-9-])", question)]
        return sorted(set(known) | set(GENERIC_REQUIREMENT_ID.findall(question)))


class Profile(BaseModel):
    name: str
    topic: str
    domain: str
    requirements: Requirements = Field(default_factory=Requirements)
    example_questions: list[str] = Field(default_factory=list)


def parse_requirements(data: dict[str, Any]) -> Requirements:
    reqs = data.get("requirements") or []
    thresholds = {str(r["id"]): str(r["threshold"]).strip() for r in reqs if str(r.get("threshold") or "").strip()}
    setup = {
        str(item["id"]): str(item["value"]).strip()
        for group in (data.get("setup") or {}).values()
        for item in (group or [])
        if isinstance(item, dict) and str(item.get("value") or "").strip()
    }
    return Requirements(thresholds=thresholds, setup=setup, ids=[str(r["id"]) for r in reqs if "id" in r])


def load_profile(path: Path) -> Profile:
    try:
        meta = tomllib.loads((path / "profile.toml").read_text())
        requirements = parse_requirements(yaml.safe_load((path / "requirements.yaml").read_text()) or {})
    except (OSError, tomllib.TOMLDecodeError, yaml.YAMLError, KeyError) as error:
        raise ConfigError(f"cannot load profile {path}: {error}", hint="see profiles/text2sign/") from error
    questions_file = path / "example_questions.txt"
    questions = (
        [q.strip() for q in questions_file.read_text().splitlines() if q.strip()] if questions_file.is_file() else []
    )
    missing = [k for k in ("name", "topic", "domain") if not meta.get(k)]
    if missing:
        raise ConfigError(f"profile {path}: profile.toml lacks {missing}")
    return Profile(
        name=meta["name"],
        topic=meta["topic"],
        domain=meta["domain"],
        requirements=requirements,
        example_questions=questions,
    )
