"""Claude through Claude Code headless mode (``claude -p``) on the claude.ai subscription login.

This is the one place that builds the command line. The S3–S7 notebooks each carried a copy.

- Each call runs with no tools, no settings files, no MCP servers and no saved session, so the answer depends on the
  prompt only.
- ``ANTHROPIC_API_KEY`` is removed from the call environment, because Claude Code uses that key instead of the login
  when it is set. Variables of a parent Claude Code session are removed for the same reason.
- Calls count against the subscription usage limits. ``BudgetTracker`` adds up input, output and cache tokens so a
  question stays under ``token_budget``.
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import ConfigDict

from rag_lit.errors import BudgetExceededError, ProviderError
from rag_lit.settings import LlmSettings

CLAUDE_BASE_ARGS = ["-p", "--tools", "", "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config"]
_DROPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_EFFORT")
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

Runner = Callable[[list[str], str, dict[str, str], float], "subprocess.CompletedProcess[str]"]


def claude_env(environ: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in environ.items() if k not in _DROPPED_ENV and not k.startswith("CLAUDE_CODE_")}


@dataclass
class UsageRecord:
    step: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens


@dataclass
class BudgetTracker:
    """Claude tokens used by one question. Jev and Exa calls are not Claude tokens and are logged elsewhere."""

    budget: int
    reserve: int = 0
    records: list[UsageRecord] = field(default_factory=list)

    def add(self, record: UsageRecord) -> None:
        self.records.append(record)

    @property
    def used(self) -> int:
        return sum(r.total for r in self.records)

    def has_room(self) -> bool:
        """True while ``reserve`` tokens stay free under the budget for the last answer."""
        return self.used + self.reserve < self.budget

    def require_room(self, what: str) -> None:
        if not self.has_room():
            raise BudgetExceededError(f"{what}: {self.used} of {self.budget} tokens used (reserve {self.reserve})")

    def by_step(self) -> dict[str, int]:
        totals: dict[str, int] = defaultdict(int)
        for record in self.records:
            totals[record.step] += record.total
        return dict(totals)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(r) | {"total": r.total} for r in self.records]


def subprocess_runner(
    command: list[str], stdin: str, env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, input=stdin, capture_output=True, text=True, env=env, timeout=timeout, check=False)


def _text_of(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        else:
            raise ProviderError(
                "image or tool blocks are not supported by the text path",
                hint="figures use stream-json input in phase 2",
            )
    return "\n".join(parts)


class ClaudeCodeChatModel(BaseChatModel):
    """LangChain chat model over ``claude -p``.

    Per-call options go through ``invoke(..., json_schema=..., step=..., answer=...)`` or ``bind``.
    ``structured()`` is the shortcut the stages use (see ``providers.llm.StructuredLLM``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: LlmSettings = LlmSettings()
    tracker: BudgetTracker | None = None
    runner: Any = subprocess_runner
    environ: dict[str, str] | None = None

    @property
    def _llm_type(self) -> str:
        return "claude-code-headless"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"structured": self.llm.structured, "answer": self.llm.answer}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        answer = bool(kwargs.pop("answer", False))
        step = str(kwargs.pop("step", "call"))
        schema: dict[str, Any] | None = kwargs.pop("json_schema", None)
        model = kwargs.pop("model", None) or (self.llm.answer if answer else self.llm.structured)
        effort = kwargs.pop("effort", None) or (self.llm.effort_answer if answer else self.llm.effort_structured)
        timeout = float(
            kwargs.pop("timeout_s", None) or (self.llm.timeout_answer_s if answer else self.llm.timeout_structured_s)
        )
        system = "\n\n".join(_text_of(m) for m in messages if isinstance(m, SystemMessage))
        user = "\n\n".join(_text_of(m) for m in messages if not isinstance(m, SystemMessage))

        command = [self.llm.claude_bin, *CLAUDE_BASE_ARGS, "--model", model, "--effort", effort]
        if system:
            command += ["--system-prompt", system]
        if schema is not None:
            command += ["--json-schema", json.dumps(schema)]
        command += ["--output-format", "json"]

        import os

        env = claude_env(self.environ if self.environ is not None else os.environ)
        try:
            completed = self.runner(command, user, env, timeout)
        except subprocess.TimeoutExpired as error:
            raise ProviderError(f"claude -p timed out after {timeout:.0f} s ({step})") from error
        except OSError as error:
            raise ProviderError(
                f"cannot run {self.llm.claude_bin}: {error}", hint="install Claude Code and log in"
            ) from error

        stdout = completed.stdout or ""
        try:
            result: dict[str, Any] = json.loads(stdout) if stdout.lstrip().startswith("{") else {}
        except json.JSONDecodeError:
            result = {}
        usage = result.get("usage") or {}
        record = UsageRecord(
            step=step,
            model=", ".join(result.get("modelUsage") or {}) or model,
            **{key: int(usage.get(key, 0) or 0) for key in USAGE_KEYS},
        )
        if self.tracker is not None:
            self.tracker.add(record)

        structured = result.get("structured_output")
        if completed.returncode != 0 or result.get("is_error") or not result:
            detail = (
                (result.get("result") if result.get("is_error") else "")
                or (completed.stderr or "")[-300:]
                or (f"exit code {completed.returncode}" if completed.returncode != 0 else "no output")
            )
            raise ProviderError(f"claude -p ({step}): {detail}")
        if schema is not None and structured is None:
            said = str(result.get("result") or "")[:200]
            raise ProviderError(
                f"claude -p ({step}): no structured output" + (f" (the model said: {said})" if said else "")
            )
        content = result.get("result") or (json.dumps(structured) if structured is not None else "")
        message = AIMessage(
            content=content,
            additional_kwargs={
                "structured_output": structured,
                "usage": asdict(record),
                "duration_ms": result.get("duration_ms"),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def structured(
        self, *, system: str, user: str, schema: dict[str, Any], step: str, answer: bool = False
    ) -> dict[str, Any]:
        message = self.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)], json_schema=schema, step=step, answer=answer
        )
        output = message.additional_kwargs["structured_output"]
        if not isinstance(output, dict):
            raise ProviderError(f"claude -p ({step}): structured output is not an object")
        return output

    def with_structured_output(self, schema: Any, *, step: str = "structured", **kwargs: Any) -> Runnable[Any, Any]:
        json_schema = schema if isinstance(schema, dict) else schema.model_json_schema()
        return self.bind(json_schema=json_schema, step=step) | RunnableLambda(
            lambda m: m.additional_kwargs["structured_output"]
        )


def claude_auth_status(claude_bin: str, environ: Mapping[str, str]) -> dict[str, Any]:
    completed = subprocess.run(
        [claude_bin, "auth", "status"], capture_output=True, text=True, env=claude_env(environ), timeout=30, check=False
    )
    status: dict[str, Any] = json.loads(completed.stdout)
    return status
