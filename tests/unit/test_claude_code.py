"""ClaudeCodeChatModel with a fake runner: the command line, the environment, usage records and every failure path."""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from rag_lit.errors import BudgetExceededError, ProviderError
from rag_lit.providers.claude_code import BudgetTracker, ClaudeCodeChatModel, UsageRecord, claude_env
from rag_lit.providers.llm import UnavailableLLM
from rag_lit.settings import LlmSettings

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}


class FakeRunner:
    def __init__(
        self, stdout: str = "", *, returncode: int = 0, stderr: str = "", raises: Exception | None = None
    ) -> None:
        self.stdout, self.returncode, self.stderr, self.raises = stdout, returncode, stderr, raises
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, command: list[str], stdin: str, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append({"command": command, "stdin": stdin, "env": env, "timeout": timeout})
        if self.raises:
            raise self.raises
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)


def result_json(structured: Any = None, **extra: Any) -> str:
    body: dict[str, Any] = {
        "is_error": False, "result": "ok", "duration_ms": 1200, "num_turns": 1,
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 100},
        "modelUsage": {"claude-haiku-5-5": {}},
    }  # fmt: skip
    if structured is not None:
        body["structured_output"] = structured
    return json.dumps(body | extra)


def model(runner: FakeRunner, tracker: BudgetTracker | None = None, **kw: Any) -> ClaudeCodeChatModel:
    return ClaudeCodeChatModel(runner=runner, tracker=tracker, environ=kw.pop("environ", {"PATH": "/bin"}), **kw)


def test_structured_call_builds_the_expected_command_and_returns_the_json_object() -> None:
    runner = FakeRunner(result_json({"x": 7}))
    out = model(runner).structured(system="SYS", user="USER", schema=SCHEMA, step="route")
    assert out == {"x": 7}
    call = runner.calls[0]
    command = call["command"]
    assert command[:8] == [
        "claude",
        "-p",
        "--tools",
        "",
        "--no-session-persistence",
        "--setting-sources",
        "",
        "--strict-mcp-config",
    ]
    assert command[command.index("--model") + 1] == "claude-haiku-5-5"
    assert command[command.index("--effort") + 1] == "low"
    assert command[command.index("--system-prompt") + 1] == "SYS"
    assert json.loads(command[command.index("--json-schema") + 1]) == SCHEMA
    assert command[-2:] == ["--output-format", "json"]
    assert call["stdin"] == "USER" and call["timeout"] == 180


def test_answer_calls_use_the_answer_model_effort_and_timeout() -> None:
    runner = FakeRunner(result_json({"x": 1}))
    model(runner).structured(system="S", user="U", schema=SCHEMA, step="generate", answer=True)
    command = runner.calls[0]["command"]
    assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
    assert command[command.index("--effort") + 1] == "high"
    assert runner.calls[0]["timeout"] == 900


def test_settings_choose_the_binary_and_models() -> None:
    runner = FakeRunner(result_json({"x": 1}))
    llm = LlmSettings(claude_bin="/opt/claude", structured="m-small", effort_structured="medium")
    model(runner, llm=llm).structured(system="S", user="U", schema=SCHEMA, step="t")
    command = runner.calls[0]["command"]
    assert command[0] == "/opt/claude" and command[command.index("--model") + 1] == "m-small"


def test_the_api_key_and_parent_session_variables_never_reach_the_call() -> None:
    environ = {
        "PATH": "/bin", "HOME": "/h", "ANTHROPIC_API_KEY": "sk-secret", "ANTHROPIC_AUTH_TOKEN": "t",
        "CLAUDECODE": "1", "CLAUDE_EFFORT": "max", "CLAUDE_CODE_ENTRYPOINT": "cli",
    }  # fmt: skip
    assert claude_env(environ) == {"PATH": "/bin", "HOME": "/h"}
    runner = FakeRunner(result_json({"x": 1}))
    model(runner, environ=environ).structured(system="S", user="U", schema=SCHEMA, step="t")
    assert runner.calls[0]["env"] == {"PATH": "/bin", "HOME": "/h"}


def test_usage_is_recorded_per_step_and_totalled() -> None:
    tracker = BudgetTracker(budget=1000, reserve=100)
    runner = FakeRunner(result_json({"x": 1}))
    llm = model(runner, tracker)
    llm.structured(system="S", user="U", schema=SCHEMA, step="translate")
    llm.structured(system="S", user="U", schema=SCHEMA, step="route")
    assert tracker.by_step() == {"translate": 118, "route": 118} and tracker.used == 236
    record = tracker.records[0]
    assert (record.model, record.input_tokens, record.cache_read_input_tokens) == ("claude-haiku-5-5", 10, 100)


def test_usage_is_recorded_even_when_the_call_fails() -> None:
    tracker = BudgetTracker(budget=1000)
    runner = FakeRunner(result_json(None, is_error=True, result="usage limit reached"))
    with pytest.raises(ProviderError, match="usage limit reached"):
        model(runner, tracker).structured(system="S", user="U", schema=SCHEMA, step="generate")
    assert tracker.used == 118


@pytest.mark.parametrize(
    "runner, message",
    [
        (FakeRunner("not json", stderr="boom"), "boom"),
        (FakeRunner(""), "no output"),  # nothing on stdout, nothing on stderr
        (FakeRunner(result_json(None)), "no structured output"),  # a schema was requested but none came back
        (FakeRunner(result_json({"x": 1}), returncode=1, stderr="auth failed"), "auth failed"),
        (FakeRunner(result_json({"x": 1}), returncode=2), "exit code 2"),
        (FakeRunner(raises=subprocess.TimeoutExpired("claude", 180)), "timed out"),
        (FakeRunner(raises=FileNotFoundError("claude")), "cannot run"),
    ],
)
def test_every_failure_is_a_provider_error_with_the_reason(runner: FakeRunner, message: str) -> None:
    with pytest.raises(ProviderError, match=message):
        model(runner).structured(system="S", user="U", schema=SCHEMA, step="t")


def test_nonzero_exit_with_json_records_usage_and_raises() -> None:
    tracker = BudgetTracker(budget=1000)
    runner = FakeRunner(result_json({"x": 1}), returncode=1)
    with pytest.raises(ProviderError, match="exit code 1"):
        model(runner, tracker).structured(system="S", user="U", schema=SCHEMA, step="generate")
    assert tracker.used == 118


def test_a_plain_call_without_a_schema_returns_the_text() -> None:
    runner = FakeRunner(result_json(None, result="hello"))
    message = model(runner).invoke([SystemMessage(content="S"), HumanMessage(content="U")], step="chat")
    assert message.content == "hello"
    assert "--json-schema" not in runner.calls[0]["command"]


def test_with_structured_output_is_a_runnable_that_returns_the_object() -> None:
    runner = FakeRunner(result_json({"x": 3}))
    chain = model(runner).with_structured_output(SCHEMA, step="demo")
    assert chain.invoke([HumanMessage(content="U")]) == {"x": 3}


def test_image_blocks_are_refused_until_phase_two() -> None:
    blocks: list[str | dict[str, Any]] = [{"type": "text", "text": "t"}, {"type": "image", "source": {}}]
    with pytest.raises(ProviderError, match="figures use stream-json"):
        model(FakeRunner(result_json({"x": 1}))).invoke([HumanMessage(content=blocks)], step="t")


def test_budget_keeps_a_reserve_for_the_last_answer() -> None:
    tracker = BudgetTracker(budget=1000, reserve=200)
    tracker.add(UsageRecord("a", "m", input_tokens=799))
    assert tracker.has_room()
    tracker.add(UsageRecord("b", "m", input_tokens=1))
    assert not tracker.has_room()
    with pytest.raises(BudgetExceededError, match="800 of 1000"):
        tracker.require_room("generate")


def test_unavailable_llm_raises_so_stages_take_their_fallback() -> None:
    with pytest.raises(ProviderError, match="no LLM configured"):
        UnavailableLLM().structured(system="S", user="U", schema=SCHEMA, step="t")
