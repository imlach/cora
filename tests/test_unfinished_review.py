"""Deep reviews that would end without a verdict.

Runs a real Pydantic-AI agent against a scripted `FunctionModel`, so the
iteration cap, the completion-ceiling raise and the message history are the
framework's own. The orchestration side (escalation, the cannot-approve
gate) is in `test_run_review.py`.
"""

from __future__ import annotations

import asyncio

import pytest

from cora.config import ReviewerConfig
from cora.core.budget import Budget

pytest.importorskip("pydantic_ai")

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

VERDICT = "🟢 looks good\n\nCut short; the tests were not read."


def _tool_call(n: int) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart("grep_repo", {"pattern": f"p{n}"}, tool_call_id=f"c{n}")]
    )


def _spiral() -> ModelResponse:
    return ModelResponse(parts=[ThinkingPart("hmm")], finish_reason="length")


def _text() -> ModelResponse:
    return ModelResponse(parts=[TextPart(VERDICT)])


class _Script:
    """Model that answers per `reply(turn, is_verdict_turn)` and records
    what each request carried."""

    # FunctionModel on the older SDK leg names the model after the callable.
    __name__ = "script"

    def __init__(self, reply):
        self.reply = reply
        self.calls: list[dict] = []

    def __call__(self, messages, info):
        parts = [p for m in messages for p in m.parts]
        settings = info.model_settings or {}
        call = {
            "verdict_turn": settings.get("tool_choice") == "none",
            "effort": (settings.get("extra_body") or {}).get("reasoning_effort"),
            "tool_returns": sum(p.part_kind == "tool-return" for p in parts),
            "thinking": sum(p.part_kind == "thinking" for p in parts),
        }
        self.calls.append(call)
        return self.reply(len(self.calls), call["verdict_turn"])


class _Git:
    def grep_repo(self, args):
        return f"EVIDENCE {args['pattern']}"

    def git_show(self, args):
        return "content"

    def list_files(self, args):
        return "f"


@pytest.fixture
def script(monkeypatch):
    def _install(reply) -> _Script:
        model = _Script(reply)

        def _factory(config):
            from cora.core.agent import Deps

            return Agent(
                FunctionModel(model),
                deps_type=Deps,
                output_type=str,
                tools=tuple(config.local_tools),
            )

        monkeypatch.setattr("cora.core.agent.make_review_agent", _factory)
        return model

    return _install


def _budget() -> Budget:
    return Budget(max_input=10**9, max_output=10**9, max_iterations=50)


def _kwargs(budget, **overrides) -> dict:
    base = {
        "endpoint_base_url": "http://gateway.test/v1",
        "llm_gateway_key": "dummy",
        "system_prompt": "review",
        "budget": budget,
        "timeout_s": 30,
        "pr_number": "1",
        "repo": "owner/repo",
        "mcp_url": "",
        "mcp_headers": {},
        "allowed_tools": {"grep_repo", "git_show"},
        "max_iterations": 3,
        "cfg": ReviewerConfig(),
        "git_provider": _Git(),
        "gha_log": lambda _line: None,
    }
    base.update(overrides)
    return base


def _t0(budget, **overrides):
    from cora.core.deep_review import deep_review_call

    return asyncio.run(
        deep_review_call(
            model_alias="t0", initial_user_prompt="go", **_kwargs(budget, **overrides)
        )
    )


def _t1(budget, **overrides):
    from cora.core.continuation import continue_on_t1

    return asyncio.run(
        continue_on_t1(
            t1_model_alias="t1",
            prior_messages=[],
            initial_user_prompt="go",
            **_kwargs(budget, **overrides),
        )
    )


CAP = frozenset({"max_iterations"})
SPIRAL = frozenset({"reasoning_spiral"})


# ── the boundary turn ────────────────────────────────────────────────


def test_cap_ends_in_one_tool_free_verdict_turn_with_the_evidence(script):
    model = script(lambda n, verdict: _text() if verdict else _tool_call(n))
    budget = _budget()

    body, reason, _tools, _messages = _t0(budget, force_verdict_on=CAP)

    assert (body, reason) == (VERDICT, "max_iterations")
    assert budget.cut_short == "max_iterations"
    assert budget.output_incomplete
    assert [c["verdict_turn"] for c in model.calls] == [False, False, False, True]
    # Nothing gathered is lost, the last turn's results included.
    assert model.calls[-1]["tool_returns"] == 3


def test_cap_is_left_to_the_next_tier_when_there_is_one(script):
    model = script(lambda n, verdict: _tool_call(n))
    budget = _budget()

    body, reason, _tools, _messages = _t0(budget)

    assert (body, reason) == ("", "max_iterations")
    assert budget.cut_short is None
    assert len(model.calls) == 3


def test_verdict_turn_that_spirals_is_retried_with_reasoning_off(script):
    def reply(n, verdict):
        if not verdict:
            return _tool_call(n)
        return _spiral() if n == 4 else _text()

    model = script(reply)

    body, _reason, _tools, _messages = _t0(_budget(), force_verdict_on=CAP)

    assert body == VERDICT
    assert [c["effort"] for c in model.calls[-2:]] == [None, "none"]


def test_t1_cap_ends_in_a_cut_short_verdict(script):
    script(lambda n, verdict: _text() if verdict else _tool_call(n))
    budget = _budget()

    body, reason, _tools = _t1(budget)

    assert (body, reason) == (VERDICT, "max_iterations")
    assert budget.cut_short == "max_iterations"


# ── recovery paths ───────────────────────────────────────────────────


def test_redraw_that_runs_into_the_cap_keeps_its_evidence(script):
    """It was reported as a failed re-draw, which dropped the tool results
    and, on T1, ended the review with nothing."""
    script(lambda n, verdict: _spiral() if n == 1 else _tool_call(n))
    budget = _budget()

    body, reason, _tools, messages = _t0(budget)

    assert (body, reason) == ("", "max_iterations")
    returns = [
        p for m in messages for p in m.parts if p.part_kind == "tool-return"
    ]
    assert len(returns) == 2
    assert budget.tool_calls["grep_repo"] == 2


def test_t1_redraw_that_runs_into_the_cap_still_gets_a_verdict(script):
    def reply(n, verdict):
        if verdict:
            return _text()
        return _spiral() if n == 1 else _tool_call(n)

    model = script(reply)

    body, reason, _tools = _t1(_budget())

    assert (body, reason) == (VERDICT, "max_iterations")
    assert model.calls[-1]["tool_returns"] == 2


def test_t1_that_spirals_twice_writes_up_without_the_dead_draws(script):
    def reply(n, verdict):
        if verdict:
            return _text()
        return _tool_call(n) if n == 1 else _spiral()

    model = script(reply)
    budget = _budget()

    body, reason, _tools = _t1(budget)

    assert (body, reason) == (VERDICT, "reasoning_spiral")
    assert budget.cut_short == "reasoning_spiral"
    assert model.calls[-1]["tool_returns"] == 1
    assert model.calls[-1]["thinking"] == 0


@pytest.mark.parametrize("force", [frozenset(), SPIRAL])
def test_failed_spiral_recovery(script, force):
    def reply(n, verdict):
        return _text() if verdict else _spiral()

    model = script(reply)
    budget = _budget()

    body, reason, _tools, _messages = _t0(
        budget, cfg=ReviewerConfig(spiral_recovery=True), force_verdict_on=force
    )

    if force:
        assert (body, reason) == (VERDICT, "reasoning_spiral")
        assert budget.cut_short == "reasoning_spiral"
    else:
        # The reason the tier dispatcher escalates to T1.
        assert body == ""
        assert reason.startswith("agent-loop-errored: spiral-recovery-failed")
    assert sum(c["verdict_turn"] for c in model.calls) == bool(force)


def test_no_verdict_turn_without_the_required_tool_call(script):
    model = script(lambda n, verdict: _text() if verdict else _spiral())

    body, _reason, _tools, _messages = _t0(
        _budget(),
        cfg=ReviewerConfig(require_initial_tool_call=True),
        force_verdict_on=SPIRAL,
    )

    assert body == ""
    assert not any(c["verdict_turn"] for c in model.calls)


def test_tokens_of_an_empty_verdict_attempt_are_still_counted(script):
    def reply(turn, verdict_turn):
        if not verdict_turn:
            return _tool_call(turn)
        if turn == 3:
            return ModelResponse(
                parts=[TextPart(" ")], usage=RequestUsage(output_tokens=5000)
            )
        return _text()

    model = script(reply)
    budget = _budget()
    _t0(budget, max_iterations=2, force_verdict_on=CAP)

    assert [c["verdict_turn"] for c in model.calls] == [False, False, True, True]
    assert budget.output_used >= 5000
