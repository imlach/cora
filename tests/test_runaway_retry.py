"""The redo of a turn that spent its output limit thinking (`core/runaway.py`).

Uses the real agent factory and loop over the scripted model of
`test_unfinished_review.py`, so the redo, the check turn and the history are
the framework's own.
"""

from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai.models.function import FunctionModel

from cora.config import ReviewerConfig
from cora.core.spiral import RUNAWAY_CHECK_PROMPT
from test_unfinished_review import (
    CAP,
    _budget,
    _Script,
    _spiral,
    _t0,
    _t1,
    _text,
    _tool_call,
)

PASS = "🟢 looks good\n\nChecked."
DRAFT = "🟢 looks good\n\nDraft."
BLOCKER = "🔴 needs changes\n\nThis breaks."


def _cfg(**kwargs) -> ReviewerConfig:
    kwargs.setdefault("spiral_redraw", False)
    return ReviewerConfig(runaway_retry_effort="none", t0_reasoning_effort="low", **kwargs)


@pytest.fixture
def script(monkeypatch):
    def _install(*responses) -> _Script:
        model = _Script(lambda n, _verdict: responses[n - 1])
        monkeypatch.setattr(
            "pydantic_ai.models.openai.OpenAIChatModel",
            lambda *_a, **_k: FunctionModel(model),
        )
        return model

    return _install


def _efforts(model: _Script) -> list:
    return [c["effort"] for c in model.calls]


def test_redone_turn_calls_a_tool_and_the_review_goes_on_thinking(script):
    model = script(_tool_call(1), _spiral(16000), _tool_call(2), _text(PASS))
    budget, lines = _budget(), []

    body, reason, _tools, messages = _t0(budget, cfg=_cfg(), gha_log=lines.append)

    assert (body, reason, budget.cut_short) == (PASS, None, None)
    assert _efforts(model) == ["low", "low", "none", "low"]
    # Same messages, and the runaway thinking is not in the history.
    assert model.calls[2]["tool_returns"] == model.calls[1]["tool_returns"] == 1
    assert not any(p.part_kind == "thinking" for m in messages for p in m.parts)
    # The discarded call is paid for, so it is counted and logged.
    assert budget.output_used >= 16000
    (line,) = [ln for ln in lines if "event=runaway_retry" in ln]
    assert "turn=2 outcome=tool_call effort=none" in line
    assert "discarded_out_tokens=16000" in line


def test_redone_turn_writes_a_draft_that_a_thinking_turn_checks(script):
    model = script(_tool_call(1), _spiral(), _text(DRAFT), _text(PASS))
    budget, lines = _budget(), []

    body, reason, _tools, messages = _t0(budget, cfg=_cfg(), gha_log=lines.append)

    assert (body, reason, budget.cut_short) == (PASS, None, None)
    assert _efforts(model) == ["low", "low", "none", "low"]
    prompts = [p.content for m in messages for p in m.parts if p.part_kind == "retry-prompt"]
    assert prompts == [RUNAWAY_CHECK_PROMPT]
    assert any("event=runaway_check" in ln for ln in lines)
    assert not any("event=tool_error" in ln for ln in lines)


def test_check_turn_may_call_a_tool_first(script):
    script(_tool_call(1), _spiral(), _text(DRAFT), _tool_call(2), _text(BLOCKER))

    assert _t0(_budget(), cfg=_cfg(), max_iterations=5)[0] == BLOCKER


@pytest.mark.parametrize("run", [_t0, _t1])
def test_check_turn_that_runs_away_cannot_approve(script, run):
    model = script(_tool_call(1), _spiral(), _text(DRAFT), _spiral(), _text(PASS))
    budget = _budget()

    result = run(budget, cfg=_cfg())

    assert result[0] == PASS
    assert budget.cut_short == "reasoning_spiral"
    assert len(model.calls) == 5


def test_blocker_from_a_redone_turn_stands_unchecked(script):
    model = script(_tool_call(1), _spiral(), _text(BLOCKER))
    budget = _budget()

    assert _t0(budget, cfg=_cfg())[0] == BLOCKER
    assert budget.cut_short == "reasoning_spiral"
    assert len(model.calls) == 3


def test_redo_that_runs_away_too_ends_as_before(script):
    model = script(_spiral(), _spiral())
    lines = []

    body, reason, _tools, _messages = _t0(_budget(), cfg=_cfg(), gha_log=lines.append)

    assert body == ""
    assert "token limit" in reason
    assert len(model.calls) == 2
    assert any("outcome=failed" in ln for ln in lines)


@pytest.mark.parametrize("redo", [None, "none"], ids=["redo-off", "redo-on"])
@pytest.mark.parametrize("run", [_t0, _t1])
@pytest.mark.parametrize("last, body", [(_text(PASS), PASS), (_spiral(), "")])
def test_forced_verdict_turn_keeps_its_own_retry(script, run, redo, last, body):
    """The same two calls with the redo on or off, also if both run away."""
    model = script(_tool_call(1), _tool_call(2), _tool_call(3), _spiral(), last)
    budget = _budget()
    cfg = _cfg(t1_reasoning_effort="low")
    cfg.runaway_retry_effort = redo
    extra = {"force_verdict_on": CAP} if run is _t0 else {}

    result = run(budget, cfg=cfg, **extra)

    assert result[:2] == (body, "max_iterations")
    assert _efforts(model) == ["low"] * 4 + ["none"]
    assert budget.cut_short == ("max_iterations" if body else None)


def test_blocker_from_a_forced_verdict_turn_stands(script):
    script(_tool_call(1), _tool_call(2), _tool_call(3), _spiral(), _text(BLOCKER))
    budget = _budget()

    body, reason, _tools, _messages = _t0(budget, cfg=_cfg(), force_verdict_on=CAP)

    assert (body, reason) == (BLOCKER, "max_iterations")
    assert budget.cut_short == "max_iterations"


def test_a_call_is_not_redone_at_the_effort_it_had(script):
    model = script(_spiral())
    cfg = _cfg()
    cfg.t0_reasoning_effort = "none"

    assert _t0(_budget(), cfg=cfg)[0] == ""
    assert _efforts(model) == ["none"]


def test_no_progress_conclusion_is_redone_and_checked(script):
    """It is tool-free too, but nothing else retries it."""
    same = _tool_call(1)
    model = script(same, same, same, _spiral(), _text(DRAFT), _text(PASS))
    budget = _budget()

    body = _t0(budget, cfg=_cfg(no_progress_tool_limit=2), max_iterations=9)[0]

    assert (body, budget.cut_short) == (PASS, None)
    assert _efforts(model) == ["low"] * 4 + ["none", "low"]
    assert [c["verdict_turn"] for c in model.calls] == [False] * 3 + [True, True, False]


@pytest.mark.parametrize(
    "answer", [_text(PASS, finish_reason="length"), _tool_call(1)]
)
def test_a_turn_that_committed_is_not_redone(script, answer):
    model = script(answer, _text(PASS))

    _t0(_budget(), cfg=_cfg())

    assert "none" not in _efforts(model)


def test_off_by_default(script):
    model = script(_spiral(), _text(PASS))

    _t0(_budget(), cfg=ReviewerConfig(spiral_redraw=False))

    assert len(model.calls) == 1
    assert ReviewerConfig().runaway_retry_effort is None


def test_env(monkeypatch):
    monkeypatch.setenv("CORA_RUNAWAY_RETRY_EFFORT", "none")

    assert ReviewerConfig.from_env().runaway_retry_effort == "none"


def test_quick_mode_checks_a_redone_review(script):
    import asyncio

    from cora.core.quick_review import quick_review_call

    model = script(_spiral(), _text(DRAFT), _text(PASS))
    budget = _budget()
    body, reason = asyncio.run(
        quick_review_call(
            endpoint_base_url="http://gateway.test/v1",
            llm_gateway_key="dummy",
            model_alias="m",
            system_prompt="review",
            initial_user_prompt="go",
            budget=budget,
            timeout_s=30,
            pr_number="1",
            cfg=_cfg(),
        )
    )

    assert (body, reason, budget.cut_short) == (PASS, None, None)
    assert _efforts(model) == [None, "none", None]


def test_effort_reaches_the_request_body(monkeypatch):
    """Over the real OpenAI client: only `reasoning_effort` differs."""
    from cora.core import litellm_capture

    bodies = []

    def _handler(request):
        bodies.append(json.loads(request.content))
        ran_away = len(bodies) == 1
        message = {"role": "assistant", "content": None if ran_away else PASS}
        if ran_away:
            message["reasoning_content"] = "hmm"
        return httpx.Response(200, json={
            "id": f"gen-{len(bodies)}", "object": "chat.completion", "created": 1,
            "model": "m",
            "choices": [{
                "index": 0, "message": message,
                "finish_reason": "length" if ran_away else "stop",
            }],
            "usage": {
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                "cost": 0.25 * len(bodies),
            },
        })

    build = litellm_capture.build_capture_client
    monkeypatch.setattr(
        litellm_capture, "build_capture_client",
        lambda *a, **k: build(*a, transport=httpx.MockTransport(_handler), **k),
    )
    lines = []

    body = _t0(_budget(), cfg=_cfg(), gha_log=lines.append)[0]

    assert body == PASS
    assert [b.pop("reasoning_effort") for b in bodies] == ["low", "none", "low"]
    assert bodies[0] == bodies[1]
    (retry,) = [ln for ln in lines if "event=runaway_retry" in ln]
    assert "cost_usd=0.25" in retry
