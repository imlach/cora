"""Deep reviews that would end without a verdict.

Runs a real Pydantic-AI agent against a scripted `FunctionModel`, so the
iteration cap, the completion-ceiling raise and the message history are the
framework's own. Also whole reviews over that model, for what an unfinished
run may not do: approve, propose a patch or replace a finished T0 blocker.
The stubbed-tier orchestration cases are in `test_run_review.py`.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from cora.config import ReviewerConfig
from cora.core.budget import Budget
from cora.core.patch_escalation import LABEL_DISAGREEMENT, LABEL_SKIPPED
from cora.escalation import EscalationPolicy, Tier
from cora.providers.retrieval import NullRetrievalProvider
from cora.review import run_review
from test_run_review import RecordingReporter, _cfg, _patch_common, _patch_directive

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


def _spiral(output_tokens: int = 0) -> ModelResponse:
    return ModelResponse(
        parts=[ThinkingPart("hmm")],
        finish_reason="length",
        usage=RequestUsage(output_tokens=output_tokens),
    )


def _text(text: str = VERDICT, finish_reason: str = "stop") -> ModelResponse:
    return ModelResponse(parts=[TextPart(text)], finish_reason=finish_reason)


def _replies(*responses):
    return lambda turn, _verdict_turn: responses[turn - 1]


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
            "template": (settings.get("extra_body") or {}).get("chat_template_kwargs"),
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


# ── a review that did not finish ─────────────────────────────────────


def _review(monkeypatch, **cfg):
    _patch_common(monkeypatch)
    reporter = RecordingReporter()
    cfg = {"mcp_url": "", "max_tool_iterations": 3, **cfg}
    result = run_review(
        _cfg(**cfg),
        reporter=reporter,
        retrieval=NullRetrievalProvider(),
        git=_Git(),
    )
    return result, reporter


def _truncated(verdict: str = "🟢 looks good") -> ModelResponse:
    return _text(
        f"{verdict}\n\nChecked one file, next\n\n{_patch_directive()}\n", "length"
    )


@pytest.mark.parametrize(
    ("cfg", "responses", "cause"),
    [
        ({}, lambda: [_truncated()], "output_limit"),
        ({}, lambda: [_truncated("🟡 minor")], "output_limit"),
        ({}, lambda: [_spiral(), _truncated()], "output_limit"),
        (
            {"spiral_recovery": True},
            lambda: [_spiral(), _spiral(), _text()],
            "reasoning_spiral",
        ),
        (
            {"spiral_degrade_thinking": True},
            lambda: [_spiral(), _spiral(), _text()],
            "reasoning_spiral",
        ),
        ({"max_tool_iterations": 0}, lambda: [_truncated()], "output_limit"),
        (
            {"max_tool_iterations": 0, "spiral_recovery": True},
            lambda: [_spiral(), _text()],
            "reasoning_spiral",
        ),
    ],
    ids=[
        "main-loop",
        "main-loop-minor",
        "redraw",
        "spiral-recovery",
        "degraded-thinking",
        "quick",
        "quick-recovery",
    ],
)
def test_unfinished_run_cannot_approve_or_patch(
    script, monkeypatch, cfg, responses, cause
):
    script(_replies(*responses()))

    result, reporter = _review(
        monkeypatch, propose_patch_dispatch=True, patch_escalation=False, **cfg
    )

    assert (result.cut_short, result.conclusion) == (cause, "failure")
    assert result.verdict is None
    assert "Review cut short" in result.body
    assert "looks good" not in result.body
    assert "propose_patch" not in result.body
    assert reporter.dispatches == []


def test_truncated_prose_rescued_by_the_leak_retry_cannot_approve(script, monkeypatch):
    script(_replies(_spiral(), _text("I checked config.py, next auth", "length")))

    async def leak_retry(**_kw):
        return "🟢 looks good\n\nconfig.py is fine.", None

    monkeypatch.setattr("cora.review._output.quick_review_retry_for_format", leak_retry)
    result, _reporter = _review(monkeypatch)

    assert (result.verdict, result.conclusion) == (None, "failure")


def test_redraw_that_finishes_still_approves(script, monkeypatch):
    script(_replies(_spiral(), _text()))

    result, _reporter = _review(monkeypatch)

    assert (result.cut_short, result.conclusion) == (None, "success")


def test_truncated_t1_redraw_does_not_replace_a_finished_blocker(script, monkeypatch):
    blocker = "🔴 needs changes\n\n- 🚨 **Blocker:** broken."
    script(_replies(_text(blocker), _spiral(), _truncated()))

    result, _reporter = _review(
        monkeypatch,
        t1_continuation=True,
        escalation_triggers=frozenset({"blocker"}),
    )

    assert (result.verdict, result.cut_short) == ("needs changes", None)
    assert "broken" in result.body


@pytest.mark.parametrize(
    ("t1_responses", "cause"),
    [
        (lambda: [_truncated()], "output_limit"),
        (
            lambda: [_text("Half a review, next", "length"), _spiral()],
            "reasoning_spiral",
        ),
    ],
    ids=["truncated", "salvaged"],
)
def test_unfinished_t1_body_reports_no_t1_success(
    script, monkeypatch, t1_responses, cause
):
    script(_replies(_tool_call(1), *t1_responses()))

    async def leak_retry(**_kw):  # salvaged text has no verdict line
        return "🟢 looks good\n\nHalf a review.", None

    monkeypatch.setattr("cora.review._output.quick_review_retry_for_format", leak_retry)
    result, _reporter = _review(
        monkeypatch, max_tool_iterations=1, t1_continuation=True
    )

    assert len(result.tiers_run) == 2
    assert (result.cut_short, result.terminated_reason) == (cause, cause)
    assert result.conclusion == "failure"


# ── tokens and limits of the fallback runs ───────────────────────────


def test_tokens_of_a_spiralled_verdict_attempt_are_counted(script):
    def reply(turn, verdict_turn):
        if not verdict_turn:
            return _tool_call(turn)
        return _spiral(output_tokens=8000) if turn == 3 else _text()

    script(reply)
    budget = _budget()

    body, *_ = _t0(budget, max_iterations=2, force_verdict_on=CAP)

    assert body == VERDICT
    assert budget.output_used >= 8000


@pytest.mark.parametrize("run", [_t0, _t1], ids=["t0", "t1"])
def test_tokens_of_a_capped_redraw_are_counted(script, run):
    def reply(turn, _verdict_turn):
        if turn == 1:
            return _spiral()
        response = _tool_call(turn)
        response.usage = RequestUsage(output_tokens=2000)
        return response

    script(reply)
    budget = _budget()

    _body, reason, *_ = run(budget)

    assert reason == "max_iterations"
    assert budget.output_used >= 4000


@pytest.mark.parametrize(
    "cfg",
    [{"spiral_recovery": True}, {"spiral_degrade_thinking": True}],
    ids=["recovery", "degraded"],
)
def test_tokens_of_failed_redraw_and_recovery_are_counted(script, cfg):
    script(_replies(_spiral(500), _spiral(700), _spiral(900)))
    budget = _budget()

    _t0(budget, cfg=ReviewerConfig(**cfg))

    assert budget.output_used == 2100


def test_tokens_of_failed_quick_recovery_are_counted(script, monkeypatch):
    script(_replies(_spiral(500), _spiral(700)))

    result, _reporter = _review(
        monkeypatch, max_tool_iterations=0, spiral_recovery=True
    )

    assert result.budget.output_used == 1200


def test_spiral_recovery_gets_one_request(script):
    model = script(_replies(_spiral(), _spiral(), _tool_call(3)))

    _body, reason, *_ = _t0(_budget(), cfg=ReviewerConfig(spiral_recovery=True))

    assert reason.startswith("agent-loop-errored: spiral-recovery-failed")
    assert len(model.calls) == 3


def test_reasoning_off_retry_turns_thinking_off(script):
    def reply(turn, verdict_turn):
        if not verdict_turn:
            return _tool_call(turn)
        return _spiral() if turn == 3 else _text()

    model = script(reply)

    _t0(
        _budget(),
        max_iterations=2,
        force_verdict_on=CAP,
        cfg=ReviewerConfig(enable_thinking=True),
    )

    assert [(c["effort"], c["template"]) for c in model.calls[2:]] == [
        (None, {"enable_thinking": True}),
        ("none", {"enable_thinking": False}),
    ]


@pytest.mark.parametrize(
    "cfg",
    [{"conclusion_reasoning_effort": "none"}, {"t0_reasoning_effort": "none"}],
    ids=["conclusion", "tier"],
)
def test_reasoning_off_is_not_sent_twice(script, cfg):
    def reply(turn, verdict_turn):
        return _spiral() if verdict_turn else _tool_call(turn)

    model = script(reply)

    _t0(_budget(), max_iterations=2, force_verdict_on=CAP, cfg=ReviewerConfig(**cfg))

    assert [c["effort"] for c in model.calls if c["verdict_turn"]] == ["none"]


# ── runs after the primary review ────────────────────────────────────


_BLOCKER = "- 🚨 **Blocker:** broken."
_CLEAN = "🟢 looks good\n\nAll good."


def _cut(text: str) -> ModelResponse:
    return _text(f"{text}\n\n{_patch_directive()}\n", "length")


def test_every_directive_in_a_cut_short_review_is_dropped(script, monkeypatch):
    script(_replies(_cut(f"🟡 minor\n\nTwo fixes.\n\n{_patch_directive()}")))

    result, reporter = _review(
        monkeypatch, propose_patch_dispatch=True, patch_escalation=False
    )

    assert "propose_patch" not in result.body
    assert reporter.dispatches == []


@pytest.mark.parametrize("t2", ["🟢 looks good\n\nHalf", "🟡 minor\n\nHalf"])
def test_unfinished_second_opinion_is_not_adopted(script, monkeypatch, t2):
    script(_replies(_text(_CLEAN), _cut(t2)))

    result, reporter = _review(
        monkeypatch,
        t2_disagreement=True,
        propose_patch_dispatch=True,
        patch_escalation=False,
    )

    assert (result.verdict, result.conclusion) == ("looks good", "success")
    assert result.body.strip() == _CLEAN
    assert reporter.dispatches == []
    # Its state stays its own.
    assert (result.cut_short, result.budget.cut_short) == (None, None)
    assert not result.budget.output_incomplete


@pytest.mark.parametrize(
    "t2",
    [f"🔴 needs changes\n\n{_BLOCKER}", f"🟡 minor\n\n{_BLOCKER}"],
    ids=["verdict", "bullet"],
)
def test_blocker_in_an_unfinished_second_opinion_still_blocks(script, monkeypatch, t2):
    script(_replies(_text(_CLEAN), _cut(t2)))

    result, reporter = _review(
        monkeypatch,
        t2_disagreement=True,
        propose_patch_dispatch=True,
        patch_escalation=False,
    )

    assert (result.verdict, result.conclusion) == ("needs changes", "failure")
    assert result.body.startswith("🔴 needs changes")
    assert "did not finish" in result.body
    assert "All good" in result.body and "broken" in result.body
    assert "looks good" not in result.body
    assert "propose_patch" not in result.body
    assert reporter.dispatches == []


@pytest.mark.parametrize(
    ("t2", "label"),
    [
        ("🟢 looks good\n\nHalf", LABEL_SKIPPED),
        (f"🔴 needs changes\n\n{_BLOCKER}", LABEL_DISAGREEMENT),
    ],
    ids=["approval", "blocker"],
)
@pytest.mark.parametrize("second_opinion", [True, False], ids=["reused", "verifier"])
def test_unfinished_second_opinion_cannot_agree_with_a_patch(
    script, monkeypatch, second_opinion, t2, label
):
    script(_replies(_text(f"🟡 minor\n\nA nit.\n\n{_patch_directive()}"), _cut(t2)))

    result, reporter = _review(
        monkeypatch,
        t2_disagreement=second_opinion,
        propose_patch_dispatch=True,
        patch_escalation=True,
    )

    assert [name for name, _pr in reporter.labels] == [label]
    assert len(reporter.dispatches) == 1
    assert (result.cut_short, result.budget.cut_short) == (None, None)


def _rewrite(monkeypatch, content: str, finish_reason: str = "stop") -> None:
    """Stand in for the client behind the leak retry."""

    async def create(**_kw):
        choice = SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason=finish_reason
        )
        response = SimpleNamespace(choices=[choice], usage=None)
        return SimpleNamespace(parse=lambda: response)

    class _Client:
        chat = SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=create)
            )
        )

        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    monkeypatch.setattr("openai.AsyncOpenAI", _Client)


@pytest.mark.parametrize(
    ("body", "finish_reason", "expected"),
    [
        ("Read a.py, all fine.", "stop", (None, "success")),
        ("Read a.py, all fine.", "length", ("output_limit", "failure")),
        (
            "Read a.py, all fine. " * 320 + "\nauth.py lets anyone in.",
            "stop",
            ("partial_rewrite", "failure"),
        ),
    ],
    ids=["short", "cut-rewrite", "long-body"],
)
def test_leak_retry_approves_only_a_whole_rewrite_of_a_whole_body(
    script, monkeypatch, body, finish_reason, expected
):
    script(_replies(_text(body)))
    _rewrite(monkeypatch, _CLEAN, finish_reason)

    result, _reporter = _review(monkeypatch)

    assert (result.cut_short, result.conclusion) == expected


def _two_tiers(*triggers: str) -> EscalationPolicy:
    """A custom ladder, which hands over through `ReprefillConnector`."""
    return EscalationPolicy(
        tiers=[Tier("t0", max_iterations=1), Tier("t1", max_iterations=3)],
        escalate_on=frozenset(triggers),
    )


def test_reprefill_keeps_a_finished_blocker_when_t1_errors(script, monkeypatch):
    def reply(turn, _verdict_turn):
        if turn == 1:
            return _text(f"🔴 needs changes\n\n{_BLOCKER}")
        raise RuntimeError("backend gone")

    script(reply)

    result, _reporter = _review(monkeypatch, escalation_policy=_two_tiers("blocker"))

    assert (result.verdict, result.conclusion) == ("needs changes", "failure")
    assert "broken" in result.body


def test_reprefill_reports_why_t1_did_not_finish(script, monkeypatch):
    script(_replies(_tool_call(1), _truncated()))

    result, _reporter = _review(
        monkeypatch,
        max_tool_iterations=1,
        escalation_policy=_two_tiers("wall_hit"),
    )

    assert (result.cut_short, result.terminated_reason) == (
        "output_limit",
        "output_limit",
    )
