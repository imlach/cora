"""Reviews that run out of steps still end with an answer.

Real agent factory and loop over a scripted `FunctionModel`, as in
`test_unfinished_review.py`: the forced verdict after empty answers and after
the time limit, the time held back for it, and the opt-in wrap-up notice.
"""

from __future__ import annotations

import asyncio
import time

import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ThinkingPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from cora.config import ReviewerConfig
from cora.core.continuation import FINAL_ANSWER_ELICITATION_PROMPT
from cora.core.spiral import WRAP_UP_MARKER
from test_unfinished_review import _budget, _t0, _t1, _text, _tool_call

VERDICT = "🟢 looks good\n\nChecked."
LAST_TIER = frozenset({"max_iterations", "wall_time"})
TIERS = [_t0, _t1]


def _cfg(**kwargs) -> ReviewerConfig:
    kwargs.setdefault("spiral_redraw", False)
    return ReviewerConfig(**kwargs)


def _empty() -> ModelResponse:
    return ModelResponse(parts=[ThinkingPart("hmm")], finish_reason="stop")


def _user_prompts(messages) -> list[str]:
    return [
        p.content for m in messages for p in m.parts if p.part_kind == "user-prompt"
    ]


def _is_verdict_turn(messages) -> bool:
    return FINAL_ANSWER_ELICITATION_PROMPT in _user_prompts(messages)


def _notices(messages) -> list[str]:
    return [p for p in _user_prompts(messages) if p.startswith(WRAP_UP_MARKER)]


@pytest.fixture
def model(monkeypatch):
    """Install `reply(call_number, messages, settings)` as the review model."""

    def _install(reply) -> list:
        calls: list = []

        async def script(messages, info):
            settings = info.model_settings or {}
            calls.append((list(messages), settings))
            out = reply(len(calls), messages, settings)
            return await out if asyncio.iscoroutine(out) else out

        monkeypatch.setattr(
            "pydantic_ai.models.openai.OpenAIChatModel",
            lambda *_a, **_k: FunctionModel(script, model_name="script"),
        )
        return calls

    return _install


def _run(tier, budget, **overrides):
    overrides.setdefault("cfg", _cfg())
    overrides.setdefault("max_iterations", 8)
    if tier is _t1:
        overrides.pop("force_verdict_on", None)
    return tier(budget, **overrides)[:2]


# ── empty answers ────────────────────────────────────────────────────


def _empty_after_guard(verdict_replies):
    replies = iter(verdict_replies)

    def reply(_n, messages, settings):
        if _is_verdict_turn(messages):
            return next(replies)
        if settings.get("tool_choice") == "none":
            return _empty()
        return _tool_call(1)

    return reply


@pytest.mark.parametrize("tier", TIERS)
def test_empty_answers_end_in_the_forced_verdict(model, tier):
    calls = model(_empty_after_guard([_text(VERDICT)]))
    budget, lines = _budget(), []

    body, reason = _run(
        tier, budget, cfg=_cfg(no_progress_tool_limit=2), gha_log=lines.append
    )

    assert (body, reason) == (VERDICT, "empty_answer")
    assert budget.cut_short == "empty_answer"
    assert calls[-1][1]["tool_choice"] == "none"
    assert sum("event=empty_answer " in ln for ln in lines) == 1


@pytest.mark.parametrize("tier", TIERS)
def test_empty_forced_verdict_is_retried_with_reasoning_off(model, tier):
    calls = model(_empty_after_guard([_empty(), _text(VERDICT)]))
    budget = _budget()

    body, _reason = _run(tier, budget, cfg=_cfg(no_progress_tool_limit=2))

    assert body == VERDICT
    assert calls[-1][1]["extra_body"]["reasoning_effort"] == "none"


@pytest.mark.parametrize("tier", TIERS)
def test_empty_answers_end_as_before_when_the_verdict_is_empty_too(model, tier):
    model(_empty_after_guard([_empty(), _empty()]))
    budget = _budget()

    body, reason = _run(tier, budget, cfg=_cfg(no_progress_tool_limit=2))

    assert body == ""
    assert reason.startswith("agent-loop-errored: ")
    assert "maximum output retries" in reason
    assert budget.cut_short is None


# ── the time limit ───────────────────────────────────────────────────


def _hang_after_first(n, messages, _settings):
    if _is_verdict_turn(messages):
        return _text(VERDICT)
    if n == 1:
        return _tool_call(1)
    return asyncio.sleep(30, _text("late"))


@pytest.mark.parametrize("tier", TIERS)
def test_time_limit_leaves_room_for_the_forced_verdict(model, tier):
    model(_hang_after_first)
    budget, lines = _budget(), []
    deadline = time.monotonic() + 3

    body, reason = _run(
        tier,
        budget,
        cfg=_cfg(final_answer_reserve_s=30),
        force_verdict_on=LAST_TIER,
        loop_deadline_monotonic=deadline,
        gha_log=lines.append,
    )

    assert time.monotonic() < deadline
    assert (body, reason) == (VERDICT, "wall_time")
    assert budget.cut_short == "wall_time"
    assert any("event=answer_reserve reserve_s=1 " in ln for ln in lines)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("cut_by", ["loop_check", "ceiling"])
def test_time_limit_without_a_reserve_ends_as_before(
    model, monkeypatch, tier, cut_by
):
    """Default settings: no verdict turn and no second agent session, whether
    the in-loop check or the outer ceiling trips. A late answer is not kept."""
    delay = 1.3
    if cut_by == "ceiling":
        delay = 2.5
        for module in ("deep_review", "continuation"):
            monkeypatch.setattr(f"cora.core.{module}._WALL_TIME_WAIT_FOR_GRACE_S", 0)
    sessions: list = []
    enter = Agent.__aenter__

    async def counted(agent):
        sessions.append(agent)
        return await enter(agent)

    monkeypatch.setattr(Agent, "__aenter__", counted)
    calls = model(lambda _n, _m, _s: asyncio.sleep(delay, _text("late")))
    budget, lines = _budget(), []

    body, reason = _run(
        tier,
        budget,
        force_verdict_on=LAST_TIER,
        loop_deadline_monotonic=time.monotonic() + 1.0,
        gha_log=lines.append,
    )

    assert (body, reason, budget.cut_short) == ("", "wall_time", None)
    assert (len(calls), len(sessions)) == (1, 1)
    assert not any("final_answer_elicitation" in ln for ln in lines)
    assert not any("answer_reserve" in ln for ln in lines)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize(("reserve", "expected"), [(0, VERDICT), (30, "")])
def test_only_a_reserve_cancels_a_running_verdict_turn(
    model, tier, reserve, expected
):
    def reply(n, messages, _settings):
        if _is_verdict_turn(messages):
            return asyncio.sleep(2.5, _text(VERDICT))
        return _tool_call(n)

    model(reply)

    # The cap trips in time; the verdict turn outlasts the deadline.
    body, reason = _run(
        tier,
        _budget(),
        cfg=_cfg(final_answer_reserve_s=reserve),
        force_verdict_on=LAST_TIER,
        max_iterations=2,
        loop_deadline_monotonic=time.monotonic() + 2.0,
    )

    assert (body, reason) == (expected, "max_iterations")


def test_time_limit_is_left_to_the_next_tier_when_there_is_one(model):
    calls = model(_hang_after_first)
    budget = _budget()

    # No reserve and no forced turn: the loop keeps its whole window.
    body, reason = _run(
        _t0, budget, loop_deadline_monotonic=time.monotonic() - 4.5
    )

    assert (body, reason) == ("", "wall_time")
    assert not any(_is_verdict_turn(messages) for messages, _ in calls)


def test_injected_context_moves_the_deadline_of_the_forced_verdict(
    model, monkeypatch
):
    monkeypatch.setattr(
        "cora.core.context_refresher.INJECTION_DEADLINE_EXTENSION_S", 10.0
    )

    class _Refresher:
        last_source = "ci"
        sent = False

        async def refresh(self, *, turn):
            if self.sent:
                return None
            self.sent = True
            return "CI finished"

        def can_extend(self):
            return True

        def record_extension(self):
            pass

    def reply(n, messages, _settings):
        if _is_verdict_turn(messages):
            return _text(VERDICT)
        return asyncio.sleep(0.7, _tool_call(n))

    model(reply)

    # The cap trips after the original deadline, inside the extended one.
    body, reason = _run(
        _t1,
        _budget(),
        max_iterations=4,
        loop_deadline_monotonic=time.monotonic() + 1.8,
        context_refresher=_Refresher(),
    )

    assert (body, reason) == (VERDICT, "max_iterations")


@pytest.mark.parametrize("keep", [True, False])
def test_an_answer_that_arrived_late_is_kept_only_with_a_reserve(keep):
    from cora.core.loop_logging import WallTimeExceeded, iter_with_turn_logging

    async def slow(_messages, _info):
        await asyncio.sleep(1.2)
        return _text(VERDICT)

    async def run():
        async with Agent(FunctionModel(slow, model_name="slow")).iter("go") as run_:
            await iter_with_turn_logging(
                run_,
                phase="T1",
                pr_number="1",
                turn_counter=[0],
                tool_call_counter={},
                log=lambda _line: None,
                loop_deadline_monotonic=time.monotonic() + 1.0,
                keep_late_answer=keep,
            )
            return run_.result

    if keep:
        assert asyncio.run(run()).output == VERDICT
    else:
        with pytest.raises(WallTimeExceeded):
            asyncio.run(run())


# ── the wrap-up notice ───────────────────────────────────────────────


def _concludes_on_notice(n, messages, _settings):
    return _text(VERDICT) if _notices(messages) else _tool_call(n)


@pytest.mark.parametrize("tier", TIERS)
def test_notice_lets_the_model_finish_a_complete_review(model, tier):
    calls = model(_concludes_on_notice)
    budget, lines = _budget(), []

    body, reason = _run(
        tier,
        budget,
        force_verdict_on=LAST_TIER,
        max_iterations=4,
        cfg=_cfg(wrap_up_calls=2),
        gha_log=lines.append,
    )

    assert (body, reason, budget.cut_short) == (VERDICT, None, None)
    assert [len(_notices(messages)) for messages, _ in calls] == [0, 0, 1]
    assert "at most 2 model calls left" in _notices(calls[-1][0])[0]
    (line,) = [ln for ln in lines if "event=wrap_up_notice" in ln]
    assert "turn=3 trigger=calls calls_left=2" in line


@pytest.mark.parametrize("tier", TIERS)
def test_notice_is_sent_once_and_a_model_still_asking_is_cut_short(model, tier):
    calls = model(
        lambda n, messages, _s: _text(VERDICT)
        if _is_verdict_turn(messages)
        else _tool_call(n)
    )
    budget = _budget()

    body, reason = _run(
        tier,
        budget,
        force_verdict_on=LAST_TIER,
        max_iterations=4,
        cfg=_cfg(wrap_up_calls=3),
    )

    assert (body, reason) == (VERDICT, "max_iterations")
    assert budget.cut_short == "max_iterations"
    assert len(_notices(calls[-1][0])) == 1


def test_notice_when_little_time_is_left(model):
    calls = model(_concludes_on_notice)
    lines: list[str] = []

    _run(
        _t1,
        _budget(),
        cfg=_cfg(wrap_up_seconds=600),
        loop_deadline_monotonic=time.monotonic() + 60,
        gha_log=lines.append,
    )

    assert "and about" in _notices(calls[0][0])[0]
    assert any("event=wrap_up_notice turn=1 trigger=time" in ln for ln in lines)


@pytest.mark.parametrize(
    ("tier", "overrides"),
    [
        (_t1, {}),
        (_t0, {"force_verdict_on": LAST_TIER}),
        # A later tier picks up this one's wall-hit.
        (_t0, {"cfg": _cfg(wrap_up_calls=9, wrap_up_seconds=600)}),
    ],
)
def test_no_notice_when_off_or_not_the_last_tier(model, tier, overrides):
    calls = model(lambda n, _m, _s: _tool_call(n) if n < 3 else _text(VERDICT))

    _run(tier, _budget(), **overrides)

    assert not any(_notices(messages) for messages, _ in calls)


def test_notice_does_not_reset_the_no_progress_guard(model):
    calls = model(
        lambda _n, _m, settings: _text(VERDICT)
        if settings.get("tool_choice") == "none"
        else _tool_call(1)
    )

    _run(
        _t1,
        _budget(),
        # The notice lands on the request where the guard trips.
        cfg=_cfg(no_progress_tool_limit=2, wrap_up_calls=5),
    )

    assert isinstance(calls[-1][0][-1].parts[-1], UserPromptPart)
    assert calls[-1][1]["tool_choice"] == "none"


def test_env():
    cfg = ReviewerConfig.from_env(
        {
            "CORA_WRAP_UP_CALLS": "6",
            "CORA_WRAP_UP_SECONDS": "45",
            "CORA_FINAL_ANSWER_RESERVE_S": "30",
        }
    )
    assert (cfg.wrap_up_calls, cfg.wrap_up_seconds) == (6, 45)
    assert cfg.final_answer_reserve_s == 30
    off = ReviewerConfig.from_env({})
    assert (off.wrap_up_calls, off.wrap_up_seconds) == (0, 0)
    assert off.final_answer_reserve_s == 0
