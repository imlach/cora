"""Redo one runaway turn at another reasoning effort, inside the call.

A runaway turn spends its whole output limit on thinking and commits to
nothing (`spiral.is_uncommitted_draw`). Sending it again as it was mostly
runs away again, and a fresh review throws the gathered evidence away.
`RunawayRetryModel` sends the same messages once more at
`ReviewerConfig.runaway_retry_effort` ("none" turns thinking off where the
backend supports it) and hands the loop that response instead. Tools stay
available and every later turn uses its normal effort. The runaway response
never enters the history. If the redo fails too, its response goes through,
so the older recovery steps in `cora.core.spiral` see what they always saw.

A review must not pass on a turn that did not think, so a redone turn is
marked (`spiral.RUNAWAY_RETRY_KEY`):

- It called a tool: the loop goes on, a later normal turn writes the review.
- It wrote a review: `check_redone_answer` sends that back once as a draft,
  and a normal turn checks it and writes the final one.
- It wrote a blocker: the blocker stands, unchecked, so no later turn can
  turn it into a pass.

A posted body that still comes from a redone turn is cut short
(`Budget.mark_if_unfinished`) and cannot approve.

A call is never redone at the effort it already had. The forced verdict turn
(`continuation._elicit_final_answer`) has its own retry at another effort, so
it runs `without_redo`. Only whole calls are redone. A streamed call (`stream_detection`) passes
through. Imports pydantic_ai at the top, so import this module lazily.
"""

from __future__ import annotations

from dataclasses import replace

from pydantic_ai import ModelRetry
from pydantic_ai.messages import TextPart, ToolCallPart
from pydantic_ai.models.wrapper import WrapperModel

from cora.core import spiral
from cora.core.leak import has_blocker


def with_reasoning_effort(settings, effort: str | None) -> dict:
    """A copy of `settings` that asks for `effort`.

    "none" also turns a configured `enable_thinking` off, for backends that
    read the chat template and not `reasoning_effort`."""
    settings = dict(settings or {})
    extra = dict(settings.get("extra_body") or {})
    if effort:
        extra["reasoning_effort"] = effort
    if effort == "none" and "chat_template_kwargs" in extra:
        extra["chat_template_kwargs"] = {
            **extra["chat_template_kwargs"], "enable_thinking": False,
        }
    if extra:
        settings["extra_body"] = extra
    return settings


def _effort(settings) -> str | None:
    return ((settings or {}).get("extra_body") or {}).get("reasoning_effort")


def _ran_away(response) -> bool:
    return spiral.is_uncommitted_draw(
        finish_reason=response.finish_reason,
        tool_calls=sum(isinstance(p, ToolCallPart) for p in response.parts),
        text="".join(p.content for p in response.parts if isinstance(p, TextPart)),
    )


class RunawayRetryModel(WrapperModel):
    """Answers a runaway turn with one redo of it at `effort`."""

    def __init__(self, wrapped, effort: str):
        super().__init__(wrapped)
        self.effort = effort

    async def request(self, messages, model_settings, model_request_parameters):
        first = await self.wrapped.request(
            messages, model_settings, model_request_parameters
        )
        if not _ran_away(first) or _effort(model_settings) == self.effort:
            return first
        redo = await self.wrapped.request(
            messages,
            with_reasoning_effort(model_settings, self.effort),
            model_request_parameters,
        )
        return replace(
            redo,
            # Both calls were paid for.
            usage=first.usage + redo.usage,
            metadata={
                **(redo.metadata or {}),
                spiral.RUNAWAY_RETRY_KEY: {
                    "effort": self.effort,
                    "discarded_in_tokens": first.usage.input_tokens,
                    "discarded_out_tokens": first.usage.output_tokens,
                    "discarded_id": first.provider_response_id,
                },
            },
        )


def without_redo(agent) -> dict:
    """`agent.run` arguments for a caller that retries a runaway turn itself."""
    model = getattr(agent, "model", None)
    return {"model": model.wrapped} if isinstance(model, RunawayRetryModel) else {}


async def check_redone_answer(ctx, output: str) -> str:
    """Output validator: have a normal turn check a redone turn's review."""
    if spiral.runaway_retry(spiral._last_model_response(ctx.messages)) is None:
        return output
    if ctx.retry:  # checked once already
        return output
    cfg = ctx.deps.cfg
    if has_blocker(output, cfg.verdict_glyphs, cfg.verdict_words):
        return output
    raise ModelRetry(spiral.RUNAWAY_CHECK_PROMPT)
