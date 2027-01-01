"""The one place an unfinished review is kept from passing.

A review is unfinished when the run behind its body did not finish:
it was written after the iteration cap, the time limit, empty answers or a
reasoning spiral, salvaged,
produced by a conclude-now recovery turn, cut off at the output limit, or
rewritten by the leak retry from only part of the answer. The run that writes
the body records that in `Budget.cut_short`; nothing else decides it. Runs
that only spend from the budget, such as a second opinion, keep theirs apart
(`Budget.side_run`).

Such a review has looked at only part of what it meant to. It may still
report a blocker, but anything less is not a pass: the verdict line is
removed, the check concludes `failure` (`neutral` counts as passing in
branch protection) and any patch directive is dropped. The tier handoff
reads the same signal so it cannot replace a T0 blocker (`_tiers.py`).

Runs last in the output pipeline, so no other gate can lift the result.
"""

from __future__ import annotations

from cora.core import config as _c
from cora.core.leak import strip_verdict_lines, verdict_to_conclusion
from cora.core.log import _gha_log
from cora.core.propose_patch import strip_patch_directives
from cora.review._state import ReviewRun

_CAUSES = {
    "max_iterations": "it reached the iteration limit",
    "wall_time": "it reached the time limit",
    "empty_answer": "the model stopped without writing an answer",
    "reasoning_spiral": "the model's reasoning did not finish",
    "output_limit": "the model's answer hit its output limit",
    "partial_rewrite": "its verdict was rewritten from only the start of a "
    "longer answer",
}


def apply_cut_short_gate(run: ReviewRun) -> None:
    """Mark a cut-short review in its body, drop any non-blocking verdict and
    any patch directive."""
    cause = run.budget.cut_short
    if not cause:
        return
    glyphs, words = run.cfg.verdict_glyphs, run.cfg.verdict_words
    # A blocker verdict only comes from the parser, which reads the default
    # words. The CI and retraction gates only ever lower it.
    blocking = run.verdict == _c.VERDICT_WORDS[2]
    body = strip_patch_directives(run.body_to_post)
    rest = strip_verdict_lines(body, glyphs, words).strip()
    banner = (
        "⚠️ **Review cut short** because "
        f"{_CAUSES.get(cause, cause)}. This is not an approval: "
        "what the review did not check may still have problems."
    )
    head = f"{glyphs[2]} {run.verdict}\n\n" if blocking else ""
    run.body_to_post = f"{head}{banner}\n\n{rest}"
    if not blocking:
        run.verdict = None
    _gha_log(
        f"agent_review cut_short pr_number={run.pr_number} "
        f"reason={cause} blocking={str(blocking).lower()}"
    )


def review_conclusion(run: ReviewRun) -> str:
    """The check conclusion for the settled review."""
    if run.budget.cut_short:
        return "failure"
    return verdict_to_conclusion(run.verdict)


def review_verdict_line(run: ReviewRun) -> str:
    """The one-line outcome shown on the check run."""
    if run.budget.cut_short:
        return (
            f"verdict: {run.verdict} (review cut short)"
            if run.verdict
            else "review cut short, not an approval"
        )
    return f"verdict: {run.verdict}" if run.verdict else "no verdict parsed"
