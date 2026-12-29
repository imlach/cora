"""Keep a review that was cut short from approving.

A review written before the agent finished (iteration cap, reasoning that
did not terminate) has looked at only part of what it meant to. It may still
report a blocker, but anything less is not a pass: the verdict line is
removed and the check concludes `failure`. `neutral` will not do, because
branch protection counts it as passing.

Runs last in the output pipeline, so no other gate can lift the result.
"""

from __future__ import annotations

from cora.core.leak import _verdict_line_re, verdict_to_conclusion
from cora.core.log import _gha_log
from cora.review._state import ReviewRun

_CAUSES = {
    "max_iterations": "it reached the iteration limit",
    "reasoning_spiral": "the model's reasoning did not finish",
}


def apply_cut_short_gate(run: ReviewRun) -> None:
    """Mark a cut-short review in its body and drop any non-blocking verdict."""
    if not run.cut_short:
        return
    glyphs, words = run.cfg.verdict_glyphs, run.cfg.verdict_words
    blocking = run.verdict == words[2]
    rest = _verdict_line_re(glyphs, words).sub("", run.body_to_post).strip()
    banner = (
        "⚠️ **Review cut short** because "
        f"{_CAUSES.get(run.cut_short, run.cut_short)}. This is not an approval: "
        "what the review did not check may still have problems."
    )
    head = f"{glyphs[2]} {words[2]}\n\n" if blocking else ""
    run.body_to_post = f"{head}{banner}\n\n{rest}"
    if not blocking:
        run.verdict = None
    _gha_log(
        f"agent_review cut_short pr_number={run.pr_number} "
        f"reason={run.cut_short} blocking={str(blocking).lower()}"
    )


def review_conclusion(run: ReviewRun) -> str:
    """The check conclusion for the settled review."""
    return "failure" if run.cut_short else verdict_to_conclusion(run.verdict)


def review_verdict_line(run: ReviewRun) -> str:
    """The one-line outcome shown on the check run."""
    if run.cut_short:
        return (
            f"verdict: {run.verdict} (review cut short)"
            if run.verdict
            else "review cut short, not an approval"
        )
    return f"verdict: {run.verdict}" if run.verdict else "no verdict parsed"
