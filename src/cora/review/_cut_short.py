"""The one place an unfinished review is kept from passing.

A review is unfinished when the run behind its body did not finish:
it was written after the iteration cap or a reasoning spiral, salvaged,
produced by a conclude-now recovery turn, or cut off at the output limit.
The tiers record that in `Budget.cut_short`; nothing else decides it.

Such a review has looked at only part of what it meant to. It may still
report a blocker, but anything less is not a pass: the verdict line is
removed, the check concludes `failure` (`neutral` counts as passing in
branch protection) and any patch directive is dropped. The tier handoff
reads the same signal so it cannot replace a T0 blocker (`_tiers.py`).

Runs last in the output pipeline, so no other gate can lift the result.
"""

from __future__ import annotations

from cora.core import config as _c
from cora.core.leak import _verdict_line_re, verdict_to_conclusion
from cora.core.log import _gha_log
from cora.core.propose_patch import parse_propose_patch_directive
from cora.review._state import ReviewRun

_CAUSES = {
    "max_iterations": "it reached the iteration limit",
    "reasoning_spiral": "the model's reasoning did not finish",
    "output_limit": "the model's answer hit its output limit",
}


def apply_cut_short_gate(run: ReviewRun) -> None:
    """Mark a cut-short review in its body, drop any non-blocking verdict and
    any patch directive."""
    if not run.cut_short:
        return
    glyphs, words = run.cfg.verdict_glyphs, run.cfg.verdict_words
    # The posted verdict is parsed with the default words and lowercased,
    # while the CI and retraction gates write the configured ones.
    blocking = run.verdict in (_c.VERDICT_WORDS[2], words[2].lower())
    body = run.body_to_post
    while True:
        body, directive = parse_propose_patch_directive(body)
        if directive is None:
            break
        _gha_log("propose_patch suppressed — review cut short")
    verdict_lines = _verdict_line_re(
        (*_c.VERDICT_GLYPHS, *glyphs), (*_c.VERDICT_WORDS, *words)
    )
    rest = verdict_lines.sub("", body).strip()
    banner = (
        "⚠️ **Review cut short** because "
        f"{_CAUSES.get(run.cut_short, run.cut_short)}. This is not an approval: "
        "what the review did not check may still have problems."
    )
    head = f"{glyphs[2]} {run.verdict}\n\n" if blocking else ""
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
