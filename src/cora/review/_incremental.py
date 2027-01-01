"""Incremental re-review — decide the scope, enforce the verdict, save state.

Opt-in (`cfg.incremental_review`), deep mode only: quick mode has no tools
to check a finding against unchanged code, so it neither reads nor writes
state. Two calls from the pipeline:

- `plan_incremental` (context assembly) compares the stored state with this
  run. Every doubt ends in a full review with a named `fallback_reason`.
- `settle_and_save` (output, just before the verdict is published) settles
  the carried findings and saves the result. The model reports on each
  finding; this code decides, and it can only raise the verdict. Cancelled,
  failed and skipped runs never get that far, so the next run's delta starts
  at the last completed review rather than at the last push.

When anything about a completed review is uncertain, it is forgotten: an empty
blob replaces the old state and the next review is full. Keeping the old state
instead would build on a review that never saw the newer findings. Two limits
remain: a store that is down at save time keeps its old state, and runs of one
PR must not overlap, because the last to finish wins.

The next round starts from a compact summary, not from the replayed message
history: that history holds the old commit's whole diff and tool results,
which are stale evidence at the new commit and are paid for on every turn.

Why the merge base decides whether a delta is clean: a PR's own changes are
`merge_base..head`. While the merge base stands still, `old_head..new_head`
holds PR changes only. Merging the base branch into the PR moves it.

After a rebase or base merge that range holds foreign changes, so the review
is full. With `cfg.incremental_rebase` the PR's patch at the old commit is
compared with its patch now, and the delta is `old_head` against `new_head`
for the files whose patch differs.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from typing import TypeVar

from cora.core import config as _c
from cora.core import pr_context as _prc
from cora.core.incremental import (
    SUMMARY_CHAR_CAP,
    Finding,
    ReviewState,
    StateError,
    changed_patch_paths,
    content_diff,
    decode_state,
    drop_unchanged_code_findings,
    encode_state,
    incremental_task,
    parse_delta,
    parse_findings,
    proves_resolution,
    summary_of,
    take_account,
)
from cora.core.leak import _verdict_line_re
from cora.providers.review_state import NullReviewStateStore
from cora.review._state import ReviewRun

T = TypeVar("T")


def _bounded(fn: Callable[[], T]) -> T:
    """Run a store call with a hard deadline. Socket timeouts do not cover
    DNS, and a daemon thread cannot hold up process exit."""
    box: dict = {}

    def _call() -> None:
        try:
            box["value"] = fn()
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    worker = threading.Thread(target=_call, daemon=True)
    worker.start()
    worker.join(_c.REVIEW_STATE_TIMEOUT_S * 2)
    if "error" in box:
        raise box["error"]
    if "value" not in box:
        raise TimeoutError("review-state store")
    return box["value"]


def _enabled(run: ReviewRun) -> bool:
    return run.cfg.incremental_review and not run.is_quick and not run.eval_mode


def _fingerprint(run: ReviewRun) -> str:
    """Hash of what shapes a review besides the primary model. No secrets."""
    from cora import __version__

    cfg = run.cfg
    policy = cfg.escalation_policy
    parts = [
        __version__, run.system_prompt, cfg.skip_t0, cfg.t1_continuation, cfg.t1_model,
        cfg.t1_max_iterations, sorted(cfg.escalation_triggers),
        [(t.model, t.max_iterations) for t in policy.tiers] if policy else None,
        cfg.t2_disagreement, cfg.t2_model, cfg.t0_reasoning_effort,
        cfg.t1_reasoning_effort, cfg.enable_thinking, cfg.verdict_words,
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _load(run: ReviewRun) -> ReviewState:
    cfg = run.cfg
    try:
        blob = _bounded(lambda: run.review_state.load(run.repo, run.pr_number))
    except Exception as exc:  # noqa: BLE001
        # Type only: the message can carry the store's host.
        print(f"::warning::review-state load failed: {type(exc).__name__}")
        raise StateError("store-error") from None
    if not blob:
        raise StateError("no-state")
    state = decode_state(blob, max_bytes=cfg.review_state_max_bytes)
    if (state.repo, state.pr_number) != (run.repo, run.pr_number):
        raise StateError("state-invalid")
    if state.model != run.model:
        raise StateError("model-changed")
    if state.fingerprint != _fingerprint(run):
        raise StateError("config-changed")
    if state.max_iterations < run.max_iterations:
        raise StateError("shallower-mode")
    if state.round >= cfg.incremental_max_rounds:
        raise StateError("round-limit")
    if state.head_sha == run.head_sha:
        raise StateError("no-changes")
    return state


def _plan(run: ReviewRun) -> tuple[ReviewState, str]:
    """The state to build on and the delta since it, or `StateError`."""
    cfg = run.cfg
    if isinstance(run.review_state, NullReviewStateStore):
        raise StateError("no-store")
    if not run.head_sha:
        raise StateError("no-head-sha")
    # Resolved before any other check: a full review has to record it too.
    run.merge_base_sha = _prc.fetch_merge_base(
        run.repo, run.metadata.get("baseRefName") or "", run.head_sha
    )
    if cfg.force_full_review:
        raise StateError("forced")
    state = _load(run)
    rewritten = ""
    if state.base_sha != run.merge_base_sha:
        rewritten = "base-moved"
    elif _prc.fetch_compare_status(run.repo, state.head_sha, run.head_sha) != "ahead":
        rewritten = "not-ancestor"
    if not rewritten:
        delta = _prc.fetch_compare_diff(run.repo, state.head_sha, run.head_sha)
    elif cfg.incremental_rebase:
        delta = _rewritten_delta(run, state)
        run.delta_rewritten = True
    else:
        raise StateError(rewritten)
    if not delta.strip():
        raise StateError("no-changes")
    limit = max(
        cfg.incremental_delta_floor_chars,
        int(len(run.diff_raw) * cfg.incremental_max_delta_ratio),
    )
    if len(delta) > min(limit, cfg.diff_char_cap):
        raise StateError("delta-too-large")
    return state, delta


def _rewritten_delta(run: ReviewRun, state: ReviewState) -> str:
    """`state.head_sha` against this head, for the files whose change in the
    PR differs. A file whose patch moved but whose content did not is left out."""
    paths = changed_patch_paths(
        _prc.fetch_compare_diff(run.repo, state.base_sha, state.head_sha),
        _prc.fetch_compare_diff(run.repo, run.merge_base_sha, run.head_sha),
    )
    if len(paths) > run.cfg.incremental_rebase_max_files:
        raise StateError("delta-too-large")
    return "".join(
        content_diff(
            path,
            _prc.fetch_file_at(run.repo, path, state.head_sha),
            _prc.fetch_file_at(run.repo, path, run.head_sha),
        )
        for path in paths
    )


def plan_incremental(run: ReviewRun) -> None:
    """Set `run.incremental_base` + `run.delta_raw`, or a fallback reason."""
    if not _enabled(run):
        return
    try:
        run.incremental_base, run.delta_raw = _plan(run)
        run.review_round = run.incremental_base.round + 1
    except StateError as exc:
        run.fallback_reason = exc.reason
    except Exception as exc:  # noqa: BLE001
        print(f"::warning::incremental planning failed: {type(exc).__name__}")
        run.fallback_reason = "compare-failed"
    if run.incremental_base is None:
        run.delta_rewritten = False
    base = run.incremental_base
    run.iter_log(
        f"agent_review scope pr_number={run.pr_number} scope={run.review_scope} "
        f"fallback_reason={run.fallback_reason or 'none'} round={run.review_round} "
        f"since={base.head_sha if base else 'none'} delta_chars={len(run.delta_raw)} "
        f"rewritten={str(run.delta_rewritten).lower()}"
    )


def incremental_prompt(run: ReviewRun) -> str:
    """The section to append to the initial prompt; empty on a full review."""
    if run.incremental_base is None:
        return ""
    changed = parse_delta(run.delta_raw)
    return incremental_task(
        run.incremental_base,
        head_sha=run.head_sha,
        unchanged=[p for p in parse_delta(run.diff_raw) if p not in changed],
        rewritten=run.delta_rewritten,
    )


def _split_verdict(body: str) -> str:
    """The review without its verdict word, keeping text on the same line."""
    verdict = _verdict_line_re(_c.VERDICT_GLYPHS, _c.VERDICT_WORDS).match(body)
    if not verdict:
        return body
    line, _, rest = body[verdict.end() :].partition("\n")
    return f"{line.strip(' *_:.,—–-')}\n{rest}"


def _settle(run: ReviewRun, base: ReviewState) -> tuple[str, list[Finding]]:
    """Decide each carried finding, rewrite the body, raise the verdict.
    Returns the model's own review text and the findings that stay open."""
    delta = parse_delta(run.delta_raw)
    count = len(base.findings)
    raw: list[str] = []
    text, account = take_account(_split_verdict(run.body_to_post), count, raw)
    # An agreeing second opinion is not in the body, but its claims count.
    _, second = take_account(run.second_opinion_result.body or "", count, raw)
    # As written, so that a wrong outcome can be traced to its wording.
    for line in raw[:40]:
        run.iter_log(f"agent_review carried_claim pr_number={run.pr_number} line={json.dumps(line[:300])}")
    for number, claims in second.items():
        account.setdefault(number, []).extend(claims)
    text, dropped = drop_unchanged_code_findings(text, delta)

    still_open: list[Finding] = []
    open_lines, resolved_lines = [], []
    for number, finding in enumerate(base.findings, 1):
        claims = account.get(number, [])
        # A line that says resolved or open decides. Other lines then do not count.
        claims = [c for c in claims if c[0] is not None] or claims
        reasons = [detail for resolved, detail in claims if not resolved]
        proven = finding.severity != "blocker" or any(
            proves_resolution(finding.text, detail, delta) for _, detail in claims
        )
        if claims and not reasons and proven:
            resolved_lines.append(
                f"- {finding.severity.capitalize()}: {finding.text[:200]} "
                f"— {claims[0][1] or 'no detail given'}"
            )
            continue
        still_open.append(finding)
        marker = "🚨 **Blocker:**" if finding.severity == "blocker" else "⚠️ **Concern:**"
        if reasons:
            why = f"Still open: {reasons[0][:300] or 'no reason given'}"
        elif claims:
            why = "Harness note: reported resolved, but without a matching quote from the new code."
        else:
            why = "Harness note: not addressed by this review, so still open."
        open_lines.append(f"- {marker} {finding.text}\n  - {why}")

    # The default words, because the rest of the pipeline parses only those.
    # An unparsed verdict concludes `neutral`, the same as the middle entry.
    words = _c.VERDICT_WORDS
    level = words.index(run.verdict) if run.verdict in words else 1
    floor = {"blocker": 2, "concern": 1}
    settled = max([level, *(floor[f.severity] for f in still_open)])

    parts = [
        f"{_c.VERDICT_GLYPHS[settled]} {words[settled]}",
        f"_Incremental review (round {run.review_round}) of the changes since "
        f"{base.head_sha}. The verdict covers the whole PR._",
    ]
    if run.delta_rewritten:
        parts.append(
            "_The branch was rebased or merged with its base since then. Only "
            "files whose change in this PR differs were read again._"
        )
    if settled > level:
        parts.append(
            f"_(harness note: verdict raised from {words[level]} "
            "because earlier findings are still open.)_"
        )
    if open_lines:
        parts.append("**Still open from earlier reviews:**\n" + "\n".join(open_lines))
    if resolved_lines:
        parts.append("**Resolved since then:**\n" + "\n".join(resolved_lines))
    if dropped:
        parts.append(f"_({dropped} non-blocking finding(s) on unchanged code omitted.)_")
    if text.strip():
        parts.append(text.strip("\n"))
    run.body_to_post = "\n\n".join(parts)
    run.verdict = words[settled]
    run.iter_log(
        f"agent_review carried_findings pr_number={run.pr_number} "
        f"round={run.review_round} resolved={len(resolved_lines)} "
        f"open={len(still_open)} verdict_raised={str(settled > level).lower()}"
    )
    return text, still_open


def settle_and_save(run: ReviewRun) -> None:
    """Settle carried findings, then remember this review. Runs after the CI
    and retraction gates, so neither can lower a verdict that a carried
    blocker holds up, and before the verdict is published: a run killed after
    publishing must not leave older state for the next one."""
    if not _enabled(run):
        return
    parsed = run.verdict is not None
    base = run.incremental_base
    if base is not None:
        text, still_open = _settle(run, base)
    else:
        text, still_open = _split_verdict(run.body_to_post), []
    new = parse_findings(text, clean=run.verdict == _c.VERDICT_WORDS[0])
    findings = None if new is None else tuple(dict.fromkeys((*still_open, *new)))
    blocked = run.verdict == _c.VERDICT_WORDS[2]
    certain = (
        parsed
        and findings is not None
        and not (blocked and all(f.severity != "blocker" for f in findings))
        and not run.budget.output_incomplete
        # Its blockers may be others than the ones in the posted review.
        and not run.second_opinion_result.has_blocker
        and run.head_sha
        and run.merge_base_sha
    )
    # An empty blob makes the next review full.
    blob = b""
    if certain:
        summary = f"{base.summary if base else ''} {summary_of(text)}".strip()
        blob = _encode(run, findings, summary)
    if not blob:
        run.iter_log(
            f"agent_review state pr_number={run.pr_number} outcome=forgotten "
            "(the next review will be full)"
        )
    try:
        _bounded(lambda: run.review_state.save(run.repo, run.pr_number, blob))
    except Exception as exc:  # noqa: BLE001
        print(f"::warning::review-state save failed: {type(exc).__name__}")


def _encode(run: ReviewRun, findings: tuple[Finding, ...], summary: str) -> bytes:
    return encode_state(
        ReviewState(
            repo=run.repo,
            pr_number=run.pr_number,
            head_sha=run.head_sha,
            base_sha=run.merge_base_sha,
            verdict=run.verdict,
            findings=findings,
            round=run.review_round,
            max_iterations=run.max_iterations,
            model=run.model,
            fingerprint=_fingerprint(run),
            # Room for every round's `summary_of` under the default round limit.
            summary=summary[:SUMMARY_CHAR_CAP],
        ),
        max_bytes=run.cfg.review_state_max_bytes,
    )
