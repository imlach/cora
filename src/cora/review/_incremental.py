"""Incremental re-review — decide the scope, enforce the verdict, save state.

Opt-in (`cfg.incremental_review`), deep mode only: quick mode has no tools
to check a finding against unchanged code, so it neither reads nor writes
state. Three calls from the pipeline:

- `plan_incremental` (context assembly) compares the stored state with this
  run. Every doubt ends in a full review with a named `fallback_reason`.
- `apply_incremental_gate` (output) settles the carried findings. The model
  reports on each one; this code decides. It can only raise the verdict.
- `save_state` (finalize) runs after the review is posted. Cancelled, failed
  and skipped runs never get that far, so the next run's delta starts at the
  last completed review rather than at the last push.

The next round starts from a compact summary, not from the replayed message
history: that history holds the old commit's whole diff and tool results,
which are stale evidence at the new commit and are paid for on every turn.

Why the merge base decides whether a delta is clean: a PR's own changes are
`merge_base..head`. While the merge base stands still, `old_head..new_head`
holds PR changes only. Merging the base branch into the PR moves it.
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
    Finding,
    ReviewState,
    StateError,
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
    cfg = run.cfg
    policy = cfg.escalation_policy
    parts = [
        run.system_prompt, cfg.skip_t0, cfg.t1_continuation, cfg.t1_model,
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
    if state.mode != "deep" or state.max_iterations < run.max_iterations:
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
    if state.base_sha != run.merge_base_sha:
        raise StateError("base-moved")
    if _prc.fetch_compare_status(run.repo, state.head_sha, run.head_sha) != "ahead":
        raise StateError("not-ancestor")
    delta = _prc.fetch_compare_diff(run.repo, state.head_sha, run.head_sha)
    if not delta.strip():
        raise StateError("no-changes")
    limit = max(
        cfg.incremental_delta_floor_chars,
        int(len(run.diff_raw) * cfg.incremental_max_delta_ratio),
    )
    if len(delta) > min(limit, cfg.diff_char_cap):
        raise StateError("delta-too-large")
    return state, delta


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
    base = run.incremental_base
    run.iter_log(
        f"agent_review scope pr_number={run.pr_number} scope={run.review_scope} "
        f"fallback_reason={run.fallback_reason or 'none'} round={run.review_round} "
        f"since={base.head_sha if base else 'none'} delta_chars={len(run.delta_raw)}"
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
    )


def _settle(run: ReviewRun, base: ReviewState) -> tuple[Finding, ...]:
    """Decide each carried finding, rewrite the body, raise the verdict.
    Returns the findings that stay open."""
    cfg = run.cfg
    delta = parse_delta(run.delta_raw)
    body, account = take_account(run.body_to_post)
    body, dropped = drop_unchanged_code_findings(body, delta)

    still_open: list[Finding] = []
    open_lines, resolved_lines = [], []
    for number, finding in enumerate(base.findings, 1):
        claims = account.get(number, [])
        resolved = bool(claims) and all(ok for ok, _ in claims)
        proven = finding.severity != "blocker" or any(
            proves_resolution(evidence, delta) for _, evidence in claims
        )
        if resolved and proven:
            resolved_lines.append(
                f"- {finding.severity.capitalize()}: {finding.text[:200]} "
                f"— {claims[0][1] or 'no detail given'}"
            )
            continue
        still_open.append(finding)
        marker = "🚨 **Blocker:**" if finding.severity == "blocker" else "⚠️ **Concern:**"
        why = (
            "" if any(not ok for ok, _ in claims)
            else " _(harness note: reported resolved, but without a matching quote from the new code.)_"
            if claims
            else " _(harness note: not addressed by this review, so still open.)_"
        )
        open_lines.append(f"- {marker} {finding.text}{why}")

    words = [w.lower() for w in cfg.verdict_words]
    # An unparsed verdict concludes `neutral`, the same as the middle entry.
    level = words.index(run.verdict) if run.verdict in words else 1
    floor = {"blocker": 2, "concern": 1}
    settled = max([level, *(floor[f.severity] for f in still_open)])

    first = _verdict_line_re(cfg.verdict_glyphs, cfg.verdict_words).match(body)
    rest = body.partition("\n")[2] if first else body
    parts = [
        f"{cfg.verdict_glyphs[settled]} {cfg.verdict_words[settled]}",
        f"_Incremental review (round {run.review_round}) of the changes since "
        f"{base.head_sha}. The verdict covers the whole PR._",
    ]
    if settled > level:
        parts.append(
            f"_(harness note: verdict raised from {cfg.verdict_words[level]} "
            "because earlier findings are still open.)_"
        )
    if open_lines:
        parts.append("**Still open from earlier reviews:**\n" + "\n".join(open_lines))
    if resolved_lines:
        parts.append("**Resolved since then:**\n" + "\n".join(resolved_lines))
    if dropped:
        parts.append(f"_({dropped} non-blocking finding(s) on unchanged code omitted.)_")
    if rest.strip():
        parts.append(rest.strip("\n"))
    run.body_to_post = "\n\n".join(parts)
    run.verdict = words[settled]
    run.iter_log(
        f"agent_review carried_findings pr_number={run.pr_number} "
        f"round={run.review_round} resolved={len(resolved_lines)} "
        f"open={len(still_open)} verdict_raised={str(settled > level).lower()}"
    )
    # New findings and prose only; the harness lines above are not the model's.
    run.review_summary = f"{base.summary} {summary_of(chr(10) + rest)}".strip()
    return (*still_open, *parse_findings(rest))


def apply_incremental_gate(run: ReviewRun) -> None:
    """Record this review's open findings; on an incremental one, settle the
    carried findings first. Runs after the CI and retraction gates, so
    neither can lower a verdict that a carried blocker holds up."""
    if not _enabled(run):
        return
    parsed = run.verdict is not None
    if run.incremental_base is not None:
        findings = _settle(run, run.incremental_base)
    else:
        findings = parse_findings(run.body_to_post)
        run.review_summary = summary_of(run.body_to_post)
    if not parsed:
        return
    blocked = run.verdict == run.cfg.verdict_words[2].lower()
    if blocked and all(f.severity != "blocker" for f in findings):
        # A red verdict with no recognisable blocker bullet still has to
        # block the next round, so carry the review text itself.
        prose = " ".join(run.body_to_post.partition("\n")[2].split())
        findings = (Finding("blocker", prose[:1_000] or "(no detail given)"), *findings)
    # Blockers first, so the count cap in `save_state` can only cut concerns.
    run.open_findings = tuple(
        sorted(dict.fromkeys(findings), key=lambda f: f.severity)
    )


def save_state(run: ReviewRun) -> None:
    """Remember this completed review. Soft-fails: the review is posted."""
    if run.open_findings is None or not run.head_sha or not run.merge_base_sha:
        return
    from cora import __version__

    try:
        blob = encode_state(
            ReviewState(
                repo=run.repo,
                pr_number=run.pr_number,
                head_sha=run.head_sha,
                base_sha=run.merge_base_sha,
                verdict=run.verdict or "",
                findings=run.open_findings[:100],
                round=run.review_round,
                mode=run.mode,
                max_iterations=run.max_iterations,
                model=run.model,
                fingerprint=_fingerprint(run),
                cora_version=__version__,
                summary=run.review_summary[:4_000],
            ),
            max_bytes=run.cfg.review_state_max_bytes,
        )
        if blob is None:
            print("::warning::review state is over the size cap, not saved")
            return
        _bounded(lambda: run.review_state.save(run.repo, run.pr_number, blob))
    except Exception as exc:  # noqa: BLE001
        print(f"::warning::review-state save failed: {type(exc).__name__}")
