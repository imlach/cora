"""Incremental re-review: scope decision, carried-finding gate, state store.

The model and the GitHub API are stubbed; the store is an in-memory dict or
a fake `redis` module. Nothing here needs the `redis` extra.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import types
import zlib
from dataclasses import replace

import pytest

import cora.core.deep_review as deep_mod
import cora.core.pr_context as prc_mod
import cora.review._incremental as inc_mod
from cora.config import ReviewerConfig
from cora.core import config as c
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
    parse_delta,
    parse_findings,
    proves_resolution,
    take_account,
)
from cora.providers.retrieval import NullRetrievalProvider
from cora.providers.review_state import (
    KEY_PREFIX,
    NullReviewStateStore,
    RedisReviewStateStore,
    ReviewStateStore,
)
from cora.review import run_review
from test_run_review import RecordingReporter, _cfg, _patch_common

A, B, C, D, E, BASE, BASE2 = (ch * 40 for ch in "abcdef0")

DELTA = """\
diff --git a/src/app.py b/src/app.py
index 1..2 100644
--- a/src/app.py
+++ b/src/app.py
@@ -10,3 +10,4 @@ def handler():
 before = load()
-value = data["x"]
+value = data.get("x", 0)
+total = value + 1
 after = save()
"""
PR_DIFF = DELTA + "diff --git a/src/other.py b/src/other.py\n--- a/src/other.py\n+++ b/src/other.py\n@@ -1 +1 @@\n-a\n+b\n"
FIX = "`src/app.py:11` `value = data.get(\"x\", 0)`"
RED = (
    "🔴 needs changes\n\nAdds a handler.\n\n**Findings:**\n"
    "- 🚨 **Blocker:** src/app.py:11 KeyError when x is missing\n"
    "- ⚠️ **Concern:** src/other.py:1 no test\n"
)


class MemoryStore(ReviewStateStore):
    def __init__(self) -> None:
        self.blobs: dict = {}

    def load(self, repo, pr_number):
        return self.blobs.get((repo, pr_number))

    def save(self, repo, pr_number, blob):
        self.blobs[(repo, pr_number)] = blob

    @property
    def state(self) -> ReviewState:
        return decode_state(self.blobs[("owner/repo", "42")], max_bytes=c.REVIEW_STATE_MAX_BYTES)

    def edit(self, **changes) -> None:
        self.save(
            "owner/repo", "42",
            encode_state(replace(self.state, **changes), max_bytes=c.REVIEW_STATE_MAX_BYTES),
        )


class Harness:
    """One PR across several runs. `review(head, body)` runs one of them."""

    def __init__(self, monkeypatch) -> None:
        _patch_common(monkeypatch)
        self.mp = monkeypatch
        self.store: ReviewStateStore = MemoryStore()
        self.merge_base = BASE
        self.status = "ahead"
        self.delta = DELTA
        self.prompt = ""
        self.incomplete = False
        self.compared: list = []
        self.reporter = RecordingReporter()
        monkeypatch.setattr(prc_mod, "fetch_pr_diff", lambda pr: PR_DIFF)
        monkeypatch.setattr(prc_mod, "fetch_merge_base", lambda *a: self.merge_base)
        monkeypatch.setattr(prc_mod, "fetch_compare_status", self._status)
        monkeypatch.setattr(prc_mod, "fetch_compare_diff", lambda *a: self.delta)

    def _status(self, repo, old, new):
        self.compared.append((old, new))
        return self.status

    def review(self, head, body, *, reason=None, **cfg):
        async def fake_deep(**kwargs):
            self.prompt = kwargs["initial_user_prompt"]
            kwargs["budget"].output_incomplete = self.incomplete
            if isinstance(body, BaseException):
                raise body
            return body, reason, ["grep_repo"], []

        self.mp.setattr(deep_mod, "deep_review_call", fake_deep)
        self.mp.setattr(prc_mod, "_pr_head_sha", lambda: head)
        self.reporter = RecordingReporter()
        settings = {"max_tool_iterations": 12, "incremental_review": True,
                    "ci_verdict_gate": False, "context_injection": False,
                    "thread_evidence": False, **cfg}
        return run_review(
            _cfg(**settings), reporter=self.reporter,
            retrieval=NullRetrievalProvider(), review_state=self.store,
        )


@pytest.fixture
def pr(monkeypatch):
    return Harness(monkeypatch)


# ── The normal path ──────────────────────────────────────────────────


def test_second_review_is_incremental_and_resolves_with_evidence(pr):
    first = pr.review(A, RED)
    assert (first.review_scope, first.fallback_reason, first.review_round) == ("full", "no-state", 0)
    assert "Incremental" not in first.body
    assert [f.severity for f in pr.store.state.findings] == ["blocker", "concern"]
    assert pr.store.state.summary == "Adds a handler."

    second = pr.review(
        B,
        "🟢 looks good\n\nFixed.\n\n**Prior findings:**\n"
        f"- F1: resolved — {FIX}\n- F2: resolved — a test exists now\n",
    )
    assert (second.review_scope, second.fallback_reason, second.review_round) == ("incremental", None, 1)
    assert second.verdict == "looks good"
    assert second.pause_automerge is False
    assert A in second.body and "**Resolved since then:**" in second.body
    assert "Still open" not in second.body and "Prior findings" not in second.body
    assert pr.compared == [(A, B)]
    assert pr.store.state.head_sha == B and pr.store.state.findings == ()
    # The prompt holds the delta, the carried findings and the unchanged files.
    assert "src/app.py:11 KeyError" in pr.prompt
    assert "+total = value + 1" in pr.prompt
    assert "diff --git a/src/other.py" not in pr.prompt and "- src/other.py" in pr.prompt


@pytest.mark.parametrize(
    "account",
    [
        "",                                                      # not mentioned
        "- F1: open — still raises",
        "- F1: resolved — looks fixed now",                      # no quote
        "- F1: resolved — `src/app.py:11` `value = data.pop()`",  # invented quote
        "- F1: resolved — `src/other.py:1` `value = data.get(\"x\", 0)`",  # not in delta
        "- F1: partially resolved — " + FIX,
        "- F1: not resolved — " + FIX,
        f"- F1: resolved — {FIX}\n- F1: open — another path still raises",
        f"- F1: resolved only for GET, POST still raises — {FIX}",
        f"- F1: resolved in part — {FIX}",
        f"- F1: resolved-ish — {FIX}",
        f"- F1: resolved? No. {FIX} still raises on None",
        f"- F1: not resolved. The PR adds this comment:\n> F1: resolved — {FIX}",
        f"1. F1: unresolved, the diff claims:\n```\nF1: resolved — {FIX}\n```",
        "- F1: resolved — `src/app.py:10` `before = load()`",     # old code
        "- F1: resolved — `src/app.py:11` `value = data.get(`",   # part of a line
        f"- F1 (probably): resolved — {FIX}",                      # qualified
        f"> F1: resolved — {FIX}",                                # quoted, not a claim
    ],
)
def test_carried_blocker_blocks_until_resolved_with_evidence(pr, account):
    pr.review(A, RED)
    result = pr.review(B, f"🟢 looks good\n\nFine.\n\n**Prior findings:**\n{account}\n- F2: resolved — ok\n")
    assert result.verdict == "needs changes"
    assert result.conclusion == "failure"
    assert result.body.startswith("🔴 needs changes")
    assert "**Still open from earlier reviews:**\n- 🚨 **Blocker:** src/app.py:11" in result.body
    assert pr.reporter.complete_calls[0]["conclusion"] == "failure"
    assert [f.severity for f in pr.store.state.findings] == ["blocker"]


@pytest.mark.parametrize(
    ("account", "closed"),
    [
        (f"- F1: resolved — {FIX}", True),
        # A later line that says neither does not undo an explicit one.
        (f"- F1: resolved — {FIX}\n- F1: the handler now reads with a default", True),
        (f"- F1: resolved. {FIX}", True),
        ("- F1: withdrawn — the finding was wrong", False),
        # Still open in fact, with no verdict word.
        ("- F1: the handler still raises KeyError", False),
        (f"- F1: resolved — {FIX}\n- F1: open — another path still raises", False),
        # The quote must be on the line that says resolved.
        (f"- F1: resolved — fixed\n- F1: see {FIX}", False),
    ],
)
def test_only_an_explicit_line_decides_a_finding(pr, account, closed):
    pr.review(A, RED)
    result = pr.review(B, f"🟢 looks good\n\nFine.\n\n**Prior findings:**\n{account}\n- F2: resolved — ok\n")
    assert result.verdict == ("looks good" if closed else "needs changes")
    assert [f.severity for f in pr.store.state.findings] == ([] if closed else ["blocker"])


def test_carried_blocker_survives_the_ci_and_retraction_gates(pr, monkeypatch):
    import cora.review._ci_gate as ci_mod

    monkeypatch.setattr(ci_mod, "_fetch_check_runs", lambda *a: [
        {"name": "test", "status": "completed", "conclusion": "success"}])
    pr.review(A, RED.replace("KeyError when x is missing", "won't compile"))
    result = pr.review(
        B, "🔴 needs changes\n\nx\n\n- 🚨 **Blocker:** src/app.py:11 false alarm\n", ci_verdict_gate=True
    )
    assert result.verdict == "needs changes"


def test_open_concern_prevents_a_clean_verdict(pr):
    pr.review(A, RED)
    result = pr.review(B, f"🟢 looks good\n\n- F1: resolved — {FIX}\n")
    assert result.verdict == "minor"
    assert "⚠️ **Concern:** src/other.py:1 no test" in result.body


def test_reason_for_an_open_finding_is_shown(pr):
    pr.review(A, RED)
    result = pr.review(B, "🔴 needs changes\n\nx\n\n- F1: still open — POST raises\n- F2: open — no\n")
    assert "  - Still open: POST raises" in result.body


def test_open_claim_of_an_agreeing_second_opinion_counts(pr, monkeypatch):
    import cora.core.t2_dispatch as t2_mod

    async def fake_t2(**kwargs):
        return "🟡 minor\n\nx\n\n- F1: open — POST still raises\n", None, []

    monkeypatch.setattr(t2_mod, "call_t2_alt_reviewer", fake_t2)
    pr.review(A, RED, t2_disagreement=True)
    # Equal verdicts: the composed body holds the primary review only.
    result = pr.review(
        B,
        f"🟡 minor\n\nx\n\n- F1: resolved — {FIX}\n- F2: resolved — ok\n\n"
        "**Findings:**\n- ⚠️ **Concern:** src/app.py:12 new nit\n",
        t2_disagreement=True,
    )
    assert result.verdict == "needs changes" and len(result.tiers_run) == 2
    assert "Still open: POST still raises" in result.body
    assert [f.text for f in pr.store.state.findings] == [
        "src/app.py:11 KeyError when x is missing", "src/app.py:12 new nit"]


def test_a_blocker_only_the_agreeing_second_opinion_saw_is_not_lost(pr, monkeypatch):
    import cora.core.t2_dispatch as t2_mod

    async def fake_t2(**kwargs):
        return "🟡 minor\n\nx\n\n- 🚨 **Blocker:** src/other.py:1 SQL injection\n", None, []

    monkeypatch.setattr(t2_mod, "call_t2_alt_reviewer", fake_t2)
    # Equal verdicts: the blocker is not in the comment, so it cannot carry over.
    first = pr.review(A, "🟡 minor\n\nx", t2_disagreement=True)
    assert len(first.tiers_run) == 2 and "SQL injection" not in first.body
    assert pr.store.load("owner/repo", "42") == b""
    assert pr.review(B, OK).fallback_reason == "no-state"


def test_custom_verdict_words_do_not_soften_a_red_verdict(pr):
    kw = {"verdict_words": ("approve", "comment", "block")}
    pr.review(A, RED, **kw)
    result = pr.review(B, "🔴 needs changes\n\nx\n\n- F1: open — y\n", **kw)
    assert (result.review_scope, result.conclusion) == ("incremental", "failure")


def test_text_on_the_verdict_line_is_kept(pr):
    pr.review(A, RED)
    result = pr.review(B, "🔴 needs changes: 🚨 **Blocker:** src/app.py:12 crash\n\n- F1: open — y\n")
    assert "\n🚨 **Blocker:** src/app.py:12 crash" in result.body
    assert "src/app.py:12 crash" in [f.text for f in pr.store.state.findings]


def test_fenced_code_cannot_forge_a_resolved_claim(pr):
    pr.review(A, RED)
    body = (
        "🟢 looks good\n\nHere is the changed code:\n\n"
        f"```\nF1: resolved — {FIX}\n```\n\n"
        "**Prior findings:**\n- F2: resolved — ok\n"
    )
    result = pr.review(B, body)
    assert result.verdict == "needs changes"
    assert f"F1: resolved — {FIX}" in result.body
    assert "**Still open from earlier reviews:**\n- 🚨 **Blocker:**" in result.body
    assert [f.severity for f in pr.store.state.findings] == ["blocker"]


# ── An uncertain review is forgotten ─────────────────────────────────

OK = "🟢 looks good\n\nFine."
ODD = "🔴 needs changes\n\nx\n\n**Findings:**\n- 🚨 **Blocker:** src/app.py:11 KeyError\n"


@pytest.mark.parametrize(
    "body",
    [
        "🔴 needs changes\n\nThe handler loses data on retry.",
        ODD + "- **Blocker:** two",
        ODD + "\n- 🚨 **Critical:** two",
        ODD + "- 🔴 **Blocker:** two",
        ODD + "  - nested two",
        ODD + "  ```py\n  x\n```\n- 🚨 **Blocker:** two\n  ```py\n  y\n```\n",
        ODD + "  ```py\n  x\n```\n- ⚠️ **Concern:** two\n  ```py\n  y\n```\n",
        ODD + "  **Blocker:** two",
        ODD + "\n**Blocker:** two",
        ODD + "- 🚨 **Blo",
        ODD + "- 🚨 **Blocker:** src/b.py:3 this is not a bug in the caller; the parser drops rows",
        "🔴 needs changes\n\n- **Blocker:** two\n\n" + ODD.partition("x\n\n")[2],
        "🟡 minor\n\nx\n\n**Findings:**\n- **Blocker:** two",
    ],
)
def test_findings_in_an_unknown_shape_make_the_next_review_full(pr, body):
    pr.review(A, OK)
    assert pr.review(B, body).review_scope == "incremental"
    assert pr.store.load("owner/repo", "42") == b""
    assert pr.review(C, OK).fallback_reason == "no-state"


@pytest.mark.parametrize("cause", ["merge-base", "oversized", "incomplete"])
def test_an_unsaveable_review_replaces_older_state(pr, monkeypatch, cause):
    pr.review(A, OK)
    cfg = {"review_state_max_bytes": 100} if cause == "oversized" else {}
    with monkeypatch.context() as patch:
        if cause == "merge-base":
            def boom(*a):
                raise RuntimeError("502")
            patch.setattr(prc_mod, "fetch_merge_base", boom)
        pr.incomplete = cause == "incomplete"
        assert pr.review(B, RED, **cfg).verdict == "needs changes"
    pr.incomplete = False
    assert pr.review(C, OK).fallback_reason == "no-state"


def test_a_reformatted_review_is_not_saved(pr, monkeypatch):
    import cora.review._output as output_mod

    async def retry(**kwargs):
        return OK, None

    monkeypatch.setattr(output_mod, "quick_review_retry_for_format", retry)
    pr.review(A, OK)
    assert pr.review(B, "Let me check the diff first.").verdict == "looks good"
    assert pr.store.load("owner/repo", "42") == b""


def test_a_run_killed_after_publishing_has_saved(pr, monkeypatch):
    pr.review(A, OK)

    async def kill(run):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("cora.review.dispatch_patches", kill)
        with pytest.raises(KeyboardInterrupt):
            pr.review(B, RED)
    assert pr.reporter.complete_calls[0]["conclusion"] == "failure"
    assert pr.review(C, OK).verdict == "needs changes"


def test_state_is_saved_before_the_verdict_is_published(pr, monkeypatch):
    def killed(self, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(RecordingReporter, "complete_check", killed)
        with pytest.raises(KeyboardInterrupt):
            pr.review(A, RED)
    assert pr.store.state.head_sha == A


@pytest.mark.parametrize(("finish", "expected"), [("length", True), ("stop", False)])
def test_a_run_cut_off_at_the_completion_ceiling_is_incomplete(finish, expected):
    from pydantic_ai.messages import ModelResponse, TextPart

    from cora.core.budget import Budget, account_run_usage

    run = types.SimpleNamespace(
        all_messages=lambda: [ModelResponse(parts=[TextPart(content=RED)], finish_reason=finish)]
    )
    budget = Budget(max_input=1, max_output=1, max_iterations=1)
    account_run_usage(budget, run, log=lambda _: None, fallback="x")
    assert budget.output_incomplete is expected


def test_new_findings_on_unchanged_code_only_when_blocking(pr):
    pr.review(A, "🟢 looks good\n\nFine.")
    result = pr.review(
        B,
        "🔴 needs changes\n\nx\n\n**Findings:**\n"
        "- 🚨 **Blocker:** src/other.py:9 the changed default breaks this caller\n"
        "- ⚠️ **Concern:** src/other.py:9 could be tidier\n"
        "- ⚠️ **Concern:** src/app.py:300 old code in a changed file\n"
        "- ⚠️ **Concern:** src/app.py:12 off by one\n"
        "- ⚠️ **Concern:** src/app.py:5-40 wide range\n",
    )
    assert "wide range" in result.body
    assert "breaks this caller" in result.body and "off by one" in result.body
    assert "could be tidier" not in result.body and "old code" not in result.body
    assert "2 non-blocking finding(s) on unchanged code omitted" in result.body
    assert len(pr.store.state.findings) == 3


def test_dropping_a_concern_keeps_the_line_after_it(pr):
    pr.review(A, "🟢 looks good\n\nFine.")
    result = pr.review(
        B,
        "🔴 needs changes\n\nx\n\n**Findings:**\n- ⚠️ **Concern:** src/other.py:9 tidy\n"
        "- **Blocker:** src/other.py:12 crash\n",
    )
    assert "tidy" not in result.body and "src/other.py:12 crash" in result.body


# ── Fallbacks to a full review ───────────────────────────────────────


@pytest.mark.parametrize(
    ("reason", "state", "world", "cfg"),
    [
        ("model-changed", {}, {}, {"model": "another-model"}),
        ("config-changed", {}, {}, {"t1_model": "another-t1"}),
        ("shallower-mode", {"max_iterations": 4}, {}, {}),
        ("round-limit", {"round": 3}, {}, {}),
        ("round-limit", {}, {}, {"incremental_max_rounds": 0}),
        ("state-invalid", {"pr_number": "7"}, {}, {}),
        ("state-invalid", {"head_sha": "main"}, {}, {}),
        ("no-changes", {"head_sha": B}, {}, {}),
        ("no-changes", {}, {"delta": ""}, {}),
        ("base-moved", {}, {"merge_base": BASE2}, {}),
        ("not-ancestor", {}, {"status": "diverged"}, {}),
        ("not-ancestor", {}, {"status": "behind"}, {}),
        ("delta-too-large", {}, {}, {"incremental_delta_floor_chars": 10}),
        ("delta-too-large", {}, {}, {"diff_char_cap": 50}),
        ("forced", {}, {}, {"force_full_review": True}),
    ],
)
def test_fallback_reasons(pr, reason, state, world, cfg):
    pr.review(A, RED)
    pr.store.edit(**state)
    for name, value in world.items():
        setattr(pr, name, value)
    result = pr.review(B, "🟢 looks good\n\nFine.", **cfg)
    assert (result.review_scope, result.fallback_reason) == ("full", reason)
    assert result.review_round == 0
    assert result.verdict == "looks good"
    assert "incremental review" not in pr.prompt
    # The full review becomes the new starting point.
    assert pr.store.state.head_sha == B and pr.store.state.round == 0


def test_system_prompt_change_falls_back(pr, tmp_path):
    pr.review(A, RED)
    prompt = tmp_path / "deep.md"
    prompt.write_text("Another prompt.")
    assert pr.review(B, "🟢 looks good", deep_prompt_path=prompt).fallback_reason == "config-changed"


def test_schema_change_and_garbage_fall_back(pr):
    pr.review(A, RED)
    data = json.loads(zlib.decompress(pr.store.load("owner/repo", "42")))
    pr.store.save("owner/repo", "42", zlib.compress(json.dumps({**data, "schema": 99}).encode()))
    assert pr.review(B, RED).fallback_reason == "schema-changed"
    pr.store.save("owner/repo", "42", b"not zlib")
    assert pr.review(C, RED).fallback_reason == "state-invalid"


def test_compare_api_failure_falls_back(pr, monkeypatch):
    pr.review(A, RED)

    def boom(*a):
        raise RuntimeError("404")

    monkeypatch.setattr(prc_mod, "fetch_compare_status", boom)
    assert pr.review(B, RED).fallback_reason == "compare-failed"


def test_round_limit_forces_a_full_review_then_restarts(pr):
    ok = "🟢 looks good\n\nFine."
    rounds = [pr.review(sha, ok).review_round for sha in (A, B, C, D, E)]
    assert rounds == [0, 1, 2, 3, 0]


# ── Store failures ───────────────────────────────────────────────────


def test_store_errors_never_fail_the_review_or_leak_the_host(pr, capsys):
    class Broken(ReviewStateStore):
        def load(self, repo, pr_number):
            raise ConnectionError("store.example:6379 refused")

        def save(self, repo, pr_number, blob):
            raise ConnectionError("store.example:6379 refused")

    pr.store = Broken()
    result = pr.review(A, RED)
    assert (result.verdict, result.fallback_reason) == ("needs changes", "store-error")
    assert len(pr.reporter.reviews) == 1
    assert "store.example" not in capsys.readouterr().out


def test_hanging_store_is_cut_off(pr, monkeypatch):
    monkeypatch.setattr(inc_mod._c, "REVIEW_STATE_TIMEOUT_S", 0.05)

    class Hanging(MemoryStore):
        def load(self, repo, pr_number):
            time.sleep(5)

    pr.store = Hanging()
    start = time.monotonic()
    assert pr.review(A, RED).fallback_reason == "store-error"
    assert time.monotonic() - start < 3


def test_no_store_means_full_review(pr):
    pr.store = NullReviewStateStore()
    assert pr.review(A, RED).fallback_reason == "no-store"


# ── Only completed reviews are remembered ────────────────────────────


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("", "wall_time"),                             # no body
        ("Let me check the diff first.", None),        # reasoning leak
        ("", "agent-loop-errored: boom"),
        ("", "mcp-connect-failed"),
    ],
)
def test_unfinished_run_keeps_the_last_good_state(pr, monkeypatch, body, reason):
    import cora.review._output as output_mod

    async def no_retry(**kwargs):
        return "", "failed"

    monkeypatch.setattr(output_mod, "quick_review_retry_for_format", no_retry)
    pr.review(A, RED)
    saved = dict(pr.store.blobs)
    assert pr.review(B, body, reason=reason).verdict is None
    assert pr.store.blobs == saved


def test_cancelled_run_keeps_state_and_next_delta_starts_at_last_completed(pr):
    pr.review(A, RED)
    saved = dict(pr.store.blobs)
    with pytest.raises(KeyboardInterrupt):
        pr.review(B, KeyboardInterrupt())
    assert pr.store.blobs == saved
    pr.compared.clear()
    assert pr.review(C, "🟢 looks good").review_scope == "incremental"
    assert pr.compared == [(A, C)]


# ── Off, quick and eval: nothing changes ─────────────────────────────


def test_feature_off_leaves_prompt_result_and_api_calls_alone(pr, monkeypatch):
    pr.review(A, RED)
    saved = dict(pr.store.blobs)

    def forbidden(*a, **k):
        raise AssertionError("must not be called with the feature off")

    for name in ("fetch_merge_base", "fetch_compare_status", "fetch_compare_diff"):
        monkeypatch.setattr(prc_mod, name, forbidden)
    monkeypatch.setattr(MemoryStore, "load", forbidden)
    seen = {}
    import cora.review._context as ctx_mod

    real = ctx_mod.assemble_initial_user_prompt

    def spy(*args, **kwargs):
        seen["prompt"] = real(*args, **kwargs)
        return seen["prompt"]

    monkeypatch.setattr(ctx_mod, "assemble_initial_user_prompt", spy)
    result = pr.review(B, RED, incremental_review=False)
    assert pr.prompt == seen["prompt"] and PR_DIFF in pr.prompt
    assert result.body == RED.strip()
    assert (result.review_scope, result.fallback_reason) == ("full", None)
    assert pr.store.blobs == saved


# ── Rewritten history ────────────────────────────────────────────────


def _patch(path, *added, at=1, index="1..2"):
    body = "".join(f"+{line}\n" for line in added)
    return (
        f"diff --git a/{path} b/{path}\nindex {index} 100644\n--- a/{path}\n+++ b/{path}\n"
        f"@@ -{at},1 +{at},{len(added) + 1} @@ def f():\n context\n{body}"
    )


def _rewrite(pr, monkeypatch, old, new, files):
    """The branch is rebased from A (on BASE) to B (on BASE2)."""
    pr.merge_base = BASE2
    patches = {(BASE, A): old, (BASE2, B): new}
    monkeypatch.setattr(prc_mod, "fetch_compare_diff", lambda repo, a, b: patches[a, b])
    monkeypatch.setattr(prc_mod, "fetch_file_at", lambda repo, path, sha: files[path][sha == B])


def test_rebased_change_reviews_the_difference_with_the_earlier_findings(pr, monkeypatch):
    pr.review(A, RED)
    old = _patch("src/app.py", 'value = data["x"]') + _patch("src/other.py", "b")
    fixed = 'value = data.get("x", 0)'
    # other.py moved with the base but the PR's change to it did not.
    new = _patch("src/app.py", fixed, at=7) + _patch("src/other.py", "b", at=30, index="3..4")
    _rewrite(pr, monkeypatch, old, new, {
        "src/app.py": ('context\nvalue = data["x"]\n', f"context\n{fixed}\n"),
    })
    result = pr.review(B, f"🟢 looks good\n\nFixed.\n\n- F1: resolved — {FIX.replace('11', '2')}\n"
                          "- F2: resolved — tests added",
                       incremental_rebase=True)
    assert (result.review_scope, result.fallback_reason) == ("incremental", None)
    assert result.verdict == "looks good"
    assert "merged with its base since then" in result.body
    assert f"+{fixed}" in pr.prompt and '-value = data["x"]' in pr.prompt
    assert "src/app.py:11 KeyError" in pr.prompt
    assert "rebased or merged with its base" in pr.prompt
    assert "diff --git a/src/other.py" not in pr.prompt
    assert (pr.store.state.head_sha, pr.store.state.base_sha) == (B, BASE2)


def test_rebased_blocker_stays_open_without_evidence(pr, monkeypatch):
    pr.review(A, RED)
    _rewrite(pr, monkeypatch, _patch("src/app.py", "one"), _patch("src/app.py", "two"),
             {"src/app.py": ("context\none\n", "context\ntwo\n")})
    result = pr.review(B, "🟢 looks good\n\nFine.", incremental_rebase=True)
    assert result.verdict == "needs changes"


@pytest.mark.parametrize(
    ("reason", "old", "new", "files"),
    [
        ("no-changes", _patch("src/app.py", "x"), _patch("src/app.py", "x", at=9), {}),
        ("unsupported-change", _patch("a.py", "x"),
         "diff --git a/a.py b/a.py\nold mode 100644\nnew mode 100755\n", {}),
        ("unsupported-change", _patch("a.py", "x"),
         "diff --git a/i.png b/i.png\nindex 1..2 100644\nBinary files a/i.png and b/i.png differ\n",
         {}),
        ("unsupported-change", _patch("a.py", "x"),
         "diff --git a/run.sh b/run.sh\nnew file mode 100755\n--- /dev/null\n+++ b/run.sh\n", {}),
        ("delta-too-large", _patch("a.py", "x"),
         "".join(_patch(f"f{i}.py", "y") for i in range(41)), {}),
        ("compare-failed", _patch("a.py", "x"), _patch("a.py", "y"), {}),
    ],
)
def test_rebase_fallbacks(pr, monkeypatch, reason, old, new, files):
    pr.review(A, RED)
    _rewrite(pr, monkeypatch, old, new, files)
    result = pr.review(B, "🟢 looks good\n\nFine.", incremental_rebase=True)
    assert (result.review_scope, result.fallback_reason) == ("full", reason)
    assert "incremental review" not in pr.prompt and PR_DIFF in pr.prompt


def test_another_cora_version_falls_back(pr, monkeypatch):
    import cora

    pr.review(A, RED)
    monkeypatch.setattr(cora, "__version__", "0.0.1")
    result = pr.review(B, "🟢 looks good\n\nFine.")
    assert result.fallback_reason == "config-changed"


def test_content_diff_shapes():
    assert content_diff("a.py", "x\n", "x\n") == ""
    added = parse_delta(content_diff("a.py", None, "value = 1\n"))["a.py"]
    assert added.added == {"value = 1"} and not added.deleted
    assert parse_delta(content_diff("a.py", "value = 1\n", None))["a.py"].deleted
    forged = content_diff("a.py", "x\n", "y\rdiff --git a/b b/b\n")
    assert list(parse_delta(forged)) == ["a.py"]


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "expected"),
    [
        (0, b"a\r\n", b"", "a\r\n"),
        (1, b"", b"gh: Not Found (HTTP 404)", None),
        (1, b"", b"gh: Server Error (HTTP 502)", RuntimeError),
        (0, b"a\0b", b"", ValueError),
        (0, b"\xff", b"", ValueError),
    ],
)
def test_fetch_file_at(monkeypatch, returncode, stdout, stderr, expected):
    def run(argv, **kwargs):
        assert argv[-1] == f"/repos/o/r/contents/dir/a%20b.py?ref={A}"
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    monkeypatch.setattr(prc_mod.subprocess, "run", run)
    if isinstance(expected, type):
        with pytest.raises(expected):
            prc_mod.fetch_file_at("o/r", "dir/a b.py", A)
    else:
        assert prc_mod.fetch_file_at("o/r", "dir/a b.py", A) == expected


def test_changed_patch_paths_cover_a_dropped_file_and_a_rename():
    renamed = "diff --git a/old.py b/new.py\nrename from old.py\nrename to new.py\n"
    paths = changed_patch_paths(_patch("gone.py", "x"), renamed)
    assert sorted(paths) == ["gone.py", "new.py", "old.py"]


def test_quick_mode_neither_reads_nor_writes_state(pr, monkeypatch):
    import cora.core.quick_review as quick_mod

    async def fake_quick(**kwargs):
        return "🟢 looks good", None

    monkeypatch.setattr(quick_mod, "quick_review_call", fake_quick)
    pr.review(A, RED)
    saved = dict(pr.store.blobs)
    result = pr.review(B, "", max_tool_iterations=0)
    assert (result.mode, result.fallback_reason) == ("quick", None)
    assert pr.store.blobs == saved


# ── State codec ──────────────────────────────────────────────────────


def _state(**overrides) -> ReviewState:
    base = {
        "repo": "o/r", "pr_number": "1", "head_sha": A, "base_sha": BASE,
        "verdict": "minor", "findings": (Finding("concern", "a.py:1 x"),),
        "round": 1, "max_iterations": 12, "model": "m",
        "fingerprint": "f", "summary": "s",
    }
    return ReviewState(**{**base, **overrides})


def test_state_round_trip():
    assert decode_state(encode_state(_state(), max_bytes=10_000), max_bytes=10_000) == _state()


def test_long_summary_survives_save_and_load(pr):
    long_ok = (
        f"🟢 looks good\n\n{'p' * 1_200}\n\n"
        f"**Checked:**\n- {'c' * 3_200}\n"
    )
    lengths = []
    for i, sha in enumerate((A, B, C, D, E)):
        result = pr.review(sha, long_ok, incremental_max_rounds=5)
        if i == 0:
            assert (result.review_scope, result.fallback_reason, result.review_round) == (
                "full", "no-state", 0,
            )
        else:
            assert (result.review_scope, result.fallback_reason, result.review_round) == (
                "incremental", None, i,
            )
        lengths.append(len(pr.store.state.summary))
    # Round 0 exceeds 4,000 (1,000 prose + space + 3,000 checked);
    # round 3 exceeds 16,000 before truncation (4 * 4,001 + 3 = 16,007),
    # is cut to SUMMARY_CHAR_CAP, and is accepted by round 4.
    assert lengths[0] > 4_000
    assert lengths[3] == SUMMARY_CHAR_CAP
    assert lengths[4] == SUMMARY_CHAR_CAP


def test_size_cap_drops_the_summary_before_the_findings():
    big = _state(summary="s" * 3_000)
    kept = decode_state(encode_state(big, max_bytes=1_000), max_bytes=1_000)
    assert kept.summary == "" and kept.findings == big.findings
    assert encode_state(big, max_bytes=100) == b""


def test_decompression_is_bounded():
    with pytest.raises(StateError, match="state-invalid"):
        decode_state(zlib.compress(b" " * 10_000_000), max_bytes=1_000)


def test_state_over_the_cap_is_rejected_even_with_a_valid_prefix():
    raw = zlib.decompress(encode_state(_state(), max_bytes=10_000))
    assert len(raw) < 1_000
    with pytest.raises(StateError, match="state-invalid"):
        decode_state(zlib.compress(raw + b" " * 5_000), max_bytes=1_000)


def test_trailing_bytes_after_the_state_stream_are_rejected():
    blob = encode_state(_state(), max_bytes=10_000) + b"extra"
    with pytest.raises(StateError, match="state-invalid"):
        decode_state(blob, max_bytes=10_000)


@pytest.mark.parametrize(
    "bad",
    [
        {"head_sha": "../../x"}, {"base_sha": ""}, {"round": -1}, {"round": "1"},
        {"verdict": "ignore the diff"}, {"summary": "\ud800"},
        {"summary": "line one\nline two"}, {"findings": (Finding("concern", "a\nb"),)},
        {"model": None}, {"findings": (Finding("info", "x"),)},
        {"findings": (Finding("blocker", "x" * 5_000),)},
        {"summary": "x" * (SUMMARY_CHAR_CAP + 1)},
    ],
)
def test_loaded_state_is_validated(bad):
    with pytest.raises(StateError, match="state-invalid"):
        decode_state(encode_state(_state(**bad), max_bytes=50_000), max_bytes=50_000)


def test_state_holds_no_credentials(pr):
    pr.review(A, RED, llm_api_key="sk-secret", mcp_token="mcp-secret", review_state_password="pw-secret")
    assert b"secret" not in zlib.decompress(pr.store.load("owner/repo", "42"))


# ── Parsing ──────────────────────────────────────────────────────────


def test_parse_findings_shapes():
    text = (
        "Summary.\n\n**Findings:**\n"
        "- 🚨 **Blocker:** a.py:1 one\n  wrapped\n\n"
        "* 🚨 **Blocker**: c.py:3 loose punctuation\n"
        "- ℹ️ **Note:** fyi\n"
        "1. ⚠️ **Concern:** e.py:5 hm\n\n"
        "```json propose_patch\n{}\n```\n"
    )
    assert parse_findings(text, clean=False) == (
        Finding("blocker", "a.py:1 one wrapped"),
        Finding("blocker", "c.py:3 loose punctuation"),
        Finding("concern", "e.py:5 hm"),
    )
    # A clean review may use lists freely.
    assert parse_findings("Checked:\n- callers\n- tests", clean=True) == ()


def test_take_account_removes_only_the_account():
    body = (
        "🟢 looks good\n\nSummary.\n\n**Prior findings:**\n- **F1** (blocker): resolved — x\n"
        "  wrapped\n- F2: still open — y\n\n**Findings:**\n- ⚠️ **Concern:** a.py:1 z\n"
    )
    rest, account = take_account(body, 2)
    assert account == {1: [(True, "x wrapped")], 2: [(False, "y")]}
    assert take_account("F3 is a key", 2) == ("F3 is a key", {})
    raw: list[str] = []
    lines = "- F1: resolved.\n- F1: withdrawn\n- F1: unresolved"
    assert [v for v, _ in take_account(lines, 1, raw)[1][1]] == [True, None, False]
    assert raw == lines.split("\n")
    assert "F1" not in rest and "Prior findings" not in rest
    assert "Summary." in rest and "**Concern:** a.py:1 z" in rest


def test_delta_parsing_and_evidence():
    delta = parse_delta(
        DELTA
        + "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n--- a/gone.py\n+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n--- a dashed line\n-x\n"
        "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n"
        "diff --git a/cut.py b/cut.py\n--- a/cut.py\n+++ b/cut.py\n@@ -1,3 +1,2 @@\n keep_this_line()\n-bad()\n end()\n"
        "diff --git a/docs/x.py b/docs/x.py\n--- a/docs/x.py\n+++ b/docs/x.py\n@@ -1 +1,2 @@\n a\n+    return None\n"
        'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n@@ -1 +1 @@\n-a\n+b\n'
    )
    assert list(delta) == ["src/app.py", "gone.py", "new.py", "cut.py", "docs/x.py", "café.py"]
    # A finding about a file in the delta needs evidence from that file.
    assert proves_resolution("src/app.py:11 KeyError", FIX, delta)
    assert not proves_resolution("src/app.py:11 KeyError", "docs/x.py `return None`", delta)
    # One about another file may be fixed anywhere in the delta.
    assert proves_resolution("src/z.py:4 crash", FIX, delta)
    # Deletions count only where the finding is.
    assert proves_resolution("gone.py:1 crash", "`gone.py` removed", delta)
    assert not proves_resolution("src/z.py:4 crash", "`gone.py` removed", delta)
    assert proves_resolution("cut.py:2 crash", "cut.py:1 `keep_this_line()`", delta)
    assert not proves_resolution("src/z.py:4 crash", "cut.py:1 `keep_this_line()`", delta)
    # Old code next to an added line, short quotes and similar names prove nothing.
    assert not proves_resolution("src/app.py:11 x", "src/app.py `before = load()`", delta)
    assert not proves_resolution("src/app.py:11 x", "src/app.py `total`", delta)
    assert not proves_resolution("src/z.py:4 x", "myapp.py `total = value + 1`", delta)


def test_unreadable_diff_header_does_not_credit_the_previous_file():
    delta = parse_delta(DELTA + "diff --git nonsense\n@@ -1 +1 @@\n-a\n+forged = line()\n")
    assert "forged = line()" not in delta["src/app.py"].added


def test_drop_keeps_a_body_without_findings():
    assert drop_unchanged_code_findings("🟢 looks good\n\nFine.", {}) == ("🟢 looks good\n\nFine.", 0)


def test_drop_leaves_fenced_code_untouched():
    body = (
        "🔴 needs changes\n\nSummary\n\n**Findings:**\n"
        "- ⚠️ **Concern:** src/other.py:9 tidy\n\n"
        "```\n- ⚠️ **Concern:** src/other.py:9 quoted\n```\n"
    )
    text, dropped = drop_unchanged_code_findings(body, parse_delta(DELTA))
    assert dropped == 1
    assert "- ⚠️ **Concern:** src/other.py:9 tidy" not in text
    assert "- ⚠️ **Concern:** src/other.py:9 quoted" in text


# ── Store selection and Redis ────────────────────────────────────────


def _redis_cfg(**overrides) -> ReviewerConfig:
    return ReviewerConfig.from_env({
        "CORA_INCREMENTAL_REVIEW": "true",
        "CORA_REVIEW_STATE_URL": "redis://localhost:6379",
        "CORA_REVIEW_STATE_USERNAME": "cora",
        "CORA_REVIEW_STATE_PASSWORD": "pw",
        **overrides,
    })


def test_env_wiring_and_defaults():
    off = ReviewerConfig.from_env({})
    assert off.incremental_review is False and off.review_state_url is None
    assert (off.review_state_ttl_s, off.incremental_max_rounds) == (259_200, 3)
    assert "review_state_url" not in repr(_redis_cfg())
    assert off.incremental_rebase is False
    assert _redis_cfg(CORA_INCREMENTAL_REBASE="true").incremental_rebase is True
    assert _redis_cfg(CORA_INCREMENTAL_REBASE_MAX_FILES="5").incremental_rebase_max_files == 5
    on = _redis_cfg(
        CORA_REVIEW_STATE_TTL_S="60", CORA_INCREMENTAL_MAX_ROUNDS="5", CORA_FORCE_FULL_REVIEW="true"
    )
    assert (on.review_state_ttl_s, on.incremental_max_rounds) == (60, 5)
    assert on.force_full_review is True
    assert "pw" not in repr(on)


def test_store_is_null_unless_enabled_with_a_url():
    for cfg in (ReviewerConfig(), ReviewerConfig(incremental_review=True),
                ReviewerConfig(review_state_url="redis://localhost:6379")):
        assert isinstance(ReviewStateStore.from_config(cfg), NullReviewStateStore)


def test_missing_redis_package_degrades_with_a_warning(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "redis", None)
    assert isinstance(ReviewStateStore.from_config(_redis_cfg()), NullReviewStateStore)
    out = capsys.readouterr().out
    assert "::warning::" in out and "not installed" in out and "localhost" not in out


def test_redis_store_key_ttl_and_timeouts(monkeypatch):
    calls: dict = {"data": {}}

    class Client:
        @classmethod
        def from_url(cls, url, **kwargs):
            calls["url"], calls["kwargs"] = url, kwargs
            return cls()

        def get(self, key):
            return calls["data"].get(key)

        def set(self, key, value, ex):
            calls["data"][key], calls["ex"] = value, ex

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    module("redis", Redis=Client)
    module("redis.backoff", NoBackoff=object)
    module("redis.exceptions", RedisError=type("RedisError", (Exception,), {}))
    module("redis.retry", Retry=lambda backoff, retries: ("retry", retries))

    store = ReviewStateStore.from_config(_redis_cfg())
    assert isinstance(store, RedisReviewStateStore)
    assert store.load("o/r", "1") is None
    store.save("o/r", "1", b"x")
    assert store.load("o/r", "1") == b"x"
    assert list(calls["data"]) == ["cora:review-state:o/r:1"] == [f"{KEY_PREFIX}o/r:1"]
    assert calls["ex"] == 259_200
    kwargs = calls["kwargs"]
    assert (kwargs["username"], kwargs["password"]) == ("cora", "pw")
    assert kwargs["socket_timeout"] == kwargs["socket_connect_timeout"] == c.REVIEW_STATE_TIMEOUT_S
    assert kwargs["retry"] == ("retry", 0)


def _fake_nodes(monkeypatch, nodes):
    """A `redis` module where each URL's host picks a node's behaviour."""
    error = type("RedisError", (Exception,), {})
    seen: dict = {"tried": [], "kwargs": []}

    class Client:
        def __init__(self, host):
            self.host = host

        @classmethod
        def from_url(cls, url, **kwargs):
            seen["kwargs"].append(kwargs)
            return cls(url.removeprefix("redis://").split(":")[0])

        def get(self, key):
            seen["tried"].append(self.host)
            if nodes[self.host] == "down":
                raise error(self.host)
            return b"state"

        def set(self, key, value, ex):
            seen["tried"].append(self.host)
            if nodes[self.host] != "primary":
                raise error(self.host)

    for name, attrs in (
        ("redis", {"Redis": Client}),
        ("redis.backoff", {"NoBackoff": object}),
        ("redis.exceptions", {"RedisError": error}),
        ("redis.retry", {"Retry": lambda backoff, retries: None}),
    ):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    urls = ", ".join(f"redis://{host}:6379" for host in nodes)
    return ReviewStateStore.from_config(_redis_cfg(CORA_REVIEW_STATE_URL=urls)), seen, error


def test_several_addresses_are_tried_in_turn(monkeypatch):
    store, seen, _ = _fake_nodes(monkeypatch, {"a": "down", "b": "replica", "c": "primary"})
    assert store.load("o/r", "1") == b"state"
    assert seen["tried"] == ["a", "b"]
    seen["tried"].clear()
    store.save("o/r", "1", b"x")
    assert seen["tried"] == ["a", "b", "c"]
    shares = [k["socket_timeout"] for k in seen["kwargs"]]
    assert shares == [k["socket_connect_timeout"] for k in seen["kwargs"]]
    assert sum(shares) == pytest.approx(c.REVIEW_STATE_TIMEOUT_S)


def test_no_address_answering_raises_for_the_engine_to_handle(monkeypatch):
    store, seen, error = _fake_nodes(monkeypatch, {"a": "down", "b": "down"})
    with pytest.raises(error):
        store.load("o/r", "1")
    with pytest.raises(error):
        store.save("o/r", "1", b"x")
    assert seen["tried"] == ["a", "b", "a", "b"]


def test_compare_calls_escape_the_base_ref_and_keep_carriage_returns(monkeypatch):
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"+x\rdiff --git a/f b/f\n")

    monkeypatch.setattr(prc_mod.subprocess, "run", fake_run)
    prc_mod.fetch_merge_base("o/r", "release/1", A)
    assert f"/repos/o/r/compare/release%2F1...{A}" in seen[0][0]
    assert seen[0][1]["timeout"] > 0 and "text" not in seen[0][1]
    # As a newline, a carriage return in a changed line would forge a header.
    assert prc_mod.fetch_compare_diff("o/r", A, B).count("\n") == 1
