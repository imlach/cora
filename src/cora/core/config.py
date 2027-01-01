"""Tunables, paths, and constants for the agentic PR reviewer.

Pure constants module — no behavior, no side effects beyond reading a
single env var for `GRAFANA_BASE`. Sibling modules import from here so
the rest of the package can stay stateless and unit-testable.
"""

from __future__ import annotations

import os
from pathlib import Path

# REPO_ROOT — the checked-out repo the reviewer operates on (greps,
# git-shows, reads prompts from). Resolved at runtime, NOT from this
# file's install location: installed `cora` lives in site-packages, so a
# `__file__`-relative root would point into the venv, not the repo under
# review. `CORA_REPO_ROOT` is the explicit override; otherwise the process
# CWD, since the reviewer always runs from the repo checkout root.
REPO_ROOT = Path(os.environ.get("CORA_REPO_ROOT") or os.getcwd()).resolve()
# Marker for new comments. Old markers (`<!-- agentic-review:v2 -->` from
# the pre-rename engine, `<!-- agentic-review:v1 -->` from a retired
# single-shot predecessor, `<!-- agentic-review-loop:v1 -->` from a
# retired loop-workflow predecessor) are still recognised on `find` so
# edit-last continuity survives the cora rename. Once no live PR
# carries an old-marker comment, the recognition list can drop to v1 only.
COMMENT_MARKER = "<!-- cora:v1 -->"
LEGACY_COMMENT_MARKERS = (
    "<!-- agentic-review:v2 -->",
    "<!-- agentic-review:v1 -->",
    "<!-- agentic-review-loop:v1 -->",
)

# Run-scoped comment markers (cora#29). `COMMENT_MARKER` above still
# opens every rendered comment BODY (`make_initial_comment` /
# `make_review_comment` / `make_skip_comment`) as the generic "is this
# a cora comment at all" signal, and KEEPS position 0 — adopters match
# it with `startswith` against the raw body, so nothing may go in front
# of it. One of these two is inserted on the line directly below it
# when the comment is actually posted
# (`cora.core.comment.create_progress_comment` /
# `update_run_comment`), tying the comment to the GITHUB_RUN_ID that
# wrote it and to which of the two comment kinds it is:
#   <!-- cora:progress:<run_id> -->   in-flight placeholder, PATCHed
#   <!-- cora:verdict:<run_id> -->    a completed review, replaced (not
#                                     edited) by the next run, minimised
#                                     once that next run's verdict lands
# Prefixes, not full markers — `<run_id>` varies per run. Discovery
# ("any cora comment") tests `COMMENT_MARKER` at position 0; "this run's
# own comment" additionally tests for the concrete run marker inside the
# body (`cora.core.comment._own_comment_jq`).
PROGRESS_MARKER_PREFIX = "<!-- cora:progress:"
VERDICT_MARKER_PREFIX = "<!-- cora:verdict:"
MARKER_SUFFIX = " -->"

# Verdict check-run name. It IS the authoritative verdict a deployment's
# fail-closed required-check merge gate can key on. Deployments
# rebrand via `ReviewerConfig.check_run_name` / `REVIEW_CHECK_RUN_NAME`.
CHECK_RUN_NAME = "cora"

# Post the final verdict as a first-class GitHub PR Review object
# (`POST /pulls/{n}/reviews` with body + event) instead of an issue
# comment. Default-OFF: the comment + check-run path stays the
# stock behaviour. When ON,
# the GitHub reporter maps the verdict to a Review event via
# `leak.verdict_to_review_event` (block-severity → REQUEST_CHANGES,
# otherwise COMMENT — never a bot APPROVE). Deployments opt in via
# `ReviewerConfig.use_github_review` / `REVIEW_USE_GITHUB_REVIEW`.
DEFAULT_USE_GITHUB_REVIEW = False

# Generic localhost placeholder — a deployment points this at its own
# OpenAI-compatible gateway via `LITELLM_BASE_URL` (folded in by
# `ReviewerConfig.from_env`). Structurally required (the OpenAI client
# needs *some* URL), so it defaults to localhost rather than None: a
# bare run fails fast against an obvious unconfigured endpoint instead
# of silently mis-targeting.
DEFAULT_LITELLM_BASE = "http://localhost:4000"
DEFAULT_MODEL = "review"  # LiteLLM alias

# MCP server via `MCP_URL`. Empty is SELF-DISARMING, not "unconfigured":
# deep mode runs on its in-process repo tools alone and never probes.
#
# MCP is an augmentation — a deployment's knowledge base, its own action
# surface — not a dependency of the agent loop. Requiring it made deep
# mode unreachable for anyone who hadn't stood a server up: the probe
# failed against the old `http://localhost:8080/mcp` placeholder and
# every deep run soft-skipped with "MCP server unreachable".
#
# The line is CONFIGURED vs NOT, and it is deliberate: unset means don't
# use MCP; set-but-unreachable still fails loudly, because a review that
# silently drops the tools you configured is worse than one that asks to
# be retried.
DEFAULT_MCP_URL = ""

# Cold-start pretrigger — which `model` aliases the warmup fires at (see
# `cora.core.pretrigger`). Only aliases that scale-from-zero pay a cold
# start worth hiding behind retrieval/setup; always-on endpoints don't.
# Empty (the default) disarms the pretrigger entirely. Mirrored as
# `ReviewerConfig.pretrigger_warmup_models` (CSV env
# `CORA_PRETRIGGER_WARMUP_MODELS`); a deployment lists its scale-from-zero
# aliases there.
PRETRIGGER_WARMUP_MODELS: frozenset[str] = frozenset()

# Retrieval. Top-K relevant chunks
# from the configured Qdrant collection bake straight into the
# initial prompt so the agent loop typically completes in 1-2 turns
# instead of spending 4-6 on `search_knowledge` / `read_decision`. Soft-
# falls back to no-retrieval on any HTTP failure — the agent still has
# tools in deep mode, and quick mode tolerates losing the RAG section.
# Generic localhost placeholders for the TEI+Qdrant retrieval backend —
# a deployment that uses it points these at its own services via
# `QDRANT_URL` / `TEI_URL` / `RERANKER_URL` (folded in by `from_env`). A
# bare OSS run uses the retrieval-free default (NullRetrievalProvider) and
# never touches them; a configured deployment supplies its URLs via the
# env vars, so these defaults are never exercised there.
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_TEI_URL = "http://localhost:8080"
DEFAULT_RERANKER_URL = "http://localhost:8081"
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "cora-knowledge")
# Top-K final results bundled into the prompt. Bumped from
# 8 → 10 to give the agent slightly more in-pack context now that the
# two-stage rerank has higher precision — false positives in
# the top slots cost less when reranker quality is up. Conservative
# bump on purpose: the smaller T0 context window (e.g. 48 K) plus the
# other caps (diff 32 K, claude.md 17 K, PR body 3 K, CI 9 K) means
# top_k * doc_cap has to fit alongside those. Watch the
# search_knowledge calls-per-review rate in telemetry: if it doesn't
# trend down, top_k=10 isn't earning its keep and we should revert.
RETRIEVAL_TOP_K = 10
# Was 40 (4× top_k) — but the TEI reranker server has a hard
# `max_batch_size: 32` and rejects bigger batches with HTTP 422,
# which cascades through retrieve_relevant_docs as a top-level
# error (tei_rerank is unwrapped — fix that separately by adding
# batching inside tei_rerank). 32 keeps stage 1 rerank within the
# server's limit; 3.2× top_k still gives the rerankers enough
# candidates to find the right top 10.
RETRIEVAL_OVERFETCH_K = 32
# Two-stage rerank survivor count. Stage 1 reranks all
# overfetched candidates on their cheap `snippet` payloads to narrow
# down to ``RETRIEVAL_STAGE1_SURVIVORS``. Stage 2 then reranks those
# survivors on their full bodies (more expensive but more accurate),
# and we keep ``RETRIEVAL_TOP_K`` after that. The body-fetch happens
# between the two stages so we only pay it for the survivors, not
# all overfetched candidates.
RETRIEVAL_STAGE1_SURVIVORS = 20  # 2× top_k — bumped along with top_k
# Per-doc body cap. Bumped 5_000 → 6_000 — sized against the smaller
# T0 context window (e.g. 48 K); with top_k=10, the worst-case
# retrieved-docs section is 60 K chars (~15 K tokens), comfortably
# below the input budget when added to diff + claude.md + PR body + CI
# context. In practice retrieved doc bodies are well below the
# cap and total usage is much less. Revert if `query_chars`
# telemetry or LiteLLM input-token counters spike.
RETRIEVAL_DOC_CHAR_CAP = 6_000   # per-doc body cap (sized to the T0 context budget)
RETRIEVAL_QUERY_CHAR_CAP = 2_000 # how much of the diff to use as search query
RETRIEVAL_TIMEOUT_S = 15

# Domain vocabulary for query reformulation (`retrieval.extract_identifiers`).
# High-signal product/project/role names that a PR usually wants to look up;
# surfacing them as explicit identifiers gives the sparse BM25 channel concrete
# handles and seeds the dense embedder's "Identifiers:" line. Decision-record
# IDs and `#1234` PR references are matched structurally and are NOT listed here.
#
# Entries are regex *alternation fragments*, not plain literals, so a term may
# carry metacharacters (e.g. `fetch[-_]?gate`). Matching is word-bounded
# (`\b…\b`) and case-insensitive. Empty (the default) disables vocab matching
# (structural identifiers still fire) — a deployment supplies its own domain
# terms wholesale via `ReviewerConfig.retrieval_vocab`, e.g.
# ("billing", "webhook", "kustomization", "fetch[-_]?gate").
DEFAULT_RETRIEVAL_VOCAB: tuple[str, ...] = ()

# Zero-infra local retrieval (GlobRetrievalProvider).
# Globs (relative to the checkout root) whose files get BM25-ranked
# against the PR query — e.g. ("docs/**/*.md", "*.md"). Empty = the
# provider is not selected; a TEI+Qdrant deployment keeps that stack
# and a bare adopter keeps the retrieval-free default unless they opt in.
RETRIEVAL_GLOB_INCLUDE: tuple[str, ...] = ()
# Scan ceiling — bounds the per-review filesystem walk on huge repos.
RETRIEVAL_GLOB_MAX_FILES = 500
# Per-file read ceiling: larger files are skipped outright (lockfiles,
# generated bundles) rather than truncated into noise.
RETRIEVAL_GLOB_MAX_FILE_BYTES = 200_000

# Same-PR re-run cache. When a PR is synced (push, label
# flip) and the retrieval query is identical to a recent run, serve the
# top-K from disk instead of re-doing the full pipeline. TTL is small
# because the diff IS the cache key — once the diff drifts, the query
# drifts and the key changes. Override via env for ops convenience.
RETRIEVAL_CACHE_DIR = Path(
    os.environ.get("AGENT_REVIEW_CACHE_DIR", "/tmp/agent-review-cache")
)
RETRIEVAL_CACHE_TTL_S = int(os.environ.get("AGENT_REVIEW_CACHE_TTL_S", "300"))

# Trivial-PR retrieval skip. When the PR carries one of the
# labels in this set (typically applied by a label classifier or
# Renovate/Dependabot), the reviewer skips the retrieval pipeline
# entirely — the diff IS the changelog for a version bump, and repo
# conventions / decision records don't help judge it. Saves ~500ms × ~40% of PRs.
RETRIEVAL_SKIP_LABELS: frozenset[str] = frozenset(
    s.strip().lower()
    for s in os.environ.get(
        "AGENT_REVIEW_SKIP_RETRIEVAL_LABELS",
        "deps,docs,chore-renovate",
    ).split(",")
    if s.strip()
)

# Auto-merge pause. When the reviewer's verdict is `🔴 needs changes`
# AND the PR carries `automerge`, the script strips `automerge` so GH's
# queued auto-merge cancels. Operator must consciously re-apply the label
# after judging the blocker — that's the friction we want.
AUTOMERGE_LABEL = "automerge"

# Verdict vocabulary — the three severity levels the reviewer emits, in
# ascending-concern order: (approve, nits, block). Index alignment is
# load-bearing: glyph[i] pairs with word[i], and downstream maps key off
# position (0 → check-run `success`, 1 → `neutral`, 2 → `failure`;
# disagreement rank = index). `leak.py` composes and parses verdict
# lines from these; `ReviewerConfig.verdict_glyphs` / `.verdict_words`
# default to them BY REFERENCE so the public surface can't drift while
# an adopter can still pass a custom vocabulary per call.
VERDICT_GLYPHS: tuple[str, str, str] = ("🟢", "🟡", "🔴")
VERDICT_WORDS: tuple[str, str, str] = ("looks good", "minor", "needs changes")

# Budget caps (passed into the shared loop's Budget).
#
# Per-call fit (the thing that protects a small-context T0 backend
# from 4xx-ing on
# context overflow) is enforced by `DIFF_CHAR_CAP`, `CLAUDE_MD_CHAR_CAP`,
# and `TOOL_RESULT_CHAR_CAP` — see the math block
# above those constants. These caps below are CUMULATIVE-spend
# guards, not per-call enforcement: they catch true runaway loops
# without braking normal-but-deep reviews.
#
# Cumulative input math at the per-call caps: prompt grows ~14K
# (initial) + ~2.3K per turn (assistant+result). Sum over N turns:
#    2 turns →  ~30K cumulative
#    5 turns →  ~90K
#   10 turns → ~210K
#   16 turns → ~420K  (DEFAULT_MAX_TOOL_ITERATIONS ceiling)
# Prior 100K tripped at ~10 iterations on routine reviews — bumped
# to 250K so deep investigations don't get braked; only true runaways
# past the iteration ceiling hit it. Output cap unchanged.
MAX_INPUT_TOKENS = 250_000
MAX_OUTPUT_TOKENS = 16_000
# Quick mode is single-shot, so its one call must fit the reasoning trace
# AND the verdict body — hence its own, larger ceiling than the deep
# per-turn cap below. It also draws once per review rather than 4-6
# times, so the timeout arithmetic that bounds the deep cap doesn't bite.
QUICK_MAX_OUTPUT_TOKENS = 32_000
# Deep mode's per-call output cap (each agent-loop turn), used by both the
# T0 and T1 legs. Env: `AGENT_REVIEW_MAX_COMPLETION_TOKENS`.
#
# Sized against `per_call_timeout_s`, NOT the context window, and bounded
# both ways: above the longest completion observed to succeed (~16K) or it
# truncates real reviews, and below timeout × generation rate (~19.8K at
# 110 tok/s against the 180s default) or the draw is cancelled
# mid-generation and records nothing. Re-derive the pair together.
DEEP_MAX_OUTPUT_TOKENS = 18_000

# ── Uncommitted-draw re-draw ───────────────────────────────────────
# A turn that hits the cap with no tool call and no verdict-shaped text
# produced nothing the loop can use; re-send the IDENTICAL payload once
# (`spiral.committed_prefix`) inside the still-open agent context.
#
# Default-ON: it fires only on a turn already lost, perturbs nothing, and
# costs at most one extra call per tier leg — the loop's iteration and
# wall budgets still bound it. Killswitch `AGENT_REVIEW_SPIRAL_REDRAW`.
SPIRAL_REDRAW_ENABLED = True

# ── Exhausted-spiral escalation ────────────────────────────────────
# When the re-draw above ALSO spirals (`agent-loop-errored:
# spiral-redraw-exhausted`), escalate the review to T1 instead of
# soft-failing to a cancelled check-run. The spiral is a property of the
# T0 reasoning model, not the PR — the same argument the per-call-timeout
# fresh start already makes: a different endpoint rarely stalls the same
# way. T1 resumes the committed trajectory (the tool work T0 banked),
# dropping only the spiralled draw itself.
#
# Default-ON: it fires only on a review already lost, and the T1 leg is
# bounded by its reserved wall window like every other forced entry.
# Killswitch `AGENT_REVIEW_SPIRAL_ESCALATION`.
SPIRAL_ESCALATION_ENABLED = True

# ── Streaming detection ────────────────────────────────────────────
# Consume tier model calls as delta streams. A non-streaming call is
# opaque until it completes, so a model generating at full speed and a
# dead wire look identical; inside the stream they are opposites.
#
# Default-OFF: it routes every model call through a different framework
# path, for a benefit the re-draw above may make unnecessary. Enable when
# `spiral_redraw outcome=spiralled_again` says re-drawing isn't enough.
STREAM_DETECTION_ENABLED = False
# Inter-delta silence that counts as a stall. Above one slow token (2
# tok/s still emits every 500ms), far below the per-call cap.
STALL_TIMEOUT_S = 30
# Reasoning deltas a turn may stream before it must commit to text or a
# tool call. Must clear the reasoning a legitimate turn spends (~15K
# observed) yet stay under `DEEP_MAX_OUTPUT_TOKENS` — a narrow gap, so on
# this model streaming earns its keep on stalls rather than spirals.
THINKING_BUDGET_TOKENS = 16_000
# Last resort after a payload has spiralled TWICE: one write-up turn with
# `chat_template_kwargs={"enable_thinking": false}` and `request_limit=1`,
# so it cannot make an un-reasoned tool decision. Inert on a chat template
# that doesn't read the kwarg.
#
# Default-OFF — disabling reasoning on a reasoning model costs review
# quality, so it stays an explicit operator choice.
SPIRAL_DEGRADE_THINKING = False

# ── Spiral recovery ────────────────────────────────────────────────
# Rung two, when the re-draw above is skipped or comes back empty: ONE
# bounded call seeded with the partial-reasoning tail and a "produce the
# final review now" directive (`cora.core.spiral`). Reasoning stays
# ENABLED, just bounded — the tight cap does the work, not the prompt.
#
# Default-OFF; opt in via `AGENT_REVIEW_SPIRAL_RECOVERY`. On a second
# failure the pre-existing soft-fail path runs unchanged.
SPIRAL_RECOVERY_ENABLED = False
# Bounded recovery-turn output cap — deliberately tighter than
# `DEEP_MAX_OUTPUT_TOKENS`. The analysis is already done; this turn only
# has to commit the verdict body.
SPIRAL_RECOVERY_MAX_OUTPUT_TOKENS = 12_000
# How much of the partial-reasoning TAIL to feed back into the recovery
# prompt. The tail is where conclusions form, so we keep the last N chars
# rather than the head (which is exploratory).
SPIRAL_RECOVERY_REASONING_CHAR_CAP = 8_000
# Iteration ceiling. Matches the prompt's "≤8 tool calls" soft
# guidance with 4 of headroom for legitimately complex reviews —
# bigger truncated-diff PRs need the slack to grep_repo / git_show
# for the missing sections (observed: a large multi-file PR hit a
# 10-cap with diff-truncated and couldn't fetch the missing part via
# read_decision / search_knowledge — 6 of 9 tools unused because
# the 10 calls were already consumed on grep + git_show).
#
# Was 16 (too generous, drove 16-turn 280K-token reviews on
# routine PRs), then 10 (too tight per the data point above).
# 12 is the data-driven compromise: lets multi-file truncated
# diffs investigate adequately without the cumulative-spend cap
# firing routinely. Override via `MAX_TOOL_ITERATIONS` env on
# the workflow when a deeper investigation is wanted (spike
# phases etc.) without editing this file.
DEFAULT_MAX_TOOL_ITERATIONS = 12

# Per-run knobs (max_per_turn_output, per_call_timeout_s, result_char_cap)
# come from LoopConfig defaults — sized for the reference review backend.

# Wall-time guards — split per tier so a slow T0 can't starve T1.
#
# The workflow's `timeout-minutes` is the hard outer bound; if we let
# the loop body run all the way to it, GitHub kills the job mid-call
# and no skip comment lands on the PR. T0 (the initial deep review)
# and T1 (continuation on the larger-context endpoint) each get their
# own deadline:
#   t0_deadline = start + T0_WALL_TIME_S
#   t1_deadline = max(now + T1_WALL_TIME_S,
#                     start + T0_WALL_TIME_S + T1_WALL_TIME_S)
# T1 always gets at least T1_WALL_TIME_S of breathing room (the
# `now + T1` arm) — if T0 finishes early, the `start + T0 + T1` arm
# wins and T1 absorbs the slack; if T0 overshoots its cap, the
# `now + T1` arm guarantees a fresh window. Pre-this-change, T0 and
# T1 shared one deadline and a slow T0 deterministically starved T1
# (observed: a 324s turn 1 ate the whole envelope).
#
# When either deadline trips, the agent loop synthesises a final
# completion from whatever context was gathered.
DEFAULT_T0_WALL_TIME_S = 360
DEFAULT_T1_WALL_TIME_S = 600
POST_HEADROOM_S = 30
# Total envelope: T0 + T1 + headroom = 990s. Workflow `timeout-minutes`
# stays at 20 (1200s) so ~210s remain for checkout / venv resolve /
# MCP probes / comment post / check-run finalize after the loop ends.
# `DEFAULT_WALL_TIME_S` is the derived total — kept for the check-run
# summary + finish-line callers that report a single "wall budget".
DEFAULT_WALL_TIME_S = DEFAULT_T0_WALL_TIME_S + DEFAULT_T1_WALL_TIME_S + POST_HEADROOM_S

# Per-tier reasoning-effort overrides — the top-level `reasoning_effort`
# field of an OpenAI-compatible chat-completions body, which served
# reasoning models (e.g. vLLM with a reasoning-aware chat template) pick
# up to size their guidance preamble. None = send no field, so the model
# keeps its engine-side default effort. Lets a deployment run T0 (initial
# deep review) at a cheaper effort and T1 (continuation) at the default.
DEFAULT_T0_REASONING_EFFORT: str | None = None
DEFAULT_T1_REASONING_EFFORT: str | None = None

# ── Tier escalation (T0 → T1 continuation, T2 second opinion) ──────
# Engine defaults for the escalation ladder; a deployment's workflow
# overrides them via env (`AGENT_REVIEW_T1_CONTINUATION=true`, the
# `AGENT_REVIEW_T2_MODEL` repo variable, the Mode step's
# `AGENT_REVIEW_SKIP_T0` output, …) which `ReviewerConfig.from_env`
# folds into the mirrored fields.
#
# T0→T1 wall-hit continuation gate. Off in-code so a bare engine run is
# single-tier; a deployment's workflow turns it on.
DEFAULT_T1_CONTINUATION = False
# Which triggers escalate T0→T1 when the ladder has a T1 rung. Must be a
# subset of `cora.escalation.ESCALATE_TRIGGERS` ({"wall_hit", "blocker",
# "low_confidence", "no_tool_use"}). `wall_hit` alone is the continuation
# behaviour; add `blocker` / `low_confidence` to have a stronger model
# double-check a needs-changes or no-verdict outcome, and `no_tool_use` to
# re-run (fresh, on T1) a deep review that verdicted without any tool
# calls. Mirrored as
# `ReviewerConfig.escalation_triggers` (CSV env `CORA_ESCALATION_TRIGGERS`).
DEFAULT_ESCALATION_TRIGGERS: frozenset[str] = frozenset({"wall_hit"})
# Deep-review grounding contract. Off in the reusable engine so existing
# adopters keep their current provider behaviour; deployments opt in after
# confirming their OpenAI-compatible backend supports tool_choice="required".
REQUIRE_INITIAL_TOOL_CALL = False
# LiteLLM alias the T1 continuation dispatches to (the larger-context
# T1 endpoint).
DEFAULT_T1_MODEL = "core"
# T1 per-run iteration cap — matches `continue_on_t1`'s design default.
DEFAULT_T1_MAX_ITERATIONS = 6
# T2 second-opinion (disagreement-resolver) soak gate. Off by default.
DEFAULT_T2_DISAGREEMENT = False
# LiteLLM alias for the T2 alt-reviewer endpoint.
DEFAULT_T2_MODEL = "alt-reviewer"
DEFAULT_T2_MAX_ITERATIONS = 8
# Classifier-large-diff entry: bypass T0 entirely and start
# the review on T1's bigger-context endpoint.
DEFAULT_SKIP_T0 = False
# Mandatory T2 escalation on `propose_patch` verdicts — default-on kill
# switch (`AGENT_REVIEW_PATCH_ESCALATION="false"` is the emergency
# disable; only the literal "false" turns it off, typo-safe).
DEFAULT_PATCH_ESCALATION = True
# Actual `propose_patch` writes are opt-in for adopters. When false, the
# orchestrator strips any directive the model emitted from the posted
# comment and logs that dispatch was disabled. This keeps the default
# reviewer comment/check-run-only while private deployments can enable
# inline suggestions / draft PRs explicitly.
DEFAULT_PROPOSE_PATCH_DISPATCH = False

# Skip-trivial classifier label. A label-classifier step
# exports its label via `CLASSIFIER_LABEL`; when it lands in
# `RETRIEVAL_SKIP_LABELS` the retrieval pipeline is bypassed. Empty =
# no classifier verdict for this run.
DEFAULT_CLASSIFIER_LABEL = ""

# Push-based context injection (see `context_refresher.py`) — master +
# per-source killswitches, all default-on. Like the patch-escalation
# kill switch, only the literal "false" env value disables a source.
CONTEXT_INJECTION_ENABLED = True
CONTEXT_INJECTION_CI = True
CONTEXT_INJECTION_HEAD = True
CONTEXT_INJECTION_COMMENTS = True
# Sub-toggle of the CI source: a check-run transitioning to success (one
# that was pending/missing/red on the prior observation) also injects,
# not just a new failure. Same endpoint + cadence as CONTEXT_INJECTION_CI —
# disabling that master CI toggle disables this too; this toggle lets a
# deployment keep red-delta injection while opting out of the green one
# (e.g. if it turns out noisy on a workflow with many short-lived checks).
CONTEXT_INJECTION_CI_GREEN = True

# Finalize-time CI-verdict gate (see `cora.review._ci_gate`) — the
# backstop for a `needs changes` verdict that finished before CI did.
# Default-on kill switch (only the literal "false" disables), same
# typo-safe shape as the other reliability toggles above.
CI_VERDICT_GATE_ENABLED = True

# Finalize-time retraction-verdict gate (see
# `cora.review._retraction_gate`) — downgrades a block-severity verdict
# whose every 🚨 Blocker bullet withdraws itself in its own text
# (cora #38). `detect_blocker` already discounted those bullets for the
# automerge decision; this stops the verdict line disagreeing with it.
# Default-on kill switch, same typo-safe shape as the toggles above.
RETRACTION_VERDICT_GATE_ENABLED = True
# Words of opening prose the posted comment keeps before the rest is folded
# (`cora.core.layout`). 0 leaves the opening as written.
SUMMARY_WORD_LIMIT = 0
# Include PASSING check names in the initial prompt's CI block, not just
# failing ones (cora #44). Withholding them made an all-green PR the
# reviewer's blindest case: `gather_ci_context` returned None when
# nothing was red, and the prompt rightly forbids inferring success from
# silence, so the model asserted compile/version failures the build had
# already disproved. Names + conclusions only — a green job's log is
# noise. Default-on kill switch, same shape as the toggles above.
CI_CONTEXT_INCLUDE_PASSING = True

# Tool-use trajectory capture `source` tag (`REVIEWER_TRANSCRIPT_SOURCE`)
# — labels rows in the captured JSONL for teacher-data provenance.
DEFAULT_TRANSCRIPT_SOURCE = "trajectory-live"

# PR-bundle caps. Tightened for a small-context T0 backend
# (e.g. 48K max-model-len). At the previous sizes, big PRs accumulated
# >100K tokens by ~13 tool calls and fell back from the T0 endpoint to
# the larger T1 endpoint, defeating the decoupling for the heavy case.
#
# Worst-case initial-prompt math at these caps:
#   - system prompt (agent_review_prompt.md ~9K chars):     ~2.3K tokens
#   - diff:                                            ~8K tokens (32K chars)
#   - CLAUDE.md:                                       ~4.2K tokens (cap clears actual file size)
#   - PR body:                                         ~0.75K tokens (3K chars)
#   - framing/headers:                                 ~0.5K tokens
#   - Total initial:                                  ~15.75K tokens
#
# Combined with `TOOL_RESULT_CHAR_CAP` (16K chars ≈ 4K tokens/result)
# + the iteration ceiling, last-call worst case stays a bounded
# multiple of the turn count instead of "whatever the biggest file in
# the repo is" — see that constant's comment.
#
# Bumped 24K → 32K to cover more of medium-sized PRs without forcing
# grep_repo/git_show to fill in the missing diff (the 12-iteration
# bump already gave headroom for fetch-on-demand; this bump reduces
# the need). Multi-file PRs touching dense code (e.g. paired
# multi-hundred-line script rewrites) still get truncated, but more
# of the diff fits in the first pass.
DIFF_CHAR_CAP = 32_000
# 17K rather than 16K because a real-world CLAUDE.md ran to ~16.7K
# bytes — truncating at 16K would chop ~600 chars off the tail. 17K
# leaves small future-growth margin without changing the token-cost
# picture (~50 tokens diff vs 16K).
CLAUDE_MD_CHAR_CAP = 17_000
PR_BODY_CHAR_CAP = 3_000
# Failing-CI-checks section folded into the prompt by gather_ci_context.
# CAP is the whole section; LOG_TAIL is how much of each failing job's
# log tail to quote (errors cluster at the end of a job log).
CI_CONTEXT_CHAR_CAP = 9_000
CI_LOG_TAIL_CHARS = 2_400
# Per-result ceiling for the in-process repo tools (grep_repo match
# accumulation; git_show file content, head+tail). Before this cap a
# whole-file `git_show` on a large repo doc injected the entire file
# into one turn — observed +45K tokens from a single 155 KB read,
# saturating a 114K-token T0 window and tripping the reasoning spiral.
# 16K chars ≈ 4K tokens keeps a 2-3-call turn inside the ~2K-per-result
# budget the math block above assumes, within rounding.
TOOL_RESULT_CHAR_CAP = int(
    os.environ.get("AGENT_REVIEW_TOOL_RESULT_CHAR_CAP", "16000")
)

# ── Dependency-source corpus — grep_repo's second corpus (cora #23) ───
# A library-API claim ("this function takes three args", "that field
# doesn't exist on the response type") is usually asserted from
# training-data memory, because the only corpus `grep_repo` searches is
# the PR checkout — the actual pinned dependency source (a Go module
# cache, a vendor dir, node_modules, a site-packages tree) is
# structurally unreachable. `DEP_SOURCE_ROOTS` names where a
# deployment's CI runner has already materialized that source; cora
# never resolves or fetches dependencies itself, it only greps what's
# already on disk.
#
# Empty/unset is SELF-DISARMING, the same convention as
# `DEFAULT_MCP_URL`: no roots configured means the corpus simply doesn't
# exist, and `grep_repo(corpus="deps")` says so in one line instead of
# erroring — the model should learn "absent", not retry.
DEFAULT_DEP_SOURCE_ROOTS: tuple[str, ...] = ()

# In-repo vendored trees auto-detected directly under the checkout root
# when `DEP_SOURCE_ROOTS` is unset: `vendor/` (Go/PHP/Ruby convention)
# and `node_modules/` (npm/yarn/pnpm). A repo that vendors its
# dependencies already has the corpus checked out — no extra config
# should be required to grep it. Only consulted when DEP_SOURCE_ROOTS is
# unset; an explicit list is never second-guessed.
DEP_SOURCE_AUTO_DIRS: tuple[str, ...] = ("vendor", "node_modules")

# Deps-corpus walk ceiling. A populated Go module cache or a deep
# node_modules can run into the hundreds of MB — far past what a repo
# checkout costs to walk — so the deps corpus bounds total files
# *touched* by `os.walk`, independent of `_GREP_HARD_MAX_COUNT` (which
# only bounds files that MATCHED, not files visited). Hitting it
# truncates the walk with an explicit note rather than silently
# stopping partway through — a truncated-but-unlabelled scan is the
# failure mode to avoid, since the model would read a clean "no
# matches" as exhaustive. Tens of thousands by default: generous for a
# single vendored tree or module cache, still finite against a
# multi-language monorepo's combined corpus. Env-tunable because "how
# big is your corpus" is a deployment fact, not an engine constant.
DEP_SOURCE_MAX_FILES_SCANNED = int(
    os.environ.get("DEP_SOURCE_MAX_FILES_SCANNED", "50000")
)
# Linked-issue prefetch (server-side fetch of GitHub issues a PR's
# title/body references — see core/issue_context.py). Same
# "don't leave it to the model to fetch" precedent as the release-notes
# pre-fetch above: acceptance criteria and discussion live in the issue
# thread, not the diff. Default-on kill switch
# (`AGENT_REVIEW_ISSUE_PREFETCH`; only the literal "false" disables).
ISSUE_PREFETCH_ENABLED = True
# At most this many distinct same-repo issues get fetched per review —
# closing-keyword refs ("fixes #12") first, bare "#N" mentions fill any
# remaining slots.
ISSUE_PREFETCH_MAX_ISSUES = 2
# Per-issue body cap and per-comment cap (a few KB each) plus the
# aggregate cap on the whole rendered block (~10K chars / ~2.5K tokens,
# sized like `prefetch.RELEASE_NOTES_CHAR_CAP`). Acceptance criteria
# live in the body and early comments, so the block prefers those and
# notes what it dropped once the aggregate cap is hit.
ISSUE_BODY_CHAR_CAP = 3_000
ISSUE_COMMENT_CHAR_CAP = 1_500
ISSUE_BLOCK_CHAR_CAP = 10_000
# Comments fetched per issue before local capping — GitHub returns them
# oldest-first, which is exactly "earliest comments" order, so a small
# per_page bound here doubles as the recency cutoff.
ISSUE_MAX_COMMENTS_FETCHED = 15

# ── Review-thread evidence (cora #37) ────────────────────────────────
# A re-review used to see nothing a human had said on the PR: the only
# reason `pr_context` listed comments at all was to find the
# classifier's own marked one. So a maintainer who rebutted a false
# finding *with log evidence* was invisible, and the re-review
# re-asserted the same finding verbatim — a deadlock only a human
# override breaks. Recent maintainer comments now ride into the initial
# prompt as evidence to weigh.
#
# Default-on kill switch (`AGENT_REVIEW_THREAD_EVIDENCE`; only the
# literal "false" disables), matching ISSUE_PREFETCH_ENABLED.
THREAD_EVIDENCE_ENABLED = True
# Only comments whose REST `author_association` is in this set are fed
# in. On a public repo anyone can comment, and this text lands in the
# reviewer's context — the same standing bar the trigger policy uses
# (`trigger.DEFAULT_ALLOWED_ASSOCIATIONS`) is the right one here. Note
# this narrows *whose* comments are read; it does not make them trusted
# INSTRUCTIONS — the block is wrapped `<untrusted-content>` regardless.
THREAD_EVIDENCE_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
# Most-recent N comments, newest last. Small: this is "what did a human
# just tell us", not a thread archive.
THREAD_EVIDENCE_MAX_COMMENTS = 6
# Per-comment and whole-block caps. Sized well under the issue-prefetch
# block — a rebuttal is usually a paragraph and a log excerpt.
THREAD_EVIDENCE_COMMENT_CHAR_CAP = 1_500
THREAD_EVIDENCE_BLOCK_CHAR_CAP = 6_000

# Whitelist of MCP-server tools exposed to the agent for PR review.
# Live-infrastructure tools (kubectl_*, loki_query, prometheus_query,
# pods_top, nodes_top) are excluded — reviewing a static diff doesn't
# need live state. The triage agent gets a different set.
#
# These doc tools query an index built from the base branch at deploy
# time, so they are PR-blind: a doc the PR adds is invisible to them
# (observed false 🔴 — a "missing" runbook the PR itself added). The
# prompts tell the reviewer to verify PR-added files via the local
# grep_repo / git_show instead.
READ_TOOLS = {
    "search_knowledge",
    "read_decision",
    "read_note",
    "read_agents_section",
    "list_decisions",
    "list_notes",
    # git_log stays on the MCP server — it answers "what's the recent
    # history of `main`", which is exactly what its mirror holds.
    "git_log",
    # Semantic search over a docs corpus
    # (upstream vendor release notes). Served by the MCP server, same
    # session as the other read tools.
    "search_cluster_docs",
}

# Repo-inspection tools served IN-PROCESS from the CI runner's local
# PR checkout instead of the MCP server, whose grep_repo / git_show
# read a `main`-branch mirror, so they go PR-blind: a file the PR adds
# doesn't exist on `main`, and the reviewer wrongly flagged it missing
# (an observed false 🔴). The CI runner already has the PR merge ref
# checked out at REPO_ROOT — grep/show that and the answers reflect the
# code actually under review. Registered as agent-loop local tools; they
# shadow the MCP server's same-named copies.
# `list_files` joined them for cora #36: `grep_repo` matches content, so
# an empty result never proved a path absent, and the model had nothing
# correct to reach for when checking existence — it content-grepped and
# read zero matches as "the file is missing" (an observed false 🔴).
# Deployments that want the pre-#36 palette can drop the name via
# `LOCAL_REPO_TOOLS`; registration is membership-gated.
LOCAL_REPO_TOOLS = {"grep_repo", "git_show", "list_files"}

# `read_issue` — an in-process pull tool alongside grep_repo/git_show,
# served from `core/issue_context.py` instead of the local git checkout
# (it calls `gh api`, not `git`). Kept as its own small set rather than
# folded into LOCAL_REPO_TOOLS: different backend, and a same-repo-only
# trust boundary worth toggling independently of the repo-checkout tools.
LOCAL_ISSUE_TOOLS = {"read_issue"}

# Observe-only write-intent tools served by
# the actions MCP server (a second MCP session, deep mode only). Calling
# these does NOT mutate anything; the server records intent +
# policy outcome as telemetry. The reviewer prompt explains this.
ACTION_TOOLS = {
    "deployment_restart",
    "pod_delete",
    "node_cordon",
    "node_uncordon",
    "event_annotate",
}

# Live web fetch served by a web-fetch gate (a third
# MCP session, deep mode only). Fetches an external doc page through
# the fetch → sanitize → prompt-injection-classify → wrap pipeline.
WEB_TOOLS = {
    "web_fetch_doc",
}

# Name cora gives as the `caller` argument of any MCP tool that declares
# one, so a gate can attribute the call.
DEFAULT_MCP_CALLER = "agentic-pr-review"

# Union exposed to the agent loop — the loop routes each name to its
# local handler (LOCAL_REPO_TOOLS, LOCAL_ISSUE_TOOLS) or whichever MCP
# session registered it (everything else).
ALLOWED_TOOLS = READ_TOOLS | ACTION_TOOLS | WEB_TOOLS | LOCAL_REPO_TOOLS | LOCAL_ISSUE_TOOLS

# Grafana dashboard host for the per-PR drilldown link the reporter
# embeds in comments / check-runs. Set per deployment via `GRAFANA_BASE_URL`.
# Empty by default — no host leaks into the public package, and the
# drilldown helper (`check_run._grafana_drilldown_url`) returns "" so the
# reporter simply omits the grafana link. A deployment that runs Grafana
# supplies its host via `GRAFANA_BASE_URL` in the reviewer workflow to
# get comment/check-run deeplinks.
GRAFANA_BASE = os.environ.get("GRAFANA_BASE_URL", "").rstrip("/")
# Per-PR detail dashboard path appended to `GRAFANA_BASE` for the
# drilldown deeplink. Set per deployment via `GRAFANA_DASHBOARD_PATH`
# (e.g. "/d/pr-review-detail"). Empty by default — with no path (or no
# host) the reporter simply omits the drilldown link.
DASHBOARD_PATH = os.environ.get("GRAFANA_DASHBOARD_PATH", "")

# Opt-in stop after repeated identical successful read calls and results.
NO_PROGRESS_TOOL_LIMIT = 0
CONCLUSION_REASONING_EFFORT: str | None = None
# Effort for the one retry of a verdict turn that hit the completion ceiling.
# "none" turns reasoning off where the backend supports it. None: no retry.
CONCLUSION_RETRY_REASONING_EFFORT: str | None = "none"
# Effort for one redo of a turn that hit the completion ceiling with no answer
# (`cora.core.runaway`). None: no redo.
RUNAWAY_RETRY_EFFORT: str | None = None
NO_PROGRESS_EVIDENCE_LIMIT = 0
# Wrap-up notice: in the last stage, tell the model once to finish when this
# many model calls, or this many seconds, are left. 0 turns that trigger off.
WRAP_UP_CALLS = 0
WRAP_UP_SECONDS = 0
# Seconds of the last stage's wall time kept back for the forced verdict turn
# (at most a third of the stage's window). 0 keeps nothing back, and a
# wall-time hit gets no forced verdict.
FINAL_ANSWER_RESERVE_S = 0

# ── Incremental re-review (see review/_incremental.py) ───────────────
# Opt-in. With a review-state store, a deep review after a completed one
# checks the open findings and the changes since it, not the whole PR.
INCREMENTAL_REVIEW = False
# Ignore stored state for this run and review the whole PR.
FORCE_FULL_REVIEW = False
REVIEW_STATE_TTL_S = 259_200
# Connect and read timeout; one store call is cut off at twice this.
REVIEW_STATE_TIMEOUT_S = 2.0
# Cap on the state's JSON, before compression and after decompression.
REVIEW_STATE_MAX_BYTES = 256_000
# Consecutive incremental rounds before a full review is forced. Bounds how
# long a miss in the last full review can go unseen.
INCREMENTAL_MAX_ROUNDS = 3
# A delta over this share of the PR diff gets a full review, except under
# the floor: on a small PR every fix is a large share.
INCREMENTAL_MAX_DELTA_RATIO = 0.5
INCREMENTAL_DELTA_FLOOR_CHARS = 8_000
# Opt-in. After a rebase, force-push or base merge, review the difference
# between the two heads for the files whose change in the PR differs.
INCREMENTAL_REBASE = False
# Each such file costs two content reads; over this, the review is full.
INCREMENTAL_REBASE_MAX_FILES = 40
