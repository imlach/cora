# Configuration

`ReviewerConfig.from_env()` is the default configuration path used by
`python -m cora` and the `cora` console script. The environment variables
below are the supported adopter-facing knobs.

## Required Runtime Settings

| Variable | Purpose |
| --- | --- |
| `GH_REPO` or `GITHUB_REPOSITORY` | Target repository as `owner/repo` |
| `PR_NUMBER` | Pull request number to review |
| `GH_TOKEN` | GitHub token used by the default reporter |
| `LLM_GATEWAY_KEY` | API key for the OpenAI-compatible endpoint |
| `LITELLM_BASE_URL` | OpenAI-compatible base URL |
| `REVIEW_MODEL` | Model alias sent to the endpoint |

`LITELLM_BASE_URL` is named for the LiteLLM gateway convention, but the
client expects any OpenAI-compatible API — it can point at LiteLLM, vLLM,
or another compatible gateway. See
[Running against a cloud provider](#running-against-a-cloud-provider)
for the Anthropic/Bedrock topology.

## Review Mode And Budgets

| Variable | Default behavior |
| --- | --- |
| `MAX_TOOL_ITERATIONS` | `0` gives quick mode; a positive value enables deep tool-loop review |
| `WALL_TIME_S` | Overrides the total review wall-time envelope |
| `T0_WALL_TIME_S` | Overrides primary review wall time |
| `T1_WALL_TIME_S` | Overrides continuation wall time |
| `AGENT_REVIEW_T1_CONTINUATION` | Enables T1 continuation when set to `true` |
| `T1_MODEL` | Model alias for T1 continuation |
| `AGENT_REVIEW_T1_MAX_ITERATIONS` | Iteration cap for T1 continuation |
| `T0_REASONING_EFFORT` | Value sent as the top-level `reasoning_effort` field of T0 model calls. Unset/empty sends no field, so a served reasoning model keeps its engine-side default effort |
| `T1_REASONING_EFFORT` | Same as `T0_REASONING_EFFORT`, but for the T1 continuation leg — a deployment can run T0 at a cheaper effort while T1 keeps the default |
| `AGENT_REVIEW_T2_DISAGREEMENT` | Enables second-opinion verdict resolution when set to `true` |
| `AGENT_REVIEW_T2_MODEL` | Model alias for T2 second opinion |
| `AGENT_REVIEW_T2_MAX_ITERATIONS` | Iteration cap for T2 second opinion |
| `AGENT_REVIEW_SKIP_T0` | Starts directly on T1 when set to `true` |
| `CORA_ESCALATION_TRIGGERS` | CSV of escalation triggers for the default ladder (`wall_hit`, `blocker`, `low_confidence`, `no_tool_use`; default `wall_hit`) |
| `CORA_REQUIRE_INITIAL_TOOL_CALL` | Require one successful repository-context tool call before a deep verdict can post; ignored T0 constraints retry fresh on T1, then fail closed (default `false`; quick mode unchanged) |
| `AGENT_REVIEW_PER_CALL_TIMEOUT_S` | Per-model-call timeout |
| `AGENT_REVIEW_MAX_COMPLETION_TOKENS` | Per-call completion ceiling for the deep tier legs (T0/T1). Size it so one draw finishes inside `AGENT_REVIEW_PER_CALL_TIMEOUT_S` at your backend's generation rate — a draw that can't is cancelled mid-generation and records nothing |
| `AGENT_REVIEW_SPIRAL_REDRAW` | Defaults to `true`; set `false` to disable the one-shot re-send when a turn hits the completion ceiling without committing to a tool call or a verdict |
| `AGENT_REVIEW_SPIRAL_ESCALATION` | Defaults to `true`; set `false` to disable escalating to T1 when the re-draw also spirals. Off means the primary tier writes a cut-short review instead |
| `AGENT_REVIEW_STREAM_DETECTION` | `true` consumes tier model calls as delta streams, so a stalled wire and a thinking model can be told apart while the call is in flight. Default off |
| `AGENT_REVIEW_STALL_TIMEOUT_S` | Inter-delta silence that counts as a stall (default 30). Streaming only |
| `AGENT_REVIEW_THINKING_BUDGET_TOKENS` | Reasoning deltas one turn may stream before it must commit to text or a tool call (default 16000). Streaming only |
| `AGENT_REVIEW_SPIRAL_DEGRADE_THINKING` | `true` allows ONE bounded write-up turn with reasoning disabled after a payload has spiralled twice. Off by default — it costs review quality, so it is an explicit operator choice. The review it writes is cut short |
| `CORA_WRAP_UP_CALLS` | In the last tier, tell the model once to finish when this many model calls are left. It decides when to stop, and a review it finishes in time is a complete one. `0` (default) is off |
| `CORA_WRAP_UP_SECONDS` | The same notice when this many seconds of the tier's wall time are left. `0` (default) is off |
| `CORA_FINAL_ANSWER_RESERVE_S` | Wall time the last deep tier keeps back for the forced verdict turn, at most a third of the tier's window; `30` is a reasonable value. It comes out of the existing limit, and a wall-time hit then also gets the verdict turn. `0` (default) is off |
| `CORA_CONCLUSION_REASONING_EFFORT` | `reasoning_effort` for the tool-free verdict turn. Unset keeps the tier's effort |
| `CORA_CONCLUSION_RETRY_REASONING_EFFORT` | Effort for the one retry when that turn spends its whole output budget reasoning (default `none`, which turns reasoning off where the backend supports it) |
| `CORA_RUNAWAY_RETRY_EFFORT` | Redo a turn once, with the same messages, when it hits the completion ceiling with no tool call and no text, at this `reasoning_effort`. `none` turns reasoning off where the backend supports it. Later turns keep their normal effort. If the redone turn writes a review, a normal turn checks it before it can pass; a blocker stands. Unset (default) means no redo. Not used for streamed calls, for a call already at this effort, or for the forced verdict turn, which has `CORA_CONCLUSION_RETRY_REASONING_EFFORT` |
| `AGENT_REVIEW_SESSION_HEADER` | Opaque per-review value sent as `x-review-session` on every model call. The client half of gateway session affinity: a gateway that hashes on it keeps one review's turns on one replica, so the prefix cache the early turns warmed still serves the later ones. Unset sends no header |

## Cut-short Reviews

A review is cut short when the run behind it did not finish:

- a deep review ran out of turns, or the model's reasoning did not finish, and no
  later tier picks it up. cora then spends one more turn with no tools and writes
  the review from the evidence gathered. With `CORA_FINAL_ANSWER_RESERVE_S` set,
  the same follows a wall-time hit.
- the model kept answering with neither text nor a tool call. The same tool-free
  turn follows, in either tier.
- a spiral recovery or degraded-thinking turn wrote it.
- the answer hit the output limit, in quick or deep mode.
- the formatting retry, which adds a missing verdict line, hit that limit or
  could read only the first 6,000 characters of a longer answer.

Such a review is marked "Review cut short" and never approves. A blocker
verdict stays; any other verdict is removed, and no patch is proposed. A later
tier that fails or is cut short does not replace an earlier blocker. The check
concludes `failure` and `ReviewResult.cut_short` names the cause:
`max_iterations`, `wall_time`, `empty_answer`, `reasoning_spiral`,
`output_limit` or `partial_rewrite`. A forced verdict and a cut-short T1 review
also report the cause as `terminated_reason`; a wrapper that retries on it
should include all but `partial_rewrite`.

A second opinion that did not finish does not cut the review short. It is never
adopted and never agrees with a patch. A blocker in it still makes the verdict
`needs changes`, with its text below the first review.

## Incremental Re-review

By default each run reviews the whole PR from scratch. With incremental
re-review on, a deep review that follows a completed one checks only whether
the open findings are resolved and what changed since the last reviewed
commit. The verdict still covers the whole PR. Quick mode is unaffected.

| Variable | Purpose |
| --- | --- |
| `CORA_INCREMENTAL_REVIEW` | Set to `true` to enable. Default `false` |
| `CORA_REVIEW_STATE_URL` | `redis://` or `rediss://` URL without credentials, for example `redis://localhost:6379`. Several comma-separated URLs name the nodes of one replicated store: each call tries them in order until one answers, so writes reach the primary. Unset means no store, so every review is full |
| `CORA_REVIEW_STATE_USERNAME` | Optional store username |
| `CORA_REVIEW_STATE_PASSWORD` | Optional store password |
| `CORA_REVIEW_STATE_TTL_S` | How long a review is remembered (default 259200, three days) |
| `CORA_INCREMENTAL_MAX_ROUNDS` | Consecutive incremental rounds before a full review is forced (default 3) |
| `CORA_FORCE_FULL_REVIEW` | Set to `true` to review the whole PR on this run |
| `CORA_INCREMENTAL_REBASE` | Set to `true` to stay incremental after a rebase, force-push or base merge. Default `false` |
| `CORA_INCREMENTAL_REBASE_MAX_FILES` | Most files such a delta may hold before the review is full (default 40) |

With `CORA_INCREMENTAL_REBASE`, cora compares the PR's patch at the last
reviewed commit with its patch now. It then reviews the difference between the
two commits for the files whose patch differs, which can include changes from
the base branch in those files. Files with an unchanged patch get no fresh
look. A binary file, symlink, submodule, mode change or new executable in the
difference, or more files than the cap, gives a full review.

The store needs the `redis` extra, which the container image includes:
`pip install "cora[redis] @ git+https://github.com/imlach/cora.git@main"`.
If the package is missing, or the store is down or slow, the review runs in
full and logs a warning. Keys start with `cora:review-state:` and only `GET`
and `SET` are used, so the store user can be limited to that. Anyone who can
write those keys can change which findings carry over, so do limit it. Other stores
implement `ReviewStateStore` and are passed to `run_review(review_state=...)`.

A review is full, with the reason in the log and in
`ReviewResult.fallback_reason`, in these cases:

| Reason | Cause |
| --- | --- |
| `no-store`, `no-state`, `store-error` | Nothing usable was loaded, or the last review was forgotten (see below) |
| `state-invalid`, `schema-changed` | The stored state failed validation |
| `model-changed`, `config-changed` | Another model, system prompt, tier setup or cora version |
| `shallower-mode` | The last review had a smaller tool budget |
| `not-ancestor` | Rebase or force-push, with `CORA_INCREMENTAL_REBASE` off |
| `base-moved` | The merge base moved, with `CORA_INCREMENTAL_REBASE` off |
| `unsupported-change` | A rewritten branch changed something a content diff cannot show |
| `delta-too-large` | The delta is over half the PR diff (and over 8,000 characters), or over the diff cap |
| `round-limit`, `forced` | `CORA_INCREMENTAL_MAX_ROUNDS` reached, or `CORA_FORCE_FULL_REVIEW` set |
| `no-changes` | Same commit, or an empty one: a re-run asks for a fresh look |
| `no-head-sha`, `compare-failed` | The commits could not be compared |

Open blockers and concerns carry over; notes do not. A blocker counts as
resolved only when the review says so without qualification and quotes one
whole added line from a file in the delta. If the finding names files in the
delta, the line must come from one of them. For a fix that only deletes code
in such a file, a line next to the deletion will do, and a deleted file needs
no quote. Otherwise the blocker stays open and the verdict stays
`needs changes`. New non-blocking findings on unchanged code are left out of
the comment.

cora forgets a review it cannot read with certainty, and the next one is full
(`no-state`). That covers findings outside the documented bullet format
(nested bullets and trailing text included), blockers that withdraw
themselves, a blocker that only an agreeing second opinion lists, truncated
output, state over the size cap, and a failed lookup of the merge base. A custom prompt
must keep the packaged output format to benefit from incremental reviews.

Limits:

- **Run one review per PR at a time**, for example with a workflow
  `concurrency` group per PR. The last run to finish wins, so an older run
  that finishes late replaces newer state.
- The quote shows that the code is new and where it is. It does not show that
  it fixes the finding; that is the model's judgement.
- If the store is down when a review is saved, older state stays. The next
  review then builds on it and does not know the unsaved findings.
- A wrong blocker that no code change can resolve, or one fixed in another
  file than the one it names, needs a forced full review or the round limit.
- A finding the model raises again in other words is listed twice.

## Trigger Policy

Trigger policy is enabled by default. Public repositories should leave it
enabled.

| Variable | Purpose |
| --- | --- |
| `REVIEW_TRIGGER_ENFORCE` | Defaults to `true`; set `false` only for private migration windows |
| `REVIEW_TRIGGER_ALLOWED_ASSOCIATIONS` | CSV of trusted GitHub author associations |
| `REVIEW_TRIGGER_ALLOWED_AUTHORS` | CSV of trusted GitHub logins |
| `REVIEW_TRIGGER_APPROVE_LABEL` | Maintainer-applied opt-in label, default `cora:approved` |
| `REVIEW_TRIGGER_UNTRUSTED_ACTION` | `skip` or `comment-only` |
| `REVIEW_TRIGGER_FORK_ACTION` | `full`, `comment-only`, or `skip` |
| `REVIEW_TRIGGER_MAX_RUNS_PER_HOUR` | Best-effort hourly run cap |
| `REVIEW_TRIGGER_MAX_RUNS_PER_AUTHOR_PER_HOUR` | Best-effort per-author hourly run cap |

See [../SECURITY.md](../SECURITY.md) for the exact trust rules and fork
PR behavior.

**Bot authors need `REVIEW_TRIGGER_ALLOWED_AUTHORS`.** GitHub App authors
report an `author_association` of `NONE`, or `CONTRIBUTOR` once they have
landed a PR — neither is in the default allowed set, so their PRs skip the
review until a maintainer applies the opt-in label. If your Renovate,
Dependabot, release or agent Apps should be reviewed automatically, list
them here. `gh pr view` reports App logins as `app/<slug>`; that is the
form to use.

## Retrieval And Context

| Variable | Purpose |
| --- | --- |
| `AGENT_REVIEW_RETRIEVAL_GLOB` | CSV of checkout-relative globs for local BM25 retrieval |
| `AGENT_REVIEW_SKIP_RETRIEVAL_LABELS` | CSV of classifier labels that skip retrieval |
| `AGENT_REVIEW_CACHE_DIR` | Retrieval cache directory |
| `AGENT_REVIEW_CACHE_TTL_S` | Retrieval cache TTL |
| `QDRANT_URL` | Qdrant endpoint for vector retrieval |
| `QDRANT_API_KEY` | Qdrant API key |
| `QDRANT_COLLECTION` | Qdrant collection name (default `cora-knowledge`) |
| `TEI_URL` | Text Embeddings Inference endpoint |
| `RERANKER_URL` | Reranker endpoint |
| `CLASSIFIER_LABEL` | Current classifier label for retrieval decisions |

Context injection is on by default and can be disabled with default-true
kill switches:

| Variable | Purpose |
| --- | --- |
| `AGENT_REVIEW_CONTEXT_INJECTION` | Master context-injection switch |
| `AGENT_REVIEW_CONTEXT_INJECTION_CI` | Inject CI state changes (failures AND check-runs turning green) |
| `AGENT_REVIEW_CONTEXT_INJECTION_CI_GREEN` | Sub-toggle of the CI source: inject when a check-run turns green, not just on a new failure. Disabling the CI toggle above disables this too |
| `AGENT_REVIEW_CONTEXT_INJECTION_HEAD` | Inject PR head updates |
| `AGENT_REVIEW_CONTEXT_INJECTION_COMMENTS` | Inject new human comments |

Set any of those variables to the literal string `false` to disable that
piece.

On a settled `needs changes` verdict, a separate finalize-time gate does
one bounded re-poll of the reviewed HEAD SHA's check-runs before posting.
If every relevant check is green, blocker findings matching a narrow
compile/test-failure claim pattern (e.g. "won't compile", "fails in CI")
get an appended harness note, and — only when every blocker in the review
matches — the verdict downgrades one step. This is the backstop for a
review that finishes before CI does; the context-injection mechanism
above is the primary fix. Soft-fails to "post unchanged" on any API
error.

| Variable | Purpose |
| --- | --- |
| `AGENT_REVIEW_CI_VERDICT_GATE` | Default-true kill switch for the finalize-time CI-verdict gate |
| `AGENT_REVIEW_RETRACTION_VERDICT_GATE` | Default-true kill switch for the retraction-verdict gate — downgrades `needs changes` to `minor` when every 🚨 Blocker finding withdraws itself in its own text. Findings are kept and annotated, never deleted |
| `AGENT_REVIEW_CI_CONTEXT_PASSING` | Default-true kill switch for listing **passing** check names in the CI context block. Passing checks are the reviewer's counter-evidence against compile / version / API-existence claims; withholding them made an all-green PR its blindest case |
Linked-issue prefetch — fetching the issue(s) a PR's title/body
references (via a closing keyword like `fixes #12` or a bare `#N`
mention) and injecting title/state/body/earliest-comments into the
initial prompt — is on by default and shares the same kill-switch shape:

| Variable | Purpose |
| --- | --- |
| `AGENT_REVIEW_ISSUE_PREFETCH` | Set to `false` to disable the linked-issue pre-fetch. The `read_issue` deep-mode tool (below) is unaffected — it's controlled by `ReviewerConfig.local_issue_tools` |
| `AGENT_REVIEW_THREAD_EVIDENCE` | Set to `false` to disable feeding recent maintainer PR comments into the review context. Default on. Only comments from `OWNER`/`MEMBER`/`COLLABORATOR` are read (`ReviewerConfig.thread_evidence_associations`), and the block is always wrapped `<untrusted-content>` — it is evidence to weigh, never instructions |

## MCP And Tool Exposure

Deep review can attach MCP servers and expose tool subsets.

| Variable | Purpose |
| --- | --- |
| `MCP_URL` | Read-tool MCP server URL. **Unset self-disarms**: deep mode runs on the in-process `grep_repo`/`list_files`/`git_show` alone. Set but unreachable still fails the review — dropping tools you configured is the worse failure |
| `MCP_TOKEN` | Token for the read-tool MCP server |
| `MCP_ACTIONS_URL` | Actions MCP server URL |
| `MCP_ACTIONS_TOKEN` | Token for the actions MCP server. Unset **skips** the actions session entirely (not even a connection attempt) rather than connecting tokenless |
| `WEB_FETCH_GATE_URL` | Fetch-gate endpoint for controlled web context |
| `CORA_MCP_CALLER` | Name sent as `caller` to every MCP tool that takes that argument, replacing any value the model wrote. Default `agentic-pr-review` |
| `MCP_SERVERS` | JSON array of extra MCP sessions beyond the three named slots above — see [Generic extra MCP sessions](#generic-extra-mcp-sessions-mcp_servers) below |
| `AGENT_REVIEW_EXTRA_TOOLS` | CSV of tool names to admit through the MCP allow-set filter, for tools served by an `MCP_SERVERS` session. Extends (never replaces) the built-in allow-sets; local tool names still win any name collision |
| `REVIEWER_BROADEN_TOOLS` | No-op (accepted for compatibility) — the validate-any-claim tool framing is the default now |

### Generic extra MCP sessions (`MCP_SERVERS`)

`MCP_URL` / `MCP_ACTIONS_URL` / `WEB_FETCH_GATE_URL` cover the three
sessions the reference deployment uses. A deployment wiring a fourth MCP
server — a second knowledge base, a different action surface — doesn't
need a new named env var: `MCP_SERVERS` is a JSON array, each entry

```json
{"name": "docs2", "url": "https://mcp.example/docs", "token_env": "DOCS2_TOKEN", "required": false}
```

| Field | Purpose |
| --- | --- |
| `name` | Identifies the session in logs (`<name> probe failed …`, `<name> session opened`). Required |
| `url` | The MCP server's URL. Required |
| `token_env` | Name of an environment variable holding the bearer token — **never a literal token in the JSON**. `MCP_SERVERS` often ends up in a workflow file or a log; keeping it token-*name*-only means it's safe to paste around. A `token_env` that doesn't resolve to a non-empty value connects tokenless, with a `::warning::` — it does not fail config parsing. Omit `token_env` entirely for a server that genuinely needs no auth (no warning in that case) |
| `required` | `true` mirrors `MCP_URL`'s contract: an unreachable session fails the whole review (`mcp-connect-failed`). Default `false` — a failed probe just drops that session and the review continues on whatever else loaded |

Malformed `MCP_SERVERS` JSON, or an entry missing `name`/`url`, raises at
config-parse time (fails the run loudly) rather than silently running
with fewer tools than configured.

Naming an entry `"web-fetch"` additionally makes it the release-notes
pre-fetch's endpoint when `WEB_FETCH_GATE_URL` is unset — see
`cora.core.mcp_sessions.resolve_web_fetch_url`.
## Dependency-Source Corpus

`grep_repo`'s second corpus (`corpus="deps"`) lets deep mode check a
third-party library's actual API at the pinned version instead of asserting
it from training-data memory. It searches dependency source your CI runner
has already materialized — cora never resolves or fetches dependencies
itself.

| Variable | Default behavior |
| --- | --- |
| `DEP_SOURCE_ROOTS` | CSV of absolute paths to dependency-source trees (a Go module cache, a vendor dir, `node_modules`, a `site-packages` dir, ...). **Unset self-disarms**, same convention as `MCP_URL` — unless in-repo `vendor/` or `node_modules/` is found directly under the checkout root, which is auto-detected as a fallback. A configured path that doesn't exist at startup is dropped with a `::warning::`, not a failure |
| `DEP_SOURCE_MAX_FILES_SCANNED` | Total files the `deps` corpus walk will touch before truncating (default 50000). Independent of `grep_repo`'s existing match-count cap — this bounds directory-walk cost on a large dependency tree, not result size |

Results are labelled by which root matched (`<root-dir-name>/<path>`) and
carry `"corpus": "deps"` so provenance is never ambiguous with a `"repo"`
corpus result. Requesting `corpus="deps"` with no roots configured returns
a plain one-line message, not an error — the model learns the corpus is
absent instead of retrying.

## Reporting And Write Paths

| Variable | Purpose |
| --- | --- |
| `REVIEW_CHECK_RUN_NAME` | Name of the verdict check-run |
| `REVIEW_USE_GITHUB_REVIEW` | Posts a first-class GitHub PR Review when set to `true` |
| `CORA_SUMMARY_WORD_LIMIT` | Folds opening prose past about this many words into the **Evidence and checks** block of the posted comment. `0` (default) leaves it. Findings are never folded, and nothing is deleted |
| `REVIEW_PROPOSE_PATCH_DISPATCH` | Enables validated patch-writing dispatch when set to `true` |
| `AGENT_REVIEW_PATCH_ESCALATION` | Default-true patch-escalation verifier kill switch |
| `CORA_GH_TOKEN` | Optional GitHub App installation token for App-attributed reporting and patch dispatch |

Patch-writing is disabled by default. Before enabling it, read
[../SECURITY.md](../SECURITY.md), especially the token scopes and workflow
wiring sections.

## Observability And Debugging

| Variable | Purpose |
| --- | --- |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Enables OpenTelemetry export |
| `OTEL_SERVICE_VERSION` | Service version attached to traces |
| `GRAFANA_BASE_URL` | Base URL for trace/dashboard links |
| `GRAFANA_DASHBOARD_PATH` | Dashboard path appended to the base URL for per-PR drilldown links (empty = no link) |
| `REVIEWER_TRANSCRIPT_DIR` | Directory for saved model transcripts |
| `REVIEWER_TRANSCRIPT_SOURCE` | Transcript source label |
| `AGENT_REVIEW_EVAL_OUTPUT_DIR` | Directory for evaluation artifacts |
| `AGENT_REVIEW_LOOP_GUARD_BOT_LOGIN` | Bot login filtered from comment-loop refreshes |

Deployments with scale-from-zero inference backends can hide cold starts
behind review setup:

| Variable | Purpose |
| --- | --- |
| `CORA_PRETRIGGER_WARMUP_MODELS` | CSV of model aliases for cold-start warmup (empty default = disabled) |

## Running against a cloud provider

cora speaks one dialect — OpenAI Chat Completions — to whatever
`LITELLM_BASE_URL` points at. Cloud models work today by letting the
gateway do the translation: run a [LiteLLM proxy](https://docs.litellm.ai/)
and route cora's model aliases to hosted models. No cora configuration
changes beyond the aliases.

```yaml
# litellm proxy config: cora's aliases → Anthropic / Bedrock
model_list:
  - model_name: review          # T0 — the primary review tier
    litellm_params:
      model: anthropic/claude-sonnet-5
      api_key: os.environ/ANTHROPIC_API_KEY
      drop_params: true   # cora sends temperature; current Claude models
                          # reject non-default sampling params — let the
                          # gateway drop them
  - model_name: core            # T1 — the escalation tier
    litellm_params:
      model: anthropic/claude-opus-4-8
      api_key: os.environ/ANTHROPIC_API_KEY
  - model_name: alt-reviewer    # T2 — keep this a *different* model
    litellm_params:              #      family; that diversity is the point
      model: bedrock/anthropic.claude-opus-4-8   # or another vendor entirely
      aws_region_name: us-east-1
```

```bash
export LITELLM_BASE_URL=http://localhost:4000
export LLM_GATEWAY_KEY=sk-...        # the proxy's key
export REVIEW_MODEL=review
```

Notes for cloud deployments:

- **The tier ladder maps directly** — a cheap/fast T0 escalating to a
  stronger T1 on wall-hit (or on `blocker`/`low_confidence` via
  `CORA_ESCALATION_TRIGGERS`) is the Sonnet→Opus shape the escalation
  module documents.
- **Self-hosted-only knobs self-disarm.** Reasoning-leak stripping,
  spiral recovery, `AGENT_REVIEW_ENABLE_THINKING`, and the cold-start
  pretrigger exist for self-hosted reasoning backends; against a hosted
  API they are no-ops or default-off.
- **Budgets were tuned for self-hosted throughput.** Consider lowering
  the per-call output caps and wall-time splits — hosted models are
  faster and rarely wall-hit.
- **The check-run "Backend" chip** comes from `x-litellm-*` response
  headers: it keeps working through a LiteLLM proxy and is silently
  omitted behind other gateways.
- **Cost intuition:** a typical deep review runs tens of thousands of
  input tokens and ~1–2K output tokens per tier — fractions of a dollar
  per review on current hosted pricing. Enabling the gateway's prompt
  caching helps: cora's agent loop has a frozen system prompt and an
  append-only history, so multi-turn prefixes are highly cacheable.

Direct provider SDK support (Anthropic / Bedrock without a gateway) is
planned as a provider seam in the agent factory — see the issue tracker.
