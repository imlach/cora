# Architecture

cora's public surface is small:

```python
from cora import ReviewerConfig, run_review

result = run_review(ReviewerConfig.from_env())
```

`python -m cora` and the `cora` console script build that config from the
environment and run one review with the default providers.

## Review Flow

At a high level, a run does this:

1. Build `ReviewerConfig` from explicit values or environment variables.
2. Apply trigger policy to decide whether the review can run and at what
   capability level.
3. Gather PR context, including diff, metadata, repository snippets, and
   optional retrieval context.
4. Run the configured model path: quick review, deep tool-loop review,
   continuation, and optional second opinion depending on settings.
5. Strip or suppress unsafe reasoning leakage, parse the verdict, and
   compose the final review body.
6. Report through the configured reporter, normally a GitHub comment
   plus verdict check-run — one comment per review run, with the
   previous run's comment collapsed once the new one is live.

### Incremental re-review

Opt-in, deep mode only (`review/_incremental.py`):

- **Scope.** While assembling context, cora loads the last completed review
  and asks the GitHub compare API for the changes since then, because a CI
  checkout is shallow. Any doubt means a full review.
- **Context.** The next round starts from a compact summary: open findings,
  earlier conclusions and the delta. It does not replay the old message
  history, whose diff and tool results describe the old commit.
- **Gate.** The model reports on each carried finding, but code decides. The
  gate runs last and can only raise the verdict.
- **Save.** State is written once, just before the verdict is published. A
  cancelled or failed run leaves the previous state, so the next delta starts
  at the last completed review. A completed review that cannot be read with
  certainty clears the state, so the next one is full.

The entrypoint treats review verdicts and policy skips as completed runs.
The GitHub comment and check-run carry the review signal; the process exits
nonzero only for hard failures.

## Provider Seams

cora keeps deployment-specific behavior behind replaceable interfaces:

| Seam | Purpose |
| --- | --- |
| `RetrievalProvider` | Supplies extra context, from no-op to local glob/BM25 to TEI/Qdrant retrieval |
| `GitProvider` | Provides read-only repository lookups for tools such as `grep_repo` (content), `list_files` (paths), and `git_show` |
| `Reporter` | Owns side effects such as GitHub comments, check-runs, review comments, and patch suggestions |
| `ReviewStateStore` | Remembers the last completed review for incremental re-review; keeps nothing by default, Redis optional |
| `SecondOpinion` | Optionally runs an independent model and folds verdict disagreement into the final result |

The defaults are a working deployment out of the box; adopters replace
the outer integrations without forking the engine.

## Project Layout

```text
src/cora/
|-- review/        # run_review orchestration phases
|-- core/          # the review engine internals
|-- providers/     # retrieval, git-host, reporter, and review-state seams
|-- prompts/       # packaged default prompts
|-- config.py      # ReviewerConfig dataclass and from_env wiring
|-- result.py      # structured review result
|-- trigger.py     # trigger policy and capability decisions
`-- __main__.py    # python -m cora
```

The `core/` package is implementation detail. Prefer the top-level
`cora` imports for adopter-facing code.

## Security Shape

cora reviews attacker-controlled PR content with a tool-using model. The
important security boundary is capability gating:

- PR content is treated as data, not instructions.
- cora reads diffs and repository content; it does not need to execute PR
  code.
- trigger policy is enforced by default.
- untrusted and fork PRs can be skipped or degraded to comment-only mode.
- patch-writing is off unless `REVIEW_PROPOSE_PATCH_DISPATCH=true`.

The complete threat model and workflow guidance live in
[../SECURITY.md](../SECURITY.md).
