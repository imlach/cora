"""The posted layout: the `**Checked:**` list is folded, findings never are,
and nothing that reads the model's text changes."""

from __future__ import annotations

import pytest

from cora.config import ReviewerConfig
from cora.core.budget import Budget
from cora.core.incremental import Finding, parse_findings, summary_of
from cora.core.layout import fold_detail, split_checked
from cora.core.leak import detect_blocker, parse_verdict_from_body
from cora.core.prompt import load_system_prompt
from cora.core.propose_patch import parse_propose_patch_directive
from cora.core.summary import make_review_comment
from cora.providers import GitHubReporter, Reporter

OPENING = "Adds a retry to the upload. It is safe to merge."
CONCERN = "- ⚠️ **Concern:** `a.py:4` — A slow upload is sent twice. Pass the request id."
CHECKED = "- `retry()` is only called from `upload()`."
FOLD = "<details><summary>Evidence and checks (agents: open this)</summary>"


def _review(verdict="🟡 minor", opening=OPENING, findings=CONCERN, checked=CHECKED):
    parts = [verdict, opening]
    if findings:
        parts.append(f"**Findings:**\n{findings}")
    if checked:
        parts.append(f"**Checked:**\n{checked}")
    return "\n\n".join(parts)


def test_checked_is_folded_after_the_findings():
    body = _review()
    assert fold_detail(body) == (
        f"🟡 minor\n\n{OPENING}\n\n**Findings:**\n{CONCERN}\n\n"
        f"{FOLD}\n\n{CHECKED}\n\n</details>"
    )


@pytest.mark.parametrize(
    "body",
    [
        _review(checked=""),
        "🟢 looks good",
        "",
        "🟢 looks good\n\n```\n**Checked:**\n- quoted\n```",
        _review(verdict="🟢 looks good", opening="Long. " * 80, checked=""),
    ],
)
def test_nothing_to_fold_is_byte_for_byte(body):
    assert fold_detail(body) == body


@pytest.mark.parametrize(
    "section",
    [
        "- 🚨 **Blocker:** `a.py:4` — it crashes.",
        "- ⚠️ sent twice",
        "- ℹ️ **Note:** the cache is cold",
        "- Blocker: it crashes on start",
        "- **Concern** — sent twice",
        "- ok\n\n- 🚨 **Blocker:** `a.py:4` — after a gap",
        "- ok\n```json propose_patch\n{}\n```\n- 🚨 late",
    ],
)
def test_a_section_that_could_hold_a_finding_stays_open(section):
    body = _review(checked=section)
    folded = fold_detail(body)
    for line in section.splitlines():
        head, _, _ = folded.partition(FOLD)
        if any(mark in line for mark in ("🚨", "⚠️", "ℹ️", "Blocker", "Concern")):
            assert line in head


@pytest.mark.parametrize("verdict", ["🟢 looks good", "🟡 minor", "🔴 needs changes"])
def test_verdict_and_blocker_reading_survive_the_fold(verdict):
    blocker = "- 🚨 **Blocker:** `a.py:4` — Start fails. Restore the key."
    findings = blocker if verdict.startswith("🔴") else CONCERN
    body = _review(verdict=verdict, findings=findings)
    folded = fold_detail(body)
    assert folded.split("\n")[0] == verdict
    assert findings in folded.partition(FOLD)[0]
    assert parse_verdict_from_body(folded) == parse_verdict_from_body(body)
    assert detect_blocker(folded) == detect_blocker(body)


@pytest.mark.parametrize(
    "appendix",
    [
        "\n\n---\n\n<details>\n<summary>T2 (m) said: click to expand</summary>\n\nx\n\n</details>\n",
        "\n\n---\n\n**Second opinion (`m`), unfinished:**\n\n- 🚨 **Blocker:** x",
        "\n\n---\n\n💡 **1 inline suggestion(s):** see the tab.",
        "\n\n---\n\n⚠️ _Edit rejected: no match._",
        "\n\n---\n\n_T2 alt-reviewer (`m`) noted nits on the patch._",
    ],
)
def test_appendices_stay_below_the_fold_unchanged(appendix):
    folded = fold_detail(_review() + appendix)
    assert folded.endswith(f"{CHECKED}\n\n</details>{appendix}")


def test_patch_directive_after_the_list_still_parses():
    body = _review() + '\n\n```json propose_patch\n{"title": "t"}\n```'
    cleaned, directive = parse_propose_patch_directive(body)
    assert directive == {"title": "t"}
    assert CHECKED in fold_detail(cleaned).partition(FOLD)[2]


# ── Long opening (opt-in) ────────────────────────────────────────────

LONG = (
    "Adds a retry to the upload, and it is safe to merge. "
    "I verified `retry()` against `upload.py`. The signature of `send()` is unchanged. "
    "CI is green on the head commit."
)


def test_long_opening_is_kept_by_default():
    assert LONG in fold_detail(_review(opening=LONG)).partition(FOLD)[0]


def test_long_opening_moves_into_the_fold_and_loses_nothing():
    folded = fold_detail(_review(opening=LONG), summary_word_limit=12)
    head, _, rest = folded.partition(FOLD)
    assert head == (
        "🟡 minor\n\nAdds a retry to the upload, and it is safe to merge.\n\n"
        f"**Findings:**\n{CONCERN}\n\n"
    )
    for sentence in ("I verified `retry()` against `upload.py`.", "CI is green", CHECKED):
        assert sentence in rest


def test_engine_paragraphs_are_never_moved():
    notes = "_(harness note: verdict raised.)_\n\n**Still open from earlier reviews:**\n- F"
    body = _review(opening=f"{notes}\n\n{LONG}")
    head = fold_detail(body, summary_word_limit=12).partition(FOLD)[0]
    assert notes in head and "CI is green" not in head


@pytest.mark.parametrize(
    "body",
    [
        # The opening is the only reason given for the verdict.
        _review(opening=LONG, findings="", checked=""),
        _review(verdict="🔴 needs changes", opening=LONG, checked=""),
        _review(opening=f"⚠️ **Review cut short** because x.\n\n{LONG}", checked=""),
        # The tail carries a finding outside the list.
        _review(opening=LONG + " Blocker: the key is gone.", checked=""),
    ],
)
def test_opening_that_may_explain_the_verdict_stays(body):
    assert fold_detail(body, summary_word_limit=12) == body


def test_comment_is_folded_and_the_reporter_takes_the_limit():
    cfg = ReviewerConfig(repo="o/r", pr_number="1", summary_word_limit=12)
    reporter = Reporter.from_config(cfg)
    assert isinstance(reporter, GitHubReporter) and reporter.summary_word_limit == 12
    budget = Budget(max_input=1, max_output=1, max_iterations=1)
    comment = make_review_comment(
        "m", _review(opening=LONG), budget, 1.0, None, summary_word_limit=12
    )
    assert comment.index(CONCERN) < comment.index(FOLD) < comment.index("I verified")
    assert comment.rindex("</details>") < comment.index("mode: <code>")


def test_env_sets_the_limit(monkeypatch):
    monkeypatch.setenv("CORA_SUMMARY_WORD_LIMIT", "60")
    assert ReviewerConfig.from_env().summary_word_limit == 60


# ── Readers of the model's text ──────────────────────────────────────


def test_incremental_reads_findings_past_the_checked_list():
    text = _review(verdict="", findings=CONCERN).lstrip()
    found = parse_findings(text, clean=False)
    assert found == (
        Finding("concern", "`a.py:4` — A slow upload is sent twice. Pass the request id."),
    )
    assert summary_of(text) == f"{OPENING} {CHECKED}"


def test_incremental_still_rejects_unlisted_findings():
    text = _review(verdict="", findings="", checked="- the upload is sent twice")
    assert parse_findings(text, clean=False) is None


def test_long_evidence_is_kept_for_the_next_review():
    checked = "\n".join(f"- Finding {n}: `a.py:{n}` " + "x" * 150 for n in range(1, 11))
    kept = summary_of(_review(checked=checked))
    assert OPENING in kept and "Finding 10: `a.py:10`" in kept


def test_checked_heading_cannot_retract_a_blocker():
    body = (
        "🟡 minor\n\n**Findings:**\n- 🚨 **Blocker:** `a.py:4` — Start fails.\n"
        "**Checked:** the earlier report was a false alarm."
    )
    assert detect_blocker(body)


@pytest.mark.parametrize("mode", ["deep", "quick"])
def test_packaged_prompts_ask_for_the_layout_the_engine_reads(mode):
    blocks = [b.strip() for b in load_system_prompt(None, mode=mode).split("```")[1::2]]
    template = next(b for b in blocks if b.startswith("🟢 looks good\n\n<"))
    assert "**Findings:**" in template
    main, checked = split_checked(template)
    assert checked and "**Checked:**" not in main
    assert len(parse_findings(main.partition("\n")[2], clean=False)) == 2
