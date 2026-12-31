"""Layout of the posted review: what a person reads first, what is folded.

The packaged prompts ask for a verdict line, a short opening, the findings and
a `**Checked:**` list. A person skims what is above the list; the list is for
the agent that fixes the findings (evidence, what was and was not checked). The
posted comment folds it, at the end of the review. It can also fold the tail of
an opening that ran long (`summary_word_limit`, off by default).

Only the posted comment changes. Blocker detection, the verdict gates,
incremental state, patch dispatch and `ReviewResult.body` keep the model's own
text. `core/incremental.py` uses the same `split_checked`, so both agree on
what the section is.

Failure mode guarded: hiding a finding. Text with a severity mark, a blocker or
concern label or a patch directive is never folded, nor is an opening that may
be the only explanation of a verdict. Nothing is deleted.
"""

from __future__ import annotations

import re

from cora.core.config import VERDICT_GLYPHS, VERDICT_WORDS
from cora.core.leak import _verdict_line_re, parse_verdict_from_body

FOLD_TITLE = "Evidence and checks (agents: open this)"
_HEADING_RE = re.compile(r"\*\*Checked(?::\*\*|\*\*:)[ \t]*(.*)")
_LIST_RE = re.compile(r"[ \t]*(?:[-*+]|\d+[.)])[ \t]")
# An unindented line starting like this is not part of a Checked list.
_ENDS_SECTION = ("```", "~~~", "---", "<", "**", "#", "_", "🔄")
_FINDING_SIGN_RE = re.compile(
    r"🚨|⚠|ℹ|propose_patch|\b(?:blocker|concern)s?\**[ \t]*:"
    r"|^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?\**(?:blocker|concern)\b",
    re.IGNORECASE | re.MULTILINE,
)
_FINDING_LINE_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+\**[ \t]*(🚨|⚠|ℹ)", re.MULTILINE)
# What the engine appends below a review: a second opinion or a patch outcome.
_APPENDIX_RE = re.compile(
    r"\n+---\n\n(?=<details>\n<summary>|\*\*Second opinion|💡|📦|⚠️ _|_T2 |_Escalation )"
)
_NOT_PROSE = ("_", "**", ">", "#", "|", "<", "---", "🔄", "⚠", "🚨", "ℹ")
# A sentence end that is followed by what looks like the next sentence.
_SENTENCE_END_RE = re.compile(r"[.!?][)\"']?(?=\s+[A-Z`(\"'])")


def _section_end(lines: list[str], start: int, *, has_text: bool) -> int:
    """The index after the last line of the section headed at `start`."""
    end = start + 1
    gap = False
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if not line.strip():
            gap = True
            continue
        if not (_LIST_RE.match(line) or line[0] in " \t") and (
            (gap and has_text) or line.startswith(_ENDS_SECTION)
        ):
            break
        has_text, gap, end = True, False, i + 1
    return end


def split_checked(body: str) -> tuple[str, str]:
    """`(body without its Checked sections, their content)`. A section that
    could hold a finding stays in the body."""
    lines = body.split("\n")
    kept: list[str] = []
    checked: list[str] = []
    fenced = False
    i = 0
    while i < len(lines):
        match = None if fenced else _HEADING_RE.match(lines[i])
        if not match:
            fenced ^= lines[i].startswith("```")
            kept.append(lines[i])
            i += 1
            continue
        end = _section_end(lines, i, has_text=bool(match[1]))
        section = "\n".join([match[1], *lines[i + 1 : end]]).strip()
        if section and not _FINDING_SIGN_RE.search(section):
            checked.append(section)
        else:
            kept.extend(lines[i:end])
        i = end
    if not checked:
        return body, ""
    return "\n".join(kept), "\n".join(checked)


def _is_prose(paragraph: str) -> bool:
    return not paragraph.lstrip("\n").startswith(_NOT_PROSE) and not any(
        _LIST_RE.match(line) for line in paragraph.split("\n")
    )


def _sentence_cut(paragraph: str, budget: int, *, must_keep: bool) -> int:
    """Where to cut `paragraph` so about `budget` words stay, at a sentence
    end outside inline code. `must_keep` keeps at least the first sentence."""
    ends = [
        m.end()
        for m in _SENTENCE_END_RE.finditer(paragraph)
        if paragraph[: m.end()].count("`") % 2 == 0
    ]
    fitting = [end for end in ends if len(paragraph[:end].split()) <= budget]
    if fitting:
        return fitting[-1]
    if not must_keep:
        return 0
    return ends[0] if ends else len(paragraph)


def _explained_by_findings(head: str) -> bool:
    """True when folding opening text cannot take away the reason for the
    verdict: a clean review, or one that lists a finding of that severity."""
    if "Review cut short" in head:
        return False
    verdict = parse_verdict_from_body(head)
    if verdict == VERDICT_WORDS[0]:
        return True
    marks = set(_FINDING_LINE_RE.findall(head))
    if verdict == VERDICT_WORDS[2]:
        return "🚨" in marks
    return verdict == VERDICT_WORDS[1] and bool(marks)


def _trim_opening(head: str, limit: int) -> tuple[str, str]:
    """`(head, moved)`: opening prose beyond about `limit` words is moved."""
    verdict_line = _verdict_line_re(VERDICT_GLYPHS, VERDICT_WORDS).search(head)
    if not verdict_line or not _explained_by_findings(head):
        return head, ""
    start = head.find("\n", verdict_line.end())
    if start < 0:
        return head, ""
    findings = head.find("\n**Findings:**", start)
    stop = len(head) if findings < 0 else findings
    opening = head[start:stop]
    if "```" in opening:
        return head, ""
    kept: list[str] = []
    moved: list[str] = []
    used = 0
    for paragraph in re.split(r"\n[ \t]*\n", opening.strip("\n")):
        if not _is_prose(paragraph):
            kept.append(paragraph)
        elif moved:
            moved.append(paragraph)
        elif used + len(paragraph.split()) <= limit:
            kept.append(paragraph)
            used += len(paragraph.split())
        else:
            cut = _sentence_cut(paragraph, limit - used, must_keep=not used)
            if first := paragraph[:cut].rstrip():
                kept.append(first)
                used = limit
            if rest := paragraph[cut:].strip():
                moved.append(rest)
    overflow = "\n\n".join(moved)
    if not overflow or _FINDING_SIGN_RE.search(overflow):
        return head, ""
    parts = [head[:start].rstrip(), *kept]
    return "\n\n".join(p for p in parts if p) + "\n" + head[stop:], overflow


def fold_detail(body: str, *, summary_word_limit: int = 0) -> str:
    """The review as posted. Unchanged when there is nothing to fold."""
    appendix = _APPENDIX_RE.search(body)
    cut = appendix.start() if appendix else len(body)
    head, tail = body[:cut], body[cut:]
    head, checked = split_checked(head)
    overflow = ""
    if summary_word_limit > 0:
        head, overflow = _trim_opening(head, summary_word_limit)
    folded = "\n\n".join(text for text in (overflow, checked) if text)
    if not folded:
        return body
    return (
        f"{head.rstrip()}\n\n<details><summary>{FOLD_TITLE}</summary>\n\n"
        f"{folded}\n\n</details>{tail}"
    )
