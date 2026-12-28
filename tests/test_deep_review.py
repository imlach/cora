"""Smoke tests for `agent_review/deep_review.py`.

Covers:
  - `_make_pydantic_ai_local_tools` returns Tool instances with the
    expected `grep_repo` + `git_show` names
  - `_probe_mcp_server` returns False on an unreachable URL
  - `_PydanticAIUsageAdapter` maps `request_tokens` /
    `response_tokens` onto `prompt_tokens` / `completion_tokens`
    (Budget interface parity)

`deep_review_call` itself isn't covered here — it needs a working
LLM endpoint + MCP server. Live coverage is the
`reviewer-pipeline-eval` workflow against the eval corpus.
"""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("pydantic_ai")
pytest.importorskip("pydantic_ai.mcp")


def test_local_tools_have_expected_names():
    """The Pydantic-AI Tool wrappers expose the same `grep_repo` /
    `git_show` names as the MCP-server originals, so the model's
    learned tool use carries over from when those were MCP-only.
    `list_files` is local-only (cora #36) — it has no MCP twin."""
    from cora.core.deep_review import _make_pydantic_ai_local_tools

    tools = _make_pydantic_ai_local_tools(tool_arg_defaults=None)
    names = sorted(t.name for t in tools)
    assert names == ["git_show", "grep_repo", "list_files"]


def test_local_tools_callable_returns_handler_output(tmp_path, monkeypatch):
    """The Tool wrappers should dispatch to the underlying
    `local_grep_repo` / `local_git_show` handlers — adapter layer is
    intentionally thin (typed args → dict → handler)."""
    # Redirect REPO_ROOT so the test doesn't grep the real repo.
    (tmp_path / "needle.txt").write_text("haystack-marker\n")
    monkeypatch.setattr("cora.core.config.REPO_ROOT", tmp_path)
    # repo_tools captures REPO_ROOT at import time via `from ... import REPO_ROOT`,
    # so patch its module-level reference too.
    monkeypatch.setattr("cora.core.repo_tools.REPO_ROOT", tmp_path)

    from cora.core.deep_review import _make_pydantic_ai_local_tools

    tools = _make_pydantic_ai_local_tools(tool_arg_defaults=None)
    grep_tool = next(t for t in tools if t.name == "grep_repo")

    # `Tool.function` is the wrapped async callable; invoke directly.
    result = asyncio.run(grep_tool.function(pattern="haystack-marker"))
    assert "haystack-marker" in result
    assert "needle.txt" in result


@pytest.mark.parametrize("path", [None, "example.txt"])
def test_git_show_rejects_option_shaped_ref_before_git(path, monkeypatch):
    from cora.core.deep_review import _make_pydantic_ai_local_tools

    def unexpected_git(*args, **kwargs):
        pytest.fail("git_show passed an invalid ref to Git")

    monkeypatch.setattr("cora.core.repo_tools.subprocess.run", unexpected_git)
    tools = _make_pydantic_ai_local_tools(tool_arg_defaults=None)
    git_show = next(tool for tool in tools if tool.name == "git_show")

    result = asyncio.run(git_show.function(ref="--invalid-revision", path=path))

    assert result.startswith("ERROR: git_show: ref must be")


def test_grep_repo_tool_defaults_corpus_to_repo():
    """The `corpus` param is new; a caller that omits it (every existing
    tool-schema caller, and the model before it learns the new param)
    must keep getting `corpus="repo"` results, unchanged."""
    from cora.core.deep_review import _make_pydantic_ai_local_tools
    from cora.providers.git import GitProvider

    captured: list[dict] = []

    class _SpyGit(GitProvider):
        def grep_repo(self, args: dict) -> str:
            captured.append(args)
            return "OUT"

        def git_show(self, args: dict) -> str:
            return "OUT"

    tools = _make_pydantic_ai_local_tools(None, git_provider=_SpyGit())
    grep_tool = next(t for t in tools if t.name == "grep_repo")
    asyncio.run(grep_tool.function(pattern="x"))
    assert captured[0]["corpus"] == "repo"


def test_grep_repo_tool_threads_corpus_param_through():
    from cora.core.deep_review import _make_pydantic_ai_local_tools
    from cora.providers.git import GitProvider

    captured: list[dict] = []

    class _SpyGit(GitProvider):
        def grep_repo(self, args: dict) -> str:
            captured.append(args)
            return "OUT"

        def git_show(self, args: dict) -> str:
            return "OUT"

    tools = _make_pydantic_ai_local_tools(None, git_provider=_SpyGit())
    grep_tool = next(t for t in tools if t.name == "grep_repo")
    asyncio.run(grep_tool.function(pattern="x", corpus="deps"))
    assert captured[0]["corpus"] == "deps"


def test_grep_repo_dedup_treats_different_corpus_as_a_distinct_call():
    """The duplicate-call guard keys on the full call signature —
    `corpus="repo"` and `corpus="deps"` with the same pattern are two
    different questions, not a repeat."""
    from cora.core.deep_review import _make_pydantic_ai_local_tools
    from cora.providers.git import GitProvider

    class _SpyGit(GitProvider):
        def grep_repo(self, args: dict) -> str:
            return f"OUT:{args['corpus']}"

        def git_show(self, args: dict) -> str:
            return "OUT"

    tools = _make_pydantic_ai_local_tools(None, git_provider=_SpyGit())
    grep_tool = next(t for t in tools if t.name == "grep_repo")
    first = asyncio.run(grep_tool.function(pattern="x", corpus="repo"))
    second = asyncio.run(grep_tool.function(pattern="x", corpus="deps"))
    assert first == "OUT:repo"
    assert second == "OUT:deps"  # not a "duplicate call" stub


def test_probe_mcp_server_returns_false_on_unreachable():
    """Probe should soft-fail to False on a connection error — the
    legacy `open_optional_mcp_session` did the same. Used to gate
    optional MCP servers before adding them to the toolsets list."""
    from cora.core.deep_review import _probe_mcp_server

    captured: list[str] = []

    def log(msg: str) -> None:
        captured.append(msg)

    # Port 1 is reserved and unreachable on any sane host; the probe
    # should hit a connection error quickly. If the loopback stack
    # disagrees the test might hang on connect timeout — pydantic-ai
    # defaults to a 5s timeout, well inside pytest's default 60s.
    result = asyncio.run(
        _probe_mcp_server(
            "http://127.0.0.1:1/mcp",
            {"Authorization": "Bearer test"},
            "test-server",
            log,
        )
    )
    assert result is False
    # Log line carries the failure reason so the GHA log shows why a
    # toolset was dropped — same UX as the legacy `::warning::` path.
    assert any("test-server probe failed" in line for line in captured)


def test_pydantic_ai_usage_adapter_maps_field_names():
    """Pydantic-AI exposes `request_tokens` / `response_tokens` /
    `total_tokens`; Budget reads OpenAI's `prompt_tokens` /
    `completion_tokens` / `total_tokens`. Adapter shim bridges the
    field-name mismatch — same shape as the quick-mode adapter."""
    from cora.core.deep_review import _PydanticAIUsageAdapter

    class FakeUsage:
        request_tokens = 100
        response_tokens = 50
        total_tokens = 150

    adapted = _PydanticAIUsageAdapter(FakeUsage())
    assert adapted.prompt_tokens == 100
    assert adapted.completion_tokens == 50
    assert adapted.total_tokens == 150


def test_pydantic_ai_usage_adapter_handles_missing_fields():
    """If the framework ever omits a field (e.g. an error path returns
    a partial usage object), the adapter should default to 0 rather
    than raising — Budget tracking is soft-fail."""
    from cora.core.deep_review import _PydanticAIUsageAdapter

    class EmptyUsage:
        pass

    adapted = _PydanticAIUsageAdapter(EmptyUsage())
    assert adapted.prompt_tokens == 0
    assert adapted.completion_tokens == 0
    assert adapted.total_tokens == 0
