"""cora sets `caller` on MCP tool calls; the model's value never wins."""

from __future__ import annotations

import asyncio

import pytest

from cora.core import config as _c
from cora.core.agent import AgentConfig, make_review_agent


def _calls_seen(tool: str, model_args: dict, **config) -> list[dict]:
    """Run one model tool call through the factory's MCP toolset against
    an in-memory server, returning the arguments the server received."""
    from fastmcp.client import Client
    from fastmcp.client.transports import FastMCPTransport
    from mcp.server.fastmcp import FastMCP
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    seen: list[dict] = []
    server = FastMCP("gate")

    @server.tool()
    def web_fetch_doc(url: str, caller: str = "unknown") -> str:
        seen.append({"url": url, "caller": caller})
        return "ok"

    @server.tool()
    def read_note(note_id: str) -> str:
        seen.append({"note_id": note_id})
        return "ok"

    agent = make_review_agent(
        AgentConfig(
            endpoint_base_url="http://litellm.test/v1",
            api_key="dummy",
            model_alias="review",
            system_prompt="test",
            mcp_servers=[("http://mcp.test/mcp", {})],
            **config,
        )
    )
    toolset = next(t for t in agent.toolsets if hasattr(t, "stamped_args"))
    toolset.client = Client(FastMCPTransport(server))

    def respond(messages, _info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool, model_args)])
        return ModelResponse(parts=[TextPart("done")])

    async def run():
        with agent.override(model=FunctionModel(respond)):
            await agent.run("review")

    asyncio.run(run())
    return seen


@pytest.mark.parametrize("model_args", [{}, {"caller": "agent-canary"}])
def test_cora_sets_caller(model_args):
    seen = _calls_seen("web_fetch_doc", {"url": "u", **model_args})
    assert seen == [{"url": "u", "caller": _c.DEFAULT_MCP_CALLER}]


def test_configured_caller_wins_over_model():
    seen = _calls_seen(
        "web_fetch_doc",
        {"url": "u", "caller": "x"},
        tool_arg_defaults={"caller": "my-bot"},
    )
    assert seen == [{"url": "u", "caller": "my-bot"}]


def test_tool_without_caller_argument_gets_nothing_extra():
    # A strict server would reject an unexpected `caller`.
    assert _calls_seen("read_note", {"note_id": "a"}) == [{"note_id": "a"}]
