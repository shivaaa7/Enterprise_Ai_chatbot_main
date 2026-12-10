import json
import logging

import pytest

from research_assistant.mcp import (
    InProcessMCPTransport,
    MCPClient,
    MCPClientError,
    MCPServer,
    MCPServerInfo,
    MCPToolDefinition,
    MCPToolRegistry,
)


def make_server() -> MCPServer:
    registry = MCPToolRegistry()
    registry.register(
        MCPToolDefinition(
            name="context_echo",
            description="Return the request context",
            inputSchema={"type": "object"},
        ),
        lambda args, context: {
            "values": context.values,
            "session_id": context.session_id,
            "user_id": context.user_id,
        },
    )
    return MCPServer(MCPServerInfo(name="test-server", version="1.0"), registry)


def test_client_connects_and_discovers_tools() -> None:
    client = MCPClient.connect_in_process(make_server())

    assert client.protocol_version == "2024-11-05"
    assert client.server_info == {"name": "test-server", "version": "1.0"}
    assert [tool.name for tool in client.discover_tools()] == ["context_echo"]
    client.close()


def test_client_shares_context_and_invokes_tool() -> None:
    client = MCPClient.connect_in_process(make_server())

    context = client.share_context(
        "session-1",
        {"request": "sales", "trace_id": "trace-1"},
        user_id="user-1",
    )
    result = client.invoke_tool("context_echo")

    assert context.session_id == "session-1"
    assert result.is_error is False
    payload = json.loads(result.content[0].text)
    assert payload == {
        "session_id": "session-1",
        "user_id": "user-1",
        "values": {"request": "sales", "trace_id": "trace-1"},
    }
    client.close()


def test_client_rejects_operations_before_connect() -> None:
    client = MCPClient(InProcessMCPTransport(make_server()))
    with pytest.raises(MCPClientError, match="not connected"):
        client.discover_tools()


def test_client_emits_structured_operation_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="research_assistant.mcp.client")
    client = MCPClient.connect_in_process(make_server())
    client.discover_tools()
    client.close()

    events = [json.loads(record.message)["event"] for record in caplog.records]
    assert "mcp.client.connected" in events
    assert "mcp.client.tools_discovered" in events
    assert "mcp.client.closed" in events
