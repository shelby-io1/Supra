"""Spec-compliant JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio.

Run directly with:
    python -m mcp_server.server
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .tools import SupraToolRegistry, ToolError

PROTOCOL_VERSION = "2024-11-05"


class MCPServer:
    """Handles MCP JSON-RPC 2.0 requests (initialize, tools/list, tools/call, ping)."""

    def __init__(self, registry: Optional[SupraToolRegistry] = None) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        self.registry = registry or SupraToolRegistry(repo_root=repo_root)

    def handle_request(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = message.get("id")
        method = message.get("method", "")
        params = message.get("params") or {}

        # JSON-RPC notifications have no id and expect no response
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "supra-mcp-server", "version": "0.1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.registry.list_tools()}
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments") or {}
                try:
                    output = self.registry.call_tool(tool_name, tool_args)
                    result = {
                        "content": [
                            {"type": "text", "text": json.dumps(output, indent=2, ensure_ascii=False)}
                        ],
                        "isError": False,
                    }
                except ToolError as exc:
                    result = {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }

    def serve_stdio(self) -> None:
        """Read newline-delimited JSON-RPC 2.0 messages from stdin and write responses to stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue

            resp = self.handle_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    MCPServer().serve_stdio()
