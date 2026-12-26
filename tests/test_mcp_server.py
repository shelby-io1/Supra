"""Unit tests for Supra's custom JSON-RPC 2.0 Model Context Protocol (MCP) server."""

from __future__ import annotations

import json
from pathlib import Path

from backend.evals import RAGEvalRunner
from backend.rag import RAGPipeline
from mcp_server import MCPServer, SupraToolRegistry


def test_mcp_initialize_and_tools_list(tmp_path: Path) -> None:
    rag = RAGPipeline(index_dir=tmp_path / "rag_index")
    ev = RAGEvalRunner(rag=rag, eval_dir=tmp_path / "rag_evals")
    repo_root = Path(__file__).resolve().parent.parent
    server = MCPServer(registry=SupraToolRegistry(repo_root=repo_root, rag=rag, eval_runner=ev))

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "supra-mcp-server"
    assert "tools" in init_resp["result"]["capabilities"]

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "rag_search",
        "rag_list_documents",
        "rag_run_eval",
        "repo_list_files",
        "repo_read_file",
        "repo_search_code",
        "github_list_issues",
        "github_get_issue",
    }.issubset(tool_names)


def test_mcp_tool_calls_and_path_sandbox(tmp_path: Path) -> None:
    rag = RAGPipeline(index_dir=tmp_path / "rag_index")
    ev = RAGEvalRunner(rag=rag, eval_dir=tmp_path / "rag_evals")
    repo_root = Path(__file__).resolve().parent.parent
    server = MCPServer(registry=SupraToolRegistry(repo_root=repo_root, rag=rag, eval_runner=ev))

    # 1. List repo files
    resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "repo_list_files", "arguments": {"subdir": "mcp_server"}},
        }
    )
    assert resp is not None and resp["result"]["isError"] is False
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert "mcp_server/server.py" in payload["files"]

    # 2. Read file inside repo
    read_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "repo_read_file",
                "arguments": {"path": "README.md", "start_line": 1, "end_line": 5},
            },
        }
    )
    assert read_resp is not None and read_resp["result"]["isError"] is False
    read_payload = json.loads(read_resp["result"]["content"][0]["text"])
    assert "Supra" in read_payload["content"]

    # 3. Path traversal must be rejected
    bad_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "repo_read_file", "arguments": {"path": "../../Windows/win.ini"}},
        }
    )
    assert bad_resp is not None and bad_resp["result"]["isError"] is True
    assert "Access denied" in bad_resp["result"]["content"][0]["text"]

    # 4. Run 5-question RAG eval via MCP tool
    eval_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "rag_run_eval", "arguments": {"limit": 5, "mode": "bm25"}},
        }
    )
    assert eval_resp is not None and eval_resp["result"]["isError"] is False
    eval_payload = json.loads(eval_resp["result"]["content"][0]["text"])
    assert eval_payload["num_questions"] == 5
    assert eval_payload["recall_at_k"] >= 0.8
