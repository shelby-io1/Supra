"""Unit tests for Supra's Actionable AI Agent (ReAct loop over MCP tools)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from backend.agent import SupraAgent
from backend.evals import RAGEvalRunner
from backend.rag import RAGPipeline
from mcp_server.tools import SupraToolRegistry


def test_agent_multi_step_tool_loop_and_final_answer(tmp_path: Path) -> None:
    rag = RAGPipeline(index_dir=tmp_path / "rag_index")
    ev = RAGEvalRunner(rag=rag, eval_dir=tmp_path / "rag_evals")
    repo_root = Path(__file__).resolve().parent.parent
    registry = SupraToolRegistry(repo_root=repo_root, rag=rag, eval_runner=ev)

    scripted_turns = [
        json.dumps(
            {
                "thought": "First list the files in backend/agent to inspect the agent code.",
                "action": "repo_list_files",
                "arguments": {"subdir": "backend/agent"},
            }
        ),
        json.dumps(
            {
                "thought": "Now read backend/agent/runner.py lines 1-20.",
                "action": "repo_read_file",
                "arguments": {"path": "backend/agent/runner.py", "start_line": 1, "end_line": 20},
            }
        ),
        json.dumps(
            {
                "thought": "I have inspected the agent code and can now summarize.",
                "final_answer": "SupraAgent lives in backend/agent/runner.py and executes MCP tools in a bounded ReAct loop.",
            }
        ),
    ]
    call_idx = {"i": 0}

    def fake_chat(messages: List[Dict[str, str]], model: str, temperature: float) -> Dict[str, Any]:
        idx = call_idx["i"]
        call_idx["i"] += 1
        return {"content": scripted_turns[idx], "model": model}

    agent = SupraAgent(registry=registry, chat_fn=fake_chat)
    res = agent.run(task="Explain where SupraAgent lives", chat_model="llama3.2", max_steps=5)

    assert res["steps_taken"] == 3
    assert res["trace"][0]["tool"] == "repo_list_files"
    assert res["trace"][0]["ok"] is True
    assert "backend/agent/runner.py" in res["trace"][0]["observation"]
    assert res["trace"][1]["tool"] == "repo_read_file"
    assert res["trace"][1]["ok"] is True
    assert res["trace"][2]["tool"] is None
    assert "SupraAgent" in res["final_answer"]
