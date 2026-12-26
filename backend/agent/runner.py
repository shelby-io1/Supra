"""ReAct / tool-calling Actionable AI Agent built on top of Supra's MCP tool registry."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional

from backend.ollama_client import ollama_chat
from mcp_server.tools import SupraToolRegistry, ToolError

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from raw model output or fenced code block."""
    cleaned = text.strip()
    if not cleaned:
        return None

    match = _JSON_BLOCK_RE.search(cleaned)
    candidates = [match.group(1)] if match else []
    candidates.append(cleaned)

    # Also try slicing from first '{' to last '}'
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        candidates.append(cleaned[first : last + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _build_system_prompt(tools: List[Dict[str, Any]]) -> str:
    tool_lines = []
    for t in tools:
        schema_str = json.dumps(t.get("inputSchema", {}), separators=(",", ":"))
        tool_lines.append(f"- {t['name']}: {t['description']}\n  schema: {schema_str}")
    tools_catalog = "\n".join(tool_lines)

    return (
        "You are Supra Agent, an actionable AI engineering assistant that solves real tasks "
        "(such as reading GitHub issues, inspecting code, running RAG evaluations, and proposing concrete code fixes).\n\n"
        "You have access to the following MCP tools:\n"
        f"{tools_catalog}\n\n"
        "INSTRUCTIONS:\n"
        "On EVERY turn, respond with ONLY a single valid JSON object (no extra prose outside JSON):\n"
        "1. To call a tool:\n"
        '   {"thought": "brief reasoning", "action": "tool_name", "arguments": { ... }}\n'
        "2. When you have enough evidence to answer or propose a fix:\n"
        '   {"thought": "brief summary", "final_answer": "your clear, actionable response with file paths / code fixes"}\n\n'
        "Always inspect real files/issues with tools before proposing fixes. Never invent file contents."
    )


class SupraAgent:
    """Executes multi-step tool-calling workflows using local Ollama and MCP tools."""

    def __init__(
        self,
        registry: SupraToolRegistry,
        chat_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.registry = registry
        self.chat_fn = chat_fn or ollama_chat

    def run(
        self,
        task: str,
        chat_model: str = "llama3.2",
        max_steps: int = 6,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        task_clean = task.strip()
        if not task_clean:
            raise ValueError("Task cannot be empty.")

        max_steps = max(1, min(int(max_steps), 10))
        tools = self.registry.list_tools()
        system_prompt = _build_system_prompt(tools)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Task: {task_clean}"},
        ]

        trace: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        final_answer: Optional[str] = None
        used_model = chat_model

        for step_idx in range(1, max_steps + 1):
            step_t0 = time.perf_counter()
            llm_resp = self.chat_fn(
                messages=messages,
                model=chat_model,
                temperature=temperature,
            )
            used_model = str(llm_resp.get("model", chat_model))
            raw_content = str(llm_resp.get("content", "")).strip()
            parsed = _extract_json_object(raw_content)

            if parsed is None:
                # Model answered directly in natural language
                final_answer = raw_content
                trace.append(
                    {
                        "step": step_idx,
                        "thought": "Returned direct response.",
                        "tool": None,
                        "arguments": None,
                        "ok": True,
                        "observation": "",
                        "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 2),
                    }
                )
                break

            thought = str(parsed.get("thought", "")).strip()

            if "final_answer" in parsed and parsed["final_answer"]:
                final_answer = str(parsed["final_answer"]).strip()
                trace.append(
                    {
                        "step": step_idx,
                        "thought": thought,
                        "tool": None,
                        "arguments": None,
                        "ok": True,
                        "observation": "Final answer produced.",
                        "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 2),
                    }
                )
                break

            action = str(parsed.get("action", "")).strip()
            arguments = parsed.get("arguments")
            if not isinstance(arguments, dict):
                arguments = {}

            if not action:
                final_answer = raw_content
                trace.append(
                    {
                        "step": step_idx,
                        "thought": thought,
                        "tool": None,
                        "arguments": None,
                        "ok": True,
                        "observation": "",
                        "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 2),
                    }
                )
                break

            # Execute MCP tool
            try:
                tool_out = self.registry.call_tool(action, arguments)
                ok = True
                obs_text = json.dumps(tool_out, indent=2, ensure_ascii=False)
            except ToolError as exc:
                ok = False
                obs_text = f"Tool error: {exc}"
            except Exception as exc:
                ok = False
                obs_text = f"Unexpected tool error: {exc}"

            # Keep context compact for local models
            truncated_obs = obs_text if len(obs_text) <= 3500 else obs_text[:3500] + "\n...[truncated]"
            trace.append(
                {
                    "step": step_idx,
                    "thought": thought,
                    "tool": action,
                    "arguments": arguments,
                    "ok": ok,
                    "observation": truncated_obs,
                    "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 2),
                }
            )

            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Observation from tool '{action}' (ok={ok}):\n{truncated_obs}\n\n"
                        "Decide your next tool call or return final_answer as JSON."
                    ),
                }
            )

        if final_answer is None:
            # Synthesize a final answer if max_steps was reached
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You reached the step limit. Based on all observations above, "
                        'respond now with {"thought": "done", "final_answer": "..."}.'
                    ),
                }
            )
            synth = self.chat_fn(messages=messages, model=chat_model, temperature=temperature)
            synth_raw = str(synth.get("content", "")).strip()
            synth_parsed = _extract_json_object(synth_raw)
            final_answer = (
                str(synth_parsed.get("final_answer", synth_raw)).strip()
                if synth_parsed
                else synth_raw
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "task": task_clean,
            "final_answer": final_answer,
            "model": used_model,
            "steps_taken": len(trace),
            "total_ms": total_ms,
            "trace": trace,
        }
