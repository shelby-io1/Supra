"""Tool registry exposed by Supra's custom MCP server and Actionable AI Agent."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.evals import RAGEvalRunner
from backend.rag import RAGPipeline

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    ".pytest_cache",
    "runs",
}


class ToolError(RuntimeError):
    """Raised when an MCP tool call receives invalid arguments or fails."""


class SupraToolRegistry:
    """Sandboxed collection of MCP tools for RAG, Evals, Repo inspection, and GitHub Issues."""

    def __init__(
        self,
        repo_root: Path,
        rag: Optional[RAGPipeline] = None,
        eval_runner: Optional[RAGEvalRunner] = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        data_dir = self.repo_root / "data"
        self.rag = rag or RAGPipeline(index_dir=data_dir / "rag_index")
        self.eval_runner = eval_runner or RAGEvalRunner(
            rag=self.rag, eval_dir=data_dir / "rag_evals"
        )
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "rag_list_documents": self._rag_list_documents,
            "rag_search": self._rag_search,
            "rag_run_eval": self._rag_run_eval,
            "repo_list_files": self._repo_list_files,
            "repo_read_file": self._repo_read_file,
            "repo_search_code": self._repo_search_code,
            "github_list_issues": self._github_list_issues,
            "github_get_issue": self._github_get_issue,
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return MCP-compliant tool definitions with JSON Schema inputSchema."""
        return [
            {
                "name": "rag_list_documents",
                "description": "List all documents and chunk statistics currently indexed in Supra's from-scratch RAG store.",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "rag_search",
                "description": "Search Supra's from-scratch NumPy cosine + BM25 RAG index and return top-k matching chunks with scores.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query text."},
                        "top_k": {"type": "integer", "default": 4, "minimum": 1, "maximum": 12},
                        "mode": {
                            "type": "string",
                            "enum": ["hybrid", "dense", "bm25"],
                            "default": "hybrid",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "rag_run_eval",
                "description": "Run Supra's CS RAG evaluation benchmark and return Recall@k, MRR, and retrieval latency.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
                        "top_k": {"type": "integer", "default": 4, "minimum": 1, "maximum": 10},
                        "mode": {
                            "type": "string",
                            "enum": ["hybrid", "dense", "bm25"],
                            "default": "bm25",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "repo_list_files",
                "description": "List source files inside the Supra repository (optional subdirectory filter).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "subdir": {
                            "type": "string",
                            "default": "",
                            "description": "Optional relative subdirectory such as 'backend' or 'frontend/src'.",
                        },
                        "max_files": {"type": "integer", "default": 80, "minimum": 1, "maximum": 300},
                    },
                    "required": [],
                },
            },
            {
                "name": "repo_read_file",
                "description": "Read a line range from a file inside the Supra repository.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path inside the repository."},
                        "start_line": {"type": "integer", "default": 1, "minimum": 1},
                        "end_line": {"type": "integer", "default": 120, "minimum": 1},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "repo_search_code",
                "description": "Search for a text or regex pattern across files in the Supra repository.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Case-insensitive text or regex pattern."},
                        "max_matches": {"type": "integer", "default": 25, "minimum": 1, "maximum": 100},
                    },
                    "required": ["pattern"],
                },
            },
            {
                "name": "github_list_issues",
                "description": "Fetch issues from a GitHub repository (defaults to shelby-io1/Supra).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "repo": {
                            "type": "string",
                            "default": "shelby-io1/Supra",
                            "description": "GitHub repository in 'owner/repo' format.",
                        },
                        "state": {
                            "type": "string",
                            "enum": ["open", "closed", "all"],
                            "default": "open",
                        },
                        "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 30},
                    },
                    "required": [],
                },
            },
            {
                "name": "github_get_issue",
                "description": "Fetch full details and comments for a specific GitHub issue number.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "repo": {
                            "type": "string",
                            "default": "shelby-io1/Supra",
                            "description": "GitHub repository in 'owner/repo' format.",
                        },
                        "issue_number": {"type": "integer", "minimum": 1},
                    },
                    "required": ["issue_number"],
                },
            },
        ]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolError(f"Unknown MCP tool: '{name}'")
        return handler(arguments or {})

    # --- Path sandboxing helper ---
    def _resolve_repo_path(self, rel_path: str) -> Path:
        candidate = (self.repo_root / rel_path).resolve()
        try:
            candidate.relative_to(self.repo_root)
        except ValueError as exc:
            raise ToolError(f"Access denied: '{rel_path}' escapes repository root.") from exc
        return candidate

    # --- Tool Implementations ---
    def _rag_list_documents(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        return self.rag.status()

    def _rag_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ToolError("'query' is required.")
        top_k = int(args.get("top_k", 4))
        mode = str(args.get("mode", "hybrid"))
        return self.rag.retrieve(query=query, top_k=top_k, mode=mode)

    def _rag_run_eval(self, args: Dict[str, Any]) -> Dict[str, Any]:
        limit = int(args.get("limit", 10))
        top_k = int(args.get("top_k", 4))
        mode = str(args.get("mode", "bm25"))
        if self.rag.status()["chunk_count"] == 0:
            self.eval_runner.seed_cs_corpus(embed_model=None)
        report = self.eval_runner.run(
            top_k=top_k,
            mode=mode,
            limit=limit,
            evaluate_generation=False,
        )
        return report["summary"]

    def _repo_list_files(self, args: Dict[str, Any]) -> Dict[str, Any]:
        subdir = str(args.get("subdir", "")).strip()
        max_files = max(1, min(int(args.get("max_files", 80)), 300))
        base = self._resolve_repo_path(subdir) if subdir else self.repo_root
        if not base.exists() or not base.is_dir():
            raise ToolError(f"Directory not found: '{subdir}'")

        files: List[str] = []
        for root, dirs, filenames in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            for fn in sorted(filenames):
                full = Path(root) / fn
                rel = full.relative_to(self.repo_root).as_posix()
                files.append(rel)
                if len(files) >= max_files:
                    return {"root": subdir or ".", "count": len(files), "truncated": True, "files": files}
        return {"root": subdir or ".", "count": len(files), "truncated": False, "files": files}

    def _repo_read_file(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rel_path = str(args.get("path", "")).strip()
        if not rel_path:
            raise ToolError("'path' is required.")
        target = self._resolve_repo_path(rel_path)
        if not target.exists() or not target.is_file():
            raise ToolError(f"File not found: '{rel_path}'")

        start_line = max(1, int(args.get("start_line", 1)))
        end_line = max(start_line, min(int(args.get("end_line", start_line + 119)), start_line + 299))

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        snippet = lines[start_line - 1 : min(end_line, total)]
        numbered = "\n".join(f"{start_line + i}: {line}" for i, line in enumerate(snippet))
        return {
            "path": rel_path,
            "total_lines": total,
            "start_line": start_line,
            "end_line": min(end_line, total),
            "content": numbered,
        }

    def _repo_search_code(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ToolError("'pattern' is required.")
        max_matches = max(1, min(int(args.get("max_matches", 25)), 100))

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ToolError(f"Invalid regex pattern: {exc}") from exc

        matches: List[Dict[str, Any]] = []
        text_exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".css", ".html", ".md", ".json", ".toml", ".bat", ".txt"}

        for root, dirs, filenames in os.walk(self.repo_root):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            for fn in sorted(filenames):
                full = Path(root) / fn
                if full.suffix.lower() not in text_exts:
                    continue
                try:
                    content = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = full.relative_to(self.repo_root).as_posix()
                for lineno, line in enumerate(content.splitlines(), start=1):
                    if regex.search(line):
                        matches.append({"path": rel, "line": lineno, "text": line.strip()[:180]})
                        if len(matches) >= max_matches:
                            return {"pattern": pattern, "count": len(matches), "truncated": True, "matches": matches}

        return {"pattern": pattern, "count": len(matches), "truncated": False, "matches": matches}

    @staticmethod
    def _github_get_json(url: str) -> Any:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "Supra-MCP-Server/0.1",
        }
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ToolError(f"GitHub API HTTP {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise ToolError(f"Unable to reach GitHub API: {exc.reason}") from exc

    def _github_list_issues(self, args: Dict[str, Any]) -> Dict[str, Any]:
        repo = str(args.get("repo", "shelby-io1/Supra")).strip()
        if "/" not in repo:
            raise ToolError("'repo' must be in 'owner/repo' format.")
        state = str(args.get("state", "open"))
        limit = max(1, min(int(args.get("limit", 10)), 30))
        url = f"https://api.github.com/repos/{repo}/issues?state={state}&per_page={limit}"
        raw = self._github_get_json(url)
        issues = [
            {
                "number": item.get("number"),
                "title": item.get("title"),
                "state": item.get("state"),
                "labels": [lbl.get("name") for lbl in item.get("labels", []) if isinstance(lbl, dict)],
                "url": item.get("html_url"),
                "body_preview": str(item.get("body") or "")[:240],
            }
            for item in raw
            if isinstance(item, dict) and "pull_request" not in item
        ]
        return {"repo": repo, "state": state, "count": len(issues), "issues": issues}

    def _github_get_issue(self, args: Dict[str, Any]) -> Dict[str, Any]:
        repo = str(args.get("repo", "shelby-io1/Supra")).strip()
        if "/" not in repo:
            raise ToolError("'repo' must be in 'owner/repo' format.")
        issue_number = int(args.get("issue_number", 0))
        if issue_number < 1:
            raise ToolError("'issue_number' must be >= 1.")

        issue = self._github_get_json(f"https://api.github.com/repos/{repo}/issues/{issue_number}")
        comments_raw = self._github_get_json(
            f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments?per_page=10"
        )
        comments = [
            {
                "author": (c.get("user") or {}).get("login"),
                "body": str(c.get("body") or "")[:600],
            }
            for c in comments_raw
            if isinstance(c, dict)
        ]
        return {
            "repo": repo,
            "number": issue.get("number"),
            "title": issue.get("title"),
            "state": issue.get("state"),
            "labels": [lbl.get("name") for lbl in issue.get("labels", []) if isinstance(lbl, dict)],
            "url": issue.get("html_url"),
            "body": str(issue.get("body") or ""),
            "comments": comments,
        }
