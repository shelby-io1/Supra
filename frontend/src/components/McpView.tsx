import { useCallback, useEffect, useState } from "react";
import {
  Check,
  Copy,
  Play,
  RefreshCw,
  Server,
  Terminal,
  Wrench,
} from "lucide-react";
import { api } from "../api";
import type { McpToolDef, McpToolsResponse } from "../types";

const SAMPLE_ARGS: Record<string, Record<string, unknown>> = {
  rag_list_documents: {},
  rag_search: { query: "How does KV-caching work?", top_k: 4, mode: "hybrid" },
  rag_run_eval: { limit: 10, top_k: 4, mode: "bm25" },
  repo_list_files: { subdir: "mcp_server", max_files: 50 },
  repo_read_file: { path: "README.md", start_line: 1, end_line: 30 },
  repo_search_code: { pattern: "ScratchVectorStore", max_matches: 15 },
  github_list_issues: { repo: "shelby-io1/Supra", state: "open", limit: 10 },
  github_get_issue: { repo: "shelby-io1/Supra", issue_number: 1 },
};

const CLAUDE_CONFIG_SNIPPET = `{
  "mcpServers": {
    "supra": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "env": {
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434"
      }
    }
  }
}`;

export function McpView() {
  const [mcp, setMcp] = useState<McpToolsResponse | null>(null);
  const [selectedTool, setSelectedTool] = useState<string>("repo_list_files");
  const [argsJson, setArgsJson] = useState<string>(
    JSON.stringify(SAMPLE_ARGS.repo_list_files, null, 2)
  );
  const [output, setOutput] = useState<string>("");
  const [lastDurationMs, setLastDurationMs] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [copiedCfg, setCopiedCfg] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadTools = useCallback(async () => {
    try {
      const res = await api.mcpTools();
      setMcp(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load MCP tools.");
    }
  }, []);

  useEffect(() => {
    loadTools();
  }, [loadTools]);

  function handleSelectTool(tool: McpToolDef) {
    setSelectedTool(tool.name);
    setArgsJson(JSON.stringify(SAMPLE_ARGS[tool.name] ?? {}, null, 2));
    setError(null);
  }

  async function handleInvokeTool() {
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      const parsed = argsJson.trim() ? JSON.parse(argsJson) : {};
      const res = await api.mcpCall(selectedTool, parsed);
      setLastDurationMs(Math.round(performance.now() - t0));
      setOutput(JSON.stringify(res.result, null, 2));
    } catch (err) {
      setError(err instanceof Error ? err.message : "MCP tool call failed.");
    } finally {
      setBusy(false);
    }
  }

  function handleCopyConfig() {
    navigator.clipboard.writeText(CLAUDE_CONFIG_SNIPPET);
    setCopiedCfg(true);
    setTimeout(() => setCopiedCfg(false), 1600);
  }

  const activeTool = mcp?.tools.find((t) => t.name === selectedTool) ?? null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Header */}
      <div className="section-header-row">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <Server size={19} color="#38bdf8" />
          <h2 style={{ margin: 0, fontSize: "1.12rem", fontWeight: 600 }}>
            Custom MCP Server · Tool Explorer
          </h2>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span className="badge ok">
            {mcp ? `${mcp.tools.length} Tools Registered` : "Loading..."}
          </span>
          <span className="badge cyan">
            MCP {mcp?.protocol_version ?? "2024-11-05"}
          </span>
          <button type="button" className="chip" onClick={loadTools}>
            <RefreshCw size={12} style={{ verticalAlign: "middle" }} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {/* Stdio Server & Client Config Card */}
      <div className="surface-card">
        <div className="section-header-row" style={{ marginBottom: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Terminal size={15} color="#38bdf8" />
            <span style={{ fontWeight: 600, fontSize: "0.9rem" }}>
              Connect Claude Desktop, Cursor, or Any MCP Client
            </span>
          </div>
          <button type="button" className="chip" onClick={handleCopyConfig}>
            {copiedCfg ? (
              <Check size={12} style={{ verticalAlign: "middle" }} />
            ) : (
              <Copy size={12} style={{ verticalAlign: "middle" }} />
            )}{" "}
            {copiedCfg ? "Copied JSON" : "Copy Config"}
          </button>
        </div>
        <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginBottom: 10 }}>
          Run directly via stdio: <code>{mcp?.stdio_command ?? "python -m mcp_server.server"}</code>
        </div>
        <pre className="code-block">{CLAUDE_CONFIG_SNIPPET}</pre>
      </div>

      {/* Responsive Split: Tool Catalog + Live Interactive Tester */}
      <div className="mcp-split-grid">
        {/* Left: All 8 Tools */}
        <div className="surface-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ fontWeight: 600, fontSize: "0.9rem", marginBottom: 4 }}>
            Exposed MCP Tools
          </div>
          {(mcp?.tools ?? []).map((t) => {
            const active = t.name === selectedTool;
            return (
              <button
                key={t.name}
                type="button"
                onClick={() => handleSelectTool(t)}
                style={{
                  textAlign: "left",
                  padding: "10px 12px",
                  borderRadius: 10,
                  border: active
                    ? "1px solid #38bdf8"
                    : "1px solid var(--border)",
                  background: active
                    ? "rgba(56, 189, 248, 0.1)"
                    : "var(--bg-input)",
                  cursor: "pointer",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  color: "var(--text-primary)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <Wrench size={13} color={active ? "#38bdf8" : "#9ca3af"} />
                  <span className="mono" style={{ fontSize: "0.8rem", fontWeight: 600, color: "#67e8f9" }}>
                    {t.name}
                  </span>
                </div>
                <span style={{ fontSize: "0.76rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>
                  {t.description}
                </span>
              </button>
            );
          })}
        </div>

        {/* Right: Live JSON Tool Runner */}
        <div className="surface-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="section-header-row">
            <div>
              <div className="mono" style={{ fontWeight: 600, fontSize: "0.92rem", color: "#67e8f9" }}>
                {selectedTool}
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: 2 }}>
                {activeTool?.description ?? "Select a tool on the left to test it live."}
              </div>
            </div>
            <button
              type="button"
              className="pill-btn-upgrade"
              disabled={busy}
              onClick={handleInvokeTool}
            >
              <Play size={14} />
              <span>{busy ? "Running..." : "Run Tool"}</span>
            </button>
          </div>

          <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: "0.78rem", color: "var(--text-secondary)" }}>
            JSON Arguments
            <textarea
              rows={5}
              value={argsJson}
              onChange={(e) => setArgsJson(e.target.value)}
              className="mono"
              style={{
                background: "var(--bg-input)",
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: "10px 12px",
                color: "var(--text-primary)",
                fontSize: "0.8rem",
                resize: "vertical",
              }}
            />
          </label>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem", color: "var(--text-secondary)" }}>
              <span>Tool Response</span>
              {lastDurationMs !== null && (
                <span className="mono" style={{ color: "#34d399" }}>
                  {lastDurationMs} ms
                </span>
              )}
            </div>
            <pre
              className="code-block"
              style={{ minHeight: 180, maxHeight: 380, overflow: "auto" }}
            >
              {output || '// Click "Run Tool" to execute this MCP tool live and inspect its JSON output.'}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
