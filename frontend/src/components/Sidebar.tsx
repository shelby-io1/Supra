import { useId } from "react";
import {
  Activity,
  BookOpen,
  Bot,
  Box,
  ClipboardCheck,
  Database,
  Gauge,
  MessageSquare,
  PanelLeft,
  PenSquare,
  Search,
  Server,
  Settings,
  SlidersHorizontal,
  X,
} from "lucide-react";
import type { RunSummary } from "../types";

export type NavTab =
  | "playground"
  | "rag"
  | "evals"
  | "mcp"
  | "agent"
  | "telemetry"
  | "corpus";

export interface ChatSession {
  id: string;
  title: string;
  runId: string;
  createdAt: number;
}

interface SidebarProps {
  collapsed: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onToggleCollapse: () => void;
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  onNewChat: () => void;
  runs: RunSummary[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
  sessions: ChatSession[];
  activeSessionId: string | null;
  onSelectSession: (id: string) => void;
  onToggleTuning: () => void;
}

export function SupraSparkIcon({ size = 24 }: { size?: number }) {
  const uid = useId();
  const rimId = `supraIceRim-${uid}`;
  const fieldId = `supraIceField-${uid}`;
  const letterId = `supraIceLetter-${uid}`;
  const glowId = `supraSmileGlow-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      className="supra-spark"
      aria-label="Supra logo"
    >
      <defs>
        <linearGradient id={rimId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#e0f2fe" />
          <stop offset="45%" stopColor="#38bdf8" />
          <stop offset="100%" stopColor="#0284c7" />
        </linearGradient>
        <linearGradient id={fieldId} x1="15%" y1="0%" x2="85%" y2="100%">
          <stop offset="0%" stopColor="#0ea5e9" />
          <stop offset="55%" stopColor="#0369a1" />
          <stop offset="100%" stopColor="#082f49" />
        </linearGradient>
        <linearGradient id={letterId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="65%" stopColor="#e0f2fe" />
          <stop offset="100%" stopColor="#bae6fd" />
        </linearGradient>
        <filter id={glowId} x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="0.9" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>
      {/* Outer faceted ice-blue diamond shield */}
      <path
        d="M7 4 H25 L30 11 L16 29 L2 11 Z"
        fill={`url(#${rimId})`}
        stroke="#bae6fd"
        strokeWidth="0.7"
        strokeLinejoin="round"
      />
      {/* Inner deep glacial crystal shield */}
      <path
        d="M8.4 6.1 H23.6 L27.3 11.1 L16 25.8 L4.7 11.1 Z"
        fill={`url(#${fieldId})`}
      />
      {/* Frosted glass specular facet */}
      <path
        d="M8.4 6.1 H19.5 L11.5 17.5 L4.7 11.1 Z"
        fill="#e0f2fe"
        fillOpacity="0.22"
      />
      {/* Bold chrome-white S */}
      <path
        d="M21.8 9.0 L20.4 10.9 C19.0 10.1 17.4 9.7 15.8 9.7 C13.9 9.7 12.9 10.2 12.9 10.9 C12.9 11.7 13.9 12.1 16.4 12.6 C19.5 13.2 21.1 14.2 20.8 16.1 C20.5 18.0 18.7 19.3 15.9 19.3 C13.7 19.3 12.0 18.6 10.9 17.6 L12.4 15.8 C13.3 16.6 14.6 17.1 16.0 17.1 C17.5 17.1 18.3 16.6 18.3 15.9 C18.3 15.2 17.4 14.7 14.8 14.2 C11.5 13.5 10.1 12.5 10.3 10.6 C10.6 8.6 12.8 7.6 16.0 7.6 C18.3 7.6 20.3 8.1 21.8 9.0 Z"
        fill={`url(#${letterId})`}
      />
      {/* Glowing ice-cyan smile tucked in the lower V */}
      <path
        d="M12.9 20.6 Q16 23.4 19.1 20.6"
        stroke="#67e8f9"
        strokeWidth="1.8"
        strokeLinecap="round"
        filter={`url(#${glowId})`}
      />
      {/* 4-point frost sparkle */}
      <path
        d="M23.8 8.9 L24.2 10.2 L25.5 10.6 L24.2 11.0 L23.8 12.3 L23.4 11.0 L22.1 10.6 L23.4 10.2 Z"
        fill="#ffffff"
      />
    </svg>
  );
}

export function Sidebar({
  collapsed,
  mobileOpen,
  onCloseMobile,
  onToggleCollapse,
  activeTab,
  onSelectTab,
  onNewChat,
  runs,
  selectedRunId,
  onSelectRun,
  sessions,
  activeSessionId,
  onSelectSession,
  onToggleTuning,
}: SidebarProps) {
  function pickTab(tab: NavTab) {
    onSelectTab(tab);
    onCloseMobile();
  }

  return (
    <>
      {mobileOpen && (
        <div
          className="sidebar-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}
      <aside
        className={`sidebar ${collapsed ? "collapsed" : ""} ${
          mobileOpen ? "mobile-open" : ""
        }`}
      >
        {/* Brand + Collapse Header */}
        <div className="sidebar-top">
          {!collapsed && (
            <div
              className="sidebar-brand"
              onClick={() => {
                onNewChat();
                onCloseMobile();
              }}
            >
              <SupraSparkIcon size={25} />
              <span>Supra</span>
            </div>
          )}
          <div style={{ display: "flex", alignItems: "center", gap: 2 }}>
            {!collapsed && (
              <button
                type="button"
                className="icon-btn"
                title="Corpus & Search"
                onClick={() => pickTab("corpus")}
              >
                <Search size={16} />
              </button>
            )}
            <button
              type="button"
              className="icon-btn desktop-only-btn"
              title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              onClick={onToggleCollapse}
            >
              <PanelLeft size={16} />
            </button>
            <button
              type="button"
              className="icon-btn mobile-only-btn"
              title="Close menu"
              onClick={onCloseMobile}
            >
              <X size={17} />
            </button>
          </div>
        </div>

        {/* Primary Navigation */}
        <nav className="sidebar-nav">
          <button
            type="button"
            className={`nav-item ${activeTab === "playground" ? "active" : ""}`}
            onClick={() => {
              onNewChat();
              onCloseMobile();
            }}
            title="New chat"
          >
            <PenSquare size={16} />
            {!collapsed && <span>New chat</span>}
          </button>

          {!collapsed && (
            <div className="sidebar-group-title" style={{ marginTop: 8 }}>
              <span>AI Studio</span>
            </div>
          )}

          <button
            type="button"
            className={`nav-item ${activeTab === "rag" ? "active" : ""}`}
            onClick={() => pickTab("rag")}
            title="RAG From Scratch (Ollama)"
          >
            <BookOpen size={16} />
            {!collapsed && <span>RAG Docs</span>}
          </button>

          <button
            type="button"
            className={`nav-item ${activeTab === "evals" ? "active" : ""}`}
            onClick={() => pickTab("evals")}
            title="50-Question RAG Evals"
          >
            <ClipboardCheck size={16} />
            {!collapsed && <span>RAG Evals</span>}
          </button>

          <button
            type="button"
            className={`nav-item ${activeTab === "mcp" ? "active" : ""}`}
            onClick={() => pickTab("mcp")}
            title="Custom MCP Server"
          >
            <Server size={16} />
            {!collapsed && <span>MCP Server</span>}
          </button>

          <button
            type="button"
            className={`nav-item ${activeTab === "agent" ? "active" : ""}`}
            onClick={() => pickTab("agent")}
            title="Actionable AI Agent"
          >
            <Bot size={16} />
            {!collapsed && <span>AI Agent</span>}
          </button>

          {!collapsed && (
            <div className="sidebar-group-title" style={{ marginTop: 8 }}>
              <span>Mini-GPT Lab</span>
            </div>
          )}

          <button
            type="button"
            className={`nav-item ${activeTab === "telemetry" ? "active" : ""}`}
            onClick={() => pickTab("telemetry")}
            title="Training Telemetry"
          >
            <Activity size={16} />
            {!collapsed && <span>Telemetry</span>}
          </button>

          <button
            type="button"
            className={`nav-item ${activeTab === "corpus" ? "active" : ""}`}
            onClick={() => pickTab("corpus")}
            title="Corpus & KV Benchmark"
          >
            <Database size={16} />
            {!collapsed && <span>Corpus &amp; Bench</span>}
          </button>

          <button
            type="button"
            className="nav-item"
            onClick={() => {
              pickTab("playground");
              onToggleTuning();
            }}
            title="Sampling Controls"
          >
            <SlidersHorizontal size={16} />
            {!collapsed && <span>Customise</span>}
          </button>
        </nav>

      {/* Scrollable Sections: Checkpoints & Recent Chats */}
      {!collapsed && (
        <div className="sidebar-section">
          <div>
            <div className="sidebar-group-title">
              <span>Checkpoints</span>
              <span className="mono">{runs.length}</span>
            </div>
            {runs.length === 0 ? (
              <div
                style={{
                  fontSize: "0.77rem",
                  color: "var(--text-muted)",
                  padding: "4px 12px",
                }}
              >
                No runs in <code>runs/</code> yet
              </div>
            ) : (
              runs.map((run) => (
                <button
                  key={run.run_id}
                  type="button"
                  className={`sidebar-list-item ${
                    selectedRunId === run.run_id ? "active" : ""
                  }`}
                  onClick={() => onSelectRun(run.run_id)}
                >
                  <Box size={14} style={{ flexShrink: 0, opacity: 0.8 }} />
                  <span className="truncate">{run.run_id}</span>
                  {run.best_val_loss !== undefined && (
                    <span
                      className="mono"
                      style={{ fontSize: "0.7rem", color: "var(--accent-emerald)" }}
                    >
                      {run.best_val_loss.toFixed(2)}
                    </span>
                  )}
                </button>
              ))
            )}
          </div>

          <div>
            <div className="sidebar-group-title">
              <span>Recent</span>
              <Gauge size={12} />
            </div>
            {sessions.length === 0 ? (
              <div
                style={{
                  fontSize: "0.77rem",
                  color: "var(--text-muted)",
                  padding: "4px 12px",
                }}
              >
                Start a prompt to see history
              </div>
            ) : (
              sessions.slice(0, 12).map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`sidebar-list-item ${
                    activeSessionId === s.id ? "active" : ""
                  }`}
                  onClick={() => {
                    onSelectSession(s.id);
                    onSelectTab("playground");
                  }}
                >
                  <MessageSquare size={13} style={{ flexShrink: 0, opacity: 0.7 }} />
                  <span className="truncate">{s.title}</span>
                </button>
              ))
            )}
          </div>
        </div>
      )}

      {/* Bottom Profile Footer */}
      <div className="sidebar-footer">
        <div className="user-pill">
          <div className="avatar-circle">S</div>
          {!collapsed && (
            <span className="truncate" style={{ fontSize: "0.84rem", color: "#d1d5db" }}>
              supra local
            </span>
          )}
        </div>
        {!collapsed && (
          <button
            type="button"
            className="icon-btn"
            title="Sampling & Engine Settings"
            onClick={() => {
              pickTab("playground");
              onToggleTuning();
            }}
          >
            <Settings size={16} />
          </button>
        )}
      </div>
    </aside>
    </>
  );
}
