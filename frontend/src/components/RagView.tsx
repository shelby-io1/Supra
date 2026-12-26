import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  BookOpen,
  ChevronDown,
  ChevronUp,
  FileText,
  RefreshCw,
  Trash2,
  Upload,
} from "lucide-react";
import { api } from "../api";
import type {
  OllamaStatus,
  RagIndexStatus,
  RagQueryResponse,
} from "../types";
import { SupraSparkIcon } from "./Sidebar";

interface RagTurn {
  id: string;
  question: string;
  response: RagQueryResponse;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export function RagView() {
  const [ollama, setOllama] = useState<OllamaStatus | null>(null);
  const [index, setIndex] = useState<RagIndexStatus | null>(null);
  const [chatModel, setChatModel] = useState("llama3.2");
  const [embedModel, setEmbedModel] = useState("nomic-embed-text");
  const [mode, setMode] = useState<"hybrid" | "dense" | "bm25">("hybrid");
  const [topK, setTopK] = useState(4);
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(80);

  const [pasteTitle, setPasteTitle] = useState("");
  const [pasteText, setPasteText] = useState("");
  const [showPaste, setShowPaste] = useState(false);

  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<RagTurn[]>([]);
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});

  const [busyIngest, setBusyIngest] = useState(false);
  const [busyQuery, setBusyQuery] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const refreshState = useCallback(async () => {
    try {
      const [ol, docs] = await Promise.all([
        api.ollamaStatus(),
        api.ragDocuments(),
      ]);
      setOllama(ol);
      setIndex(docs);
      if (ol.online && ol.models.length > 0) {
        const nonEmbed = ol.models.filter((m) => !m.toLowerCase().includes("embed"));
        const embedCandidates = ol.models.filter((m) => m.toLowerCase().includes("embed"));
        if (nonEmbed.length > 0 && !nonEmbed.includes(chatModel)) {
          setChatModel(nonEmbed[0]);
        }
        if (embedCandidates.length > 0 && !embedCandidates.includes(embedModel)) {
          setEmbedModel(embedCandidates[0]);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load RAG state.");
    }
  }, [chatModel, embedModel]);

  useEffect(() => {
    refreshState();
  }, [refreshState]);

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusyIngest(true);
    setError(null);
    setNotice(null);
    try {
      const isPdf = file.name.toLowerCase().endsWith(".pdf");
      let res;
      if (isPdf) {
        const buf = await file.arrayBuffer();
        res = await api.ragIngest({
          filename: file.name,
          content_base64: arrayBufferToBase64(buf),
          chunk_size: chunkSize,
          chunk_overlap: chunkOverlap,
          embed_model: embedModel || null,
        });
      } else {
        const text = await file.text();
        res = await api.ragIngest({
          filename: file.name,
          content_text: text,
          chunk_size: chunkSize,
          chunk_overlap: chunkOverlap,
          embed_model: embedModel || null,
        });
      }
      setIndex(res.index);
      setNotice(
        res.warning ??
          `Indexed "${res.document.source}" (${res.document.chunk_count} chunks).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to ingest document.");
    } finally {
      setBusyIngest(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handlePasteIngest() {
    if (!pasteText.trim()) return;
    setBusyIngest(true);
    setError(null);
    setNotice(null);
    try {
      const filename = pasteTitle.trim() || `note-${Date.now()}.txt`;
      const res = await api.ragIngest({
        filename,
        content_text: pasteText,
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
        embed_model: embedModel || null,
      });
      setIndex(res.index);
      setPasteTitle("");
      setPasteText("");
      setShowPaste(false);
      setNotice(
        res.warning ??
          `Indexed "${res.document.source}" (${res.document.chunk_count} chunks).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to ingest pasted text.");
    } finally {
      setBusyIngest(false);
    }
  }

  async function handleDeleteDoc(docId: string) {
    setError(null);
    try {
      const res = await api.ragDeleteDocument(docId);
      setIndex(res.index);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }

  async function handleAsk() {
    const q = question.trim();
    if (!q || busyQuery) return;
    setBusyQuery(true);
    setError(null);
    try {
      const history = turns.flatMap((t) => [
        { role: "user", content: t.question },
        { role: "assistant", content: t.response.answer },
      ]);
      const res = await api.ragQuery({
        question: q,
        chat_model: chatModel,
        embed_model: embedModel || null,
        top_k: topK,
        mode,
        temperature: 0.2,
        history,
      });
      setTurns((prev) => [
        ...prev,
        { id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`, question: q, response: res },
      ]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "RAG query failed.");
    } finally {
      setBusyQuery(false);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Header & Ollama Status */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <BookOpen size={19} color="#38bdf8" />
          <h2 style={{ margin: 0, fontSize: "1.12rem", fontWeight: 600 }}>
            RAG From Scratch · Local Ollama
          </h2>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span className={`badge ${ollama?.online ? "ok" : "err"}`}>
            {ollama?.online
              ? `Ollama Online (${ollama.models.length} models)`
              : "Ollama Offline · run `ollama serve`"}
          </span>
          <span className="badge cyan">
            {index?.has_dense_embeddings
              ? `NumPy Cosine (${index.embedding_dim}d) + BM25`
              : "BM25 Lexical Index"}
          </span>
          <button
            type="button"
            className="chip"
            onClick={refreshState}
            title="Refresh Ollama & index"
          >
            <RefreshCw size={12} style={{ verticalAlign: "middle" }} /> Refresh
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {notice && (
        <div
          style={{
            padding: "10px 14px",
            borderRadius: 10,
            background: "rgba(56, 189, 248, 0.1)",
            border: "1px solid rgba(56, 189, 248, 0.28)",
            color: "#bae6fd",
            fontSize: "0.84rem",
          }}
        >
          {notice}
        </div>
      )}

      {/* Knowledge Base & Settings Card */}
      <div
        style={{
          background: "var(--bg-surface)",
          border: "1px solid var(--border)",
          borderRadius: 14,
          padding: 16,
          display: "flex",
          flexDirection: "column",
          gap: 14,
        }}
      >
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
          }}
        >
          <div>
            <div style={{ fontWeight: 600, fontSize: "0.92rem" }}>
              Knowledge Base ({index?.document_count ?? 0} docs · {index?.chunk_count ?? 0} chunks)
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
              Custom chunker + NumPy cosine similarity + BM25 hybrid retrieval (no LangChain)
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.txt,.md,.py,.json,.csv"
              onChange={handleFileChange}
              style={{ display: "none" }}
            />
            <button
              type="button"
              className="pill-btn-upgrade"
              disabled={busyIngest}
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={14} />
              <span>{busyIngest ? "Indexing..." : "Upload PDF / TXT / MD"}</span>
            </button>
            <button
              type="button"
              className="pill-btn-dark"
              onClick={() => setShowPaste((v) => !v)}
            >
              <FileText size={14} />
              <span>{showPaste ? "Hide Paste" : "Paste Text"}</span>
            </button>
          </div>
        </div>

        {/* Retrieval & Ollama Controls */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
            gap: 10,
            paddingTop: 10,
            borderTop: "1px solid var(--border)",
          }}
        >
          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Ollama Chat Model
            {ollama?.online && ollama.models.length > 0 ? (
              <select
                className="composer-select"
                value={chatModel}
                onChange={(e) => setChatModel(e.target.value)}
                style={{ width: "100%", padding: "6px 10px" }}
              >
                {ollama.models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={chatModel}
                onChange={(e) => setChatModel(e.target.value)}
                placeholder="llama3.2"
                style={{
                  background: "var(--bg-input)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  padding: "6px 10px",
                  color: "var(--text-primary)",
                  fontSize: "0.82rem",
                }}
              />
            )}
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Embedding Model
            <input
              type="text"
              value={embedModel}
              onChange={(e) => setEmbedModel(e.target.value)}
              placeholder="nomic-embed-text"
              style={{
                background: "var(--bg-input)",
                border: "1px solid var(--border)",
                borderRadius: 8,
                padding: "6px 10px",
                color: "var(--text-primary)",
                fontSize: "0.82rem",
              }}
            />
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Retrieval Mode
            <select
              className="composer-select"
              value={mode}
              onChange={(e) => setMode(e.target.value as "hybrid" | "dense" | "bm25")}
              style={{ width: "100%", padding: "6px 10px" }}
            >
              <option value="hybrid">Hybrid (Cosine + BM25)</option>
              <option value="dense">Dense Cosine Only</option>
              <option value="bm25">BM25 Lexical Only</option>
            </select>
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Top-K Chunks: {topK}
            <input
              type="range"
              min={1}
              max={10}
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value, 10))}
            />
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            Chunk / Overlap: {chunkSize}/{chunkOverlap}
            <input
              type="range"
              min={200}
              max={1200}
              step={50}
              value={chunkSize}
              onChange={(e) => {
                const sz = parseInt(e.target.value, 10);
                setChunkSize(sz);
                setChunkOverlap(Math.min(chunkOverlap, Math.floor(sz / 4)));
              }}
            />
          </label>
        </div>

        {/* Optional Paste Text Drawer */}
        {showPaste && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8, paddingTop: 6 }}>
            <input
              type="text"
              value={pasteTitle}
              onChange={(e) => setPasteTitle(e.target.value)}
              placeholder="Document title (e.g. os_notes.md)"
              style={{
                background: "var(--bg-input)",
                border: "1px solid var(--border)",
                borderRadius: 8,
                padding: "8px 12px",
                color: "var(--text-primary)",
                fontSize: "0.84rem",
              }}
            />
            <textarea
              rows={5}
              value={pasteText}
              onChange={(e) => setPasteText(e.target.value)}
              placeholder="Paste your document text, study notes, or documentation here..."
              style={{
                background: "var(--bg-input)",
                border: "1px solid var(--border)",
                borderRadius: 8,
                padding: "10px 12px",
                color: "var(--text-primary)",
                fontSize: "0.84rem",
                resize: "vertical",
                fontFamily: "var(--font-sans)",
              }}
            />
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                type="button"
                className="pill-btn-upgrade"
                disabled={busyIngest || !pasteText.trim()}
                onClick={handlePasteIngest}
              >
                {busyIngest ? "Indexing..." : "Index Pasted Document"}
              </button>
            </div>
          </div>
        )}

        {/* Indexed Documents List */}
        {index && index.documents.length > 0 && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {index.documents.map((doc) => (
              <div
                key={doc.doc_id}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 8,
                  padding: "6px 10px",
                  borderRadius: 8,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border)",
                  fontSize: "0.8rem",
                }}
              >
                <FileText size={13} color="#38bdf8" />
                <span>{doc.source}</span>
                <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  {doc.chunk_count} chunks
                </span>
                <button
                  type="button"
                  className="icon-btn"
                  style={{ width: 22, height: 22 }}
                  title="Remove document"
                  onClick={() => handleDeleteDoc(doc.doc_id)}
                >
                  <Trash2 size={12} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* RAG Q&A Thread */}
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        {turns.length === 0 ? (
          <div
            style={{
              padding: "28px 18px",
              textAlign: "center",
              color: "var(--text-secondary)",
              border: "1px dashed var(--border)",
              borderRadius: 14,
              fontSize: "0.88rem",
            }}
          >
            Upload a document above, then ask any question below. Supra retrieves the top chunks
            from scratch and asks your local Ollama model to answer with inline citations.
          </div>
        ) : (
          turns.map((t) => {
            const isOpen = !!expandedCitations[t.id];
            return (
              <div key={t.id} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="msg-user">{t.question}</div>

                <div className="msg-assistant">
                  <div style={{ paddingTop: 4 }}>
                    <SupraSparkIcon size={22} />
                  </div>
                  <div className="msg-body">
                    <div className="msg-content" style={{ whiteSpace: "pre-wrap" }}>
                      {t.response.answer}
                    </div>

                    <div className="msg-telemetry">
                      <span className="badge cyan">{t.response.model}</span>
                      <span className="badge">{t.response.effective_mode}</span>
                      <span className="badge ok">
                        retrieve {t.response.retrieval_ms.toFixed(1)} ms
                      </span>
                      <span className="badge">
                        gen {(t.response.generation_ms / 1000).toFixed(2)}s
                      </span>
                      {t.response.tokens_per_sec > 0 && (
                        <span className="badge ok">
                          {t.response.tokens_per_sec.toFixed(1)} tok/s
                        </span>
                      )}
                      <button
                        type="button"
                        className="chip"
                        onClick={() =>
                          setExpandedCitations((prev) => ({ ...prev, [t.id]: !isOpen }))
                        }
                      >
                        {t.response.citations.length} Sources{" "}
                        {isOpen ? (
                          <ChevronUp size={12} style={{ verticalAlign: "middle" }} />
                        ) : (
                          <ChevronDown size={12} style={{ verticalAlign: "middle" }} />
                        )}
                      </button>
                    </div>

                    {isOpen && (
                      <div
                        style={{
                          marginTop: 10,
                          display: "flex",
                          flexDirection: "column",
                          gap: 8,
                        }}
                      >
                        {t.response.citations.map((c) => (
                          <div
                            key={c.chunk_id}
                            style={{
                              padding: "10px 12px",
                              borderRadius: 10,
                              background: "var(--bg-input)",
                              border: "1px solid var(--border)",
                              fontSize: "0.8rem",
                            }}
                          >
                            <div
                              style={{
                                display: "flex",
                                justifyContent: "space-between",
                                gap: 8,
                                marginBottom: 6,
                                color: "#38bdf8",
                                fontWeight: 600,
                              }}
                            >
                              <span>
                                [{c.rank}] {c.source} · chunk #{c.chunk_index}
                              </span>
                              <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
                                score {c.score.toFixed(3)}
                                {c.dense_score !== null ? ` · cos ${c.dense_score.toFixed(3)}` : ""}
                                {` · bm25 ${c.bm25_score.toFixed(2)}`}
                              </span>
                            </div>
                            <div
                              style={{
                                color: "var(--text-secondary)",
                                whiteSpace: "pre-wrap",
                                lineHeight: 1.45,
                              }}
                            >
                              {c.text}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}

        {busyQuery && (
          <div className="msg-assistant">
            <div style={{ paddingTop: 4 }}>
              <SupraSparkIcon size={22} />
            </div>
            <div className="msg-body">
              <div className="msg-content" style={{ color: "var(--text-secondary)" }}>
                Retrieving top chunks &amp; asking {chatModel} via Ollama...
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Question Input Pill */}
      <div className="composer-pill">
        <input
          type="text"
          className="composer-input"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleAsk();
            }
          }}
          placeholder={
            index && index.chunk_count > 0
              ? "Ask a question about your uploaded documents..."
              : "Upload a document first to start asking questions..."
          }
          disabled={busyQuery || !index || index.chunk_count === 0}
        />
        <button
          type="button"
          className={`send-circle ${question.trim() && index && index.chunk_count > 0 ? "ready" : ""}`}
          onClick={handleAsk}
          disabled={busyQuery || !question.trim() || !index || index.chunk_count === 0}
          title="Ask Supra RAG"
        >
          <ArrowUp size={17} />
        </button>
      </div>
    </div>
  );
}
