"use client";

import { useEffect, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Loader2,
  Search,
  Send,
  Trash2,
  Upload,
} from "lucide-react";
import { api } from "@/lib/api";
import type {
  ChatTurn,
  KBDocument,
  RAGAnswerResponse,
  ResponseLanguage,
  RetrievedChunk,
  SampleManuscript,
  SystemStatus,
} from "@/lib/types";

interface Props {
  manuscriptText: string;
  manuscriptLabel: string;
  samples: SampleManuscript[];
  sampleQuestions: string[];
  status: SystemStatus | null;
  onRefreshStatus: () => void;
}

function SourceList({
  chunks,
  scoreLabel = "Similarity",
}: {
  chunks: RetrievedChunk[];
  scoreLabel?: "Similarity" | "Matches";
}) {
  return (
    <div className="space-y-2.5">
      {chunks.map((c) => (
        <div
          key={`${c.document_name}-${c.page_number}-${c.chunk_id}`}
          className="bg-[#FAFBFD] border border-border border-l-[3px] border-l-bronze rounded-r-md p-3.5"
        >
          <div className="flex items-center justify-between text-[11px] mb-1">
            <span className="font-semibold text-navy uppercase tracking-[0.04em]">
              Passage {c.chunk_id}
            </span>
            <span className="text-muted tabular-nums">
              {scoreLabel === "Matches"
                ? `${Math.round(c.score)} match${c.score === 1 ? "" : "es"}`
                : `Similarity ${c.score.toFixed(3)}`}
            </span>
          </div>
          <div className="text-[11px] text-muted mb-1.5">
            {c.document_name} · Page {c.page_number} · {c.source_type.toUpperCase()}
          </div>
          <div className="devanagari-text text-[13px] text-body whitespace-pre-wrap">
            {c.text}
          </div>
        </div>
      ))}
    </div>
  );
}

export function KnowledgeAssistantView({
  manuscriptText,
  manuscriptLabel,
  samples,
  sampleQuestions,
  status,
  onRefreshStatus,
}: Props) {
  const [docs, setDocs] = useState<KBDocument[]>([]);
  const [docsOpen, setDocsOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [selectedSample, setSelectedSample] = useState(samples[0]?.name || "");
  const [docScope, setDocScope] = useState("ALL");
  const [language, setLanguage] = useState<ResponseLanguage>("English");
  const [chunkSize, setChunkSize] = useState(450);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [topK, setTopK] = useState(4);
  const [minScore, setMinScore] = useState(0.25);
  const [summaryDetail, setSummaryDetail] = useState<"Concise" | "Detailed">("Concise");

  const [tab, setTab] = useState<"chat" | "term">("chat");
  const [question, setQuestion] = useState("");
  const [termQuery, setTermQuery] = useState("");
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [summary, setSummary] = useState<RAGAnswerResponse | null>(null);
  const [termResult, setTermResult] = useState<(RAGAnswerResponse & { term: string }) | null>(null);
  const [activeSources, setActiveSources] = useState<RetrievedChunk[]>([]);
  const [activeSourceLabel, setActiveSourceLabel] = useState("");
  const [allChunks, setAllChunks] = useState<RetrievedChunk[]>([]);

  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err" | "warn"; text: string } | null>(
    null
  );

  useEffect(() => {
    api
      .listKBDocuments()
      .then((res) => {
        setDocs(res.documents);
        if (res.documents.length > 0) setDocsOpen(false);
      })
      .catch(() => {});
  }, []);

  const embedAvailable = status ? status.embeddings.available : true;
  const groqConfigured = status ? status.groq.configured : false;
  const faissBuilt = status?.faiss.built ?? false;
  const filterVal = docScope === "ALL" ? undefined : docScope;

  async function handleUploadFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    setNotice(null);
    setBusy(true);
    try {
      const added: string[] = [];
      let warning: string | null = null;
      for (const file of Array.from(files)) {
        const res = await api.uploadKBDocument(file);
        setDocs(res.documents);
        if (res.added) added.push(`${res.document.document_name} (${res.document.page_count}p)`);
        if (res.document.warning) warning = res.document.warning;
      }
      onRefreshStatus();
      setNotice({
        kind: warning && added.length === 0 ? "warn" : "ok",
        text: warning || `Added: ${added.join(", ")}`,
      });
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Upload failed." });
    } finally {
      setBusy(false);
    }
  }

  async function handleImportActiveText() {
    if (!manuscriptText.trim()) return;
    setNotice(null);
    try {
      const name = manuscriptLabel || "Active OCR Text";
      const res = await api.addKBText({
        document_name: name,
        text: manuscriptText,
        source_type: "ocr",
      });
      setDocs(res.documents);
      onRefreshStatus();
      setNotice({ kind: "ok", text: `Imported '${name}' into Knowledge Base.` });
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Import failed." });
    }
  }

  async function handleAddSample() {
    const sample = samples.find((s) => s.name === selectedSample) || samples[0];
    if (!sample) return;
    setNotice(null);
    try {
      const res = await api.addKBText({
        document_name: sample.name,
        text: sample.text,
        source_type: "sample",
      });
      setDocs(res.documents);
      onRefreshStatus();
      setNotice({ kind: "ok", text: `Added sample '${sample.name}'.` });
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Failed to add sample." });
    }
  }

  async function handleDeleteDoc(name: string) {
    try {
      const res = await api.deleteKBDocument(name);
      setDocs(res.documents);
      if (docScope === name) setDocScope("ALL");
      onRefreshStatus();
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Delete failed." });
    }
  }

  async function handleBuildIndex() {
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.buildIndex({
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
      });
      const chunksRes = await api.listChunks();
      setAllChunks(chunksRes.chunks);
      onRefreshStatus();
      setNotice({
        kind: "ok",
        text: `Indexed ${res.chunk_count} passages across ${res.document_count} document(s) (${res.dimension}-dim).`,
      });
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Indexing failed." });
    } finally {
      setBusy(false);
    }
  }

  async function handleAsk(rawQ?: string) {
    const q = (rawQ ?? question).trim();
    if (!q) return;
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.askQuestion({
        question: q,
        language,
        top_k: topK,
        min_score: minScore,
        document_filter: filterVal,
        conversation_history: history.map((h) => ({
          question: h.question,
          answer: h.answer,
        })),
      });
      setHistory((prev) => [
        ...prev,
        {
          question: q,
          answer: res.content,
          model: res.model,
          language,
          sources: res.sources,
        },
      ]);
      setActiveSources(res.sources);
      setActiveSourceLabel(q);
      setQuestion("");
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Query failed." });
    } finally {
      setBusy(false);
    }
  }

  async function handleSummarize() {
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.summarize({
        language,
        detail_level: summaryDetail,
        document_filter: filterVal,
      });
      setSummary(res);
      setActiveSources(res.sources);
      setActiveSourceLabel(`Summary (${summaryDetail})`);
      setTab("chat");
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Summarization failed." });
    } finally {
      setBusy(false);
    }
  }

  async function handleTermSearch() {
    const t = termQuery.trim();
    if (!t) return;
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.termSearch({
        term: t,
        language,
        document_filter: filterVal,
      });
      setTermResult(res);
      setActiveSources(res.sources);
      setActiveSourceLabel(`Term: ${t}`);
    } catch (err) {
      setNotice({ kind: "err", text: err instanceof Error ? err.message : "Term search failed." });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="pb-4 border-b border-border">
        <h1 className="text-[24px] font-semibold tracking-tight text-navy leading-tight">
          Knowledge Assistant
        </h1>
        <p className="text-[14px] text-muted mt-1">
          Build a multi-document FAISS knowledge base from OCR text, TXT, or PDF files. Ask
          grounded follow-up questions, summarize passages, or search specific Sanskrit terms.
        </p>
      </div>

      {/* Document Ingestion Expander */}
      <div className="bg-surface border border-border rounded-md">
        <button
          type="button"
          onClick={() => setDocsOpen((o) => !o)}
          className="w-full flex items-center justify-between px-4 py-3 text-[13.5px] font-medium text-navy hover:bg-subtle/50"
        >
          <span>Knowledge Base Documents ({docs.length} loaded)</span>
          {docsOpen ? (
            <ChevronDown className="w-4 h-4 text-muted" />
          ) : (
            <ChevronRight className="w-4 h-4 text-muted" />
          )}
        </button>

        {docsOpen && (
          <div className="px-4 pb-4 pt-3 border-t border-border space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
              <div>
                <label className="block text-[12px] text-muted mb-1">
                  Upload TXT or PDF documents
                </label>
                <label className="w-full px-3 py-2 rounded-md border border-dashed border-border-strong bg-canvas hover:border-navy text-[12.5px] text-navy inline-flex items-center justify-center gap-2 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  Select TXT / PDF Files
                  <input
                    type="file"
                    accept=".txt,.pdf"
                    multiple
                    className="hidden"
                    onChange={(e) => handleUploadFiles(e.target.files)}
                  />
                </label>
              </div>
              <div>
                <label className="block text-[12px] text-muted mb-1">
                  Active OCR / editor text
                </label>
                <button
                  type="button"
                  disabled={!manuscriptText.trim()}
                  onClick={handleImportActiveText}
                  className="w-full px-3 py-2 rounded-md border border-border-strong bg-surface text-navy text-[12.5px] font-medium hover:bg-subtle disabled:opacity-40"
                >
                  Import Active Text
                </button>
              </div>
              <div className="flex gap-2 items-end">
                <div className="flex-1 min-w-0">
                  <label className="block text-[12px] text-muted mb-1">
                    Built-in sample
                  </label>
                  <select
                    value={selectedSample || samples[0]?.name || ""}
                    onChange={(e) => setSelectedSample(e.target.value)}
                    className="w-full px-2.5 py-2 rounded-md border border-border-strong bg-surface text-[12.5px] text-navy"
                  >
                    {samples.map((s) => (
                      <option key={s.name} value={s.name}>
                        {s.name}
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="button"
                  onClick={handleAddSample}
                  className="px-3 py-2 rounded-md border border-border-strong bg-surface text-navy text-[12.5px] font-medium hover:bg-subtle whitespace-nowrap"
                >
                  Add
                </button>
              </div>
            </div>

            {docs.length > 0 && (
              <div className="border border-border rounded-md overflow-hidden">
                <table className="w-full text-[12.5px]">
                  <thead className="bg-canvas text-muted text-[11px] uppercase tracking-wider">
                    <tr>
                      <th className="text-left px-3 py-2">Document</th>
                      <th className="text-left px-3 py-2">Type</th>
                      <th className="text-right px-3 py-2">Pages</th>
                      <th className="text-right px-3 py-2">Characters</th>
                      <th className="w-12 px-2 py-2" />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {docs.map((d) => (
                      <tr key={d.document_name}>
                        <td className="px-3 py-2 text-navy font-medium">{d.document_name}</td>
                        <td className="px-3 py-2 text-muted uppercase text-[11px]">
                          {d.source_type}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">{d.page_count}</td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {d.total_chars.toLocaleString()}
                        </td>
                        <td className="px-2 py-2 text-right">
                          <button
                            type="button"
                            onClick={() => handleDeleteDoc(d.document_name)}
                            className="text-muted hover:text-danger p-1"
                            title="Remove document"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Notices */}
      {status && !embedAvailable && (
        <div className="px-4 py-2.5 rounded border border-[#EAE0D0] border-l-[3px] border-l-bronze bg-warning-bg text-[12.5px] text-[#4B4337]">
          <strong>Embedding Stack Incomplete:</strong> {status.embeddings.detail}.
        </div>
      )}
      {status && !groqConfigured && (
        <div className="px-4 py-2.5 rounded border border-[#EAE0D0] border-l-[3px] border-l-bronze bg-warning-bg text-[12.5px] text-[#4B4337]">
          <strong>LLM Fallback Active:</strong> {status.groq.detail}. FAISS retrieval and source
          attribution remain functional when indexed.
        </div>
      )}
      {notice && (
        <div
          className={`px-4 py-2.5 rounded border text-[13px] ${
            notice.kind === "ok"
              ? "border-[#CFE3DC] border-l-[3px] border-l-success bg-success-bg text-[#1F4E42]"
              : notice.kind === "warn"
              ? "border-[#EAE0D0] border-l-[3px] border-l-bronze bg-warning-bg text-[#4B4337]"
              : "border-[#E5B8B8] border-l-[3px] border-l-danger bg-danger-bg text-danger"
          }`}
        >
          {notice.text}
        </div>
      )}

      {/* Toolbar */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end">
        <div className="sm:col-span-1">
          <label className="block text-[12px] text-muted mb-1">Search scope</label>
          <select
            value={docScope}
            onChange={(e) => setDocScope(e.target.value)}
            className="w-full px-2.5 py-2 rounded-md border border-border-strong bg-surface text-[13px] text-navy"
          >
            <option value="ALL">All indexed documents</option>
            {docs.map((d) => (
              <option key={d.document_name} value={d.document_name}>
                {d.document_name}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-[12px] text-muted mb-1">Response language</label>
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value as ResponseLanguage)}
            className="w-full px-2.5 py-2 rounded-md border border-border-strong bg-surface text-[13px] text-navy"
          >
            <option value="English">English</option>
            <option value="Hindi">Hindi</option>
            <option value="Bilingual">Bilingual</option>
          </select>
        </div>
        <button
          type="button"
          disabled={busy || docs.length === 0 || !embedAvailable}
          onClick={handleBuildIndex}
          className="px-4 py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-45 inline-flex items-center justify-center gap-1.5"
        >
          {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
          Build Index
        </button>
        <button
          type="button"
          disabled={busy || !faissBuilt}
          onClick={handleSummarize}
          className="px-4 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle disabled:opacity-45"
        >
          Summarize
        </button>
      </div>

      {/* Retrieval Settings */}
      <div className="bg-surface border border-border rounded-md">
        <button
          type="button"
          onClick={() => setSettingsOpen((o) => !o)}
          className="w-full flex items-center justify-between px-4 py-2.5 text-[13px] font-medium text-navy hover:bg-subtle/50"
        >
          <span>Retrieval & Chunking Settings</span>
          {settingsOpen ? (
            <ChevronDown className="w-4 h-4 text-muted" />
          ) : (
            <ChevronRight className="w-4 h-4 text-muted" />
          )}
        </button>
        {settingsOpen && (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 px-4 pb-4 pt-3 border-t border-border text-[12.5px]">
            <div>
              <label className="block text-muted mb-1">Chunk size</label>
              <input
                type="number"
                min={150}
                max={1500}
                step={50}
                value={chunkSize}
                onChange={(e) => setChunkSize(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 border border-border-strong rounded-md"
              />
            </div>
            <div>
              <label className="block text-muted mb-1">Chunk overlap</label>
              <input
                type="number"
                min={0}
                max={400}
                step={20}
                value={chunkOverlap}
                onChange={(e) => setChunkOverlap(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 border border-border-strong rounded-md"
              />
            </div>
            <div>
              <label className="block text-muted mb-1">Top-K ({topK})</label>
              <input
                type="range"
                min={1}
                max={8}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-navy mt-1.5"
              />
            </div>
            <div>
              <label className="block text-muted mb-1">
                Min score ({minScore.toFixed(2)})
              </label>
              <input
                type="range"
                min={0}
                max={0.85}
                step={0.05}
                value={minScore}
                onChange={(e) => setMinScore(Number(e.target.value))}
                className="w-full accent-navy mt-1.5"
              />
            </div>
            <div>
              <label className="block text-muted mb-1">Summary detail</label>
              <select
                value={summaryDetail}
                onChange={(e) =>
                  setSummaryDetail(e.target.value as "Concise" | "Detailed")
                }
                className="w-full px-2.5 py-1.5 border border-border-strong rounded-md bg-surface"
              >
                <option value="Concise">Concise</option>
                <option value="Detailed">Detailed</option>
              </select>
            </div>
          </div>
        )}
      </div>

      {/* Main Two-Column Research View */}
      <div className="grid grid-cols-1 lg:grid-cols-[1.35fr_1fr] gap-6 items-start">
        {/* Left: Conversation / Term Search */}
        <div className="space-y-4">
          <div className="flex items-center gap-1 border-b border-border">
            <button
              type="button"
              onClick={() => setTab("chat")}
              className={`px-3 py-2 text-[13px] font-medium border-b-2 -mb-[1px] ${
                tab === "chat"
                  ? "border-navy text-navy"
                  : "border-transparent text-muted hover:text-navy"
              }`}
            >
              Research Conversation
            </button>
            <button
              type="button"
              onClick={() => setTab("term")}
              className={`px-3 py-2 text-[13px] font-medium border-b-2 -mb-[1px] ${
                tab === "term"
                  ? "border-navy text-navy"
                  : "border-transparent text-muted hover:text-navy"
              }`}
            >
              Sanskrit / Term Search
            </button>
          </div>

          {tab === "term" ? (
            <div className="space-y-4">
              <div className="flex gap-2">
                <input
                  value={termQuery}
                  onChange={(e) => setTermQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleTermSearch();
                  }}
                  placeholder="Enter Sanskrit, Devanagari, or English term (e.g. विद्या, तुलसी)…"
                  className="flex-1 devanagari-text px-3.5 py-2 border border-border-strong rounded-md bg-surface text-[13.5px] focus:outline-none focus:border-navy"
                />
                <button
                  type="button"
                  disabled={busy || !faissBuilt}
                  onClick={handleTermSearch}
                  className="px-4 py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-45 inline-flex items-center gap-1.5"
                >
                  <Search className="w-3.5 h-3.5" /> Search
                </button>
              </div>
              {termResult && (
                <div className="bg-surface border border-border rounded-md p-4">
                  <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted mb-2">
                    Term Analysis · {termResult.term}
                  </div>
                  <div className="devanagari-text text-[13.5px] text-body whitespace-pre-wrap">
                    {termResult.content}
                  </div>
                  <div className="text-[11.5px] text-muted pt-3 mt-3 border-t border-border flex gap-4">
                    <span>Found in {termResult.sources.length} passage(s)</span>
                    <span>Engine: {termResult.model}</span>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              {summary && (
                <div className="bg-surface border border-border rounded-md p-4">
                  <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted mb-2">
                    Summary
                  </div>
                  <div className="devanagari-text text-[13.5px] text-body whitespace-pre-wrap">
                    {summary.content}
                  </div>
                  <div className="text-[11.5px] text-muted pt-3 mt-3 border-t border-border flex gap-4">
                    <span>Engine: {summary.model}</span>
                    <span>Grounded on {summary.sources.length} passage(s)</span>
                  </div>
                </div>
              )}

              {history.length === 0 && sampleQuestions.length > 0 && (
                <div>
                  <p className="text-[12px] text-muted mb-2">Suggested verification queries:</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {sampleQuestions.slice(0, 4).map((q) => (
                      <button
                        key={q}
                        type="button"
                        disabled={!faissBuilt || busy}
                        onClick={() => handleAsk(q)}
                        className="text-left px-3 py-2 rounded-md border border-border bg-surface text-[12.5px] devanagari-text text-navy hover:bg-subtle disabled:opacity-45"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="space-y-3">
                {history.map((turn, i) => (
                  <div key={i} className="space-y-2">
                    <div className="bg-subtle border border-border rounded-md px-4 py-2.5 text-[13.5px] font-medium text-navy devanagari-text">
                      {turn.question}
                    </div>
                    <div className="bg-surface border border-border rounded-md p-4">
                      <div className="devanagari-text text-[13.5px] text-body whitespace-pre-wrap">
                        {turn.answer}
                      </div>
                      <div className="text-[11.5px] text-muted pt-2.5 mt-3 border-t border-border flex flex-wrap gap-4 items-center justify-between">
                        <div className="flex gap-3">
                          <span>Engine: {turn.model}</span>
                          <span>Language: {turn.language}</span>
                          <span>{turn.sources.length} cited</span>
                        </div>
                        {turn.sources.length > 0 && (
                          <button
                            type="button"
                            onClick={() => {
                              setActiveSources(turn.sources);
                              setActiveSourceLabel(turn.question);
                            }}
                            className="text-navy hover:underline font-medium"
                          >
                            Show citations
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <div className="flex gap-2 pt-2">
                <input
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) handleAsk();
                  }}
                  placeholder="Ask a question or follow-up (English or Hindi)…"
                  className="flex-1 devanagari-text px-3.5 py-2.5 border border-border-strong rounded-md bg-surface text-[13.5px] focus:outline-none focus:border-navy"
                />
                <button
                  type="button"
                  disabled={busy || !faissBuilt || !question.trim()}
                  onClick={() => handleAsk()}
                  className="px-4 py-2.5 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-45 inline-flex items-center gap-1.5"
                >
                  {busy ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Send className="w-3.5 h-3.5" />
                  )}
                  Ask
                </button>
              </div>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setHistory([]);
                    setActiveSources([]);
                    setActiveSourceLabel("");
                  }}
                  className="text-[12px] text-muted hover:text-navy"
                >
                  Clear conversation
                </button>
              )}
            </div>
          )}
        </div>

        {/* Right: Source Attribution Panel */}
        <div className="space-y-3">
          <div className="flex items-baseline justify-between pb-2 border-b border-border">
            <span className="text-[13.5px] font-semibold text-navy">Source Attribution</span>
            <span className="text-[12px] text-muted">Retrieved passages</span>
          </div>

          {activeSources.length > 0 ? (
            <>
              {activeSourceLabel && (
                <p className="text-[12px] text-muted">
                  Evidence for: <em className="text-body">{activeSourceLabel}</em>
                </p>
              )}
              <SourceList
                chunks={activeSources}
                scoreLabel={activeSourceLabel.startsWith("Term:") ? "Matches" : "Similarity"}
              />
            </>
          ) : (
            <div className="bg-surface border border-dashed border-border-strong rounded-md p-6 text-center">
              <p className="text-[13.5px] font-semibold text-navy">Citations appear here</p>
              <p className="text-[12.5px] text-muted mt-1">
                Ask a question, search a term, or generate a summary to inspect supporting
                passages with exact document names and page numbers.
              </p>
            </div>
          )}

          {allChunks.length > 0 && (
            <details className="bg-surface border border-border rounded-md">
              <summary className="px-3.5 py-2.5 text-[12.5px] font-medium text-navy cursor-pointer">
                Browse indexed passages ({allChunks.length})
              </summary>
              <div className="p-3 border-t border-border max-h-80 overflow-y-auto">
                <SourceList chunks={allChunks} />
              </div>
            </details>
          )}
        </div>
      </div>
    </div>
  );
}
