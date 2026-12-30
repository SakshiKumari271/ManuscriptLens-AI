"use client";

import { RefreshCw } from "lucide-react";
import { API_BASE_URL } from "@/lib/api";
import type { SystemStatus } from "@/lib/types";

interface Props {
  status: SystemStatus | null;
  backendOnline: boolean | null;
  workspacePageCount: number;
  onRefresh: () => void;
}

function StatusCard({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: string;
  sub: string;
  tone: "ok" | "warn" | "err" | "neutral";
}) {
  const dot =
    tone === "ok"
      ? "bg-success"
      : tone === "warn"
      ? "bg-bronze"
      : tone === "err"
      ? "bg-danger"
      : "bg-muted";
  return (
    <div className="bg-surface border border-border rounded-md p-4">
      <div className="text-[11px] font-semibold uppercase tracking-[0.06em] text-muted">
        {label}
      </div>
      <div className="flex items-center gap-2 mt-1.5 text-[18px] font-semibold text-navy">
        {tone !== "neutral" && <span className={`w-2 h-2 rounded-full ${dot}`} />}
        <span>{value}</span>
      </div>
      <div className="text-[12px] text-muted mt-1 break-words">{sub}</div>
    </div>
  );
}

export function SystemDashboardView({
  status,
  backendOnline,
  workspacePageCount,
  onRefresh,
}: Props) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-[24px] font-semibold tracking-tight text-navy leading-tight">
            System Dashboard
          </h1>
          <p className="text-[14px] text-muted mt-1">
            Live backend runtime status, model availability, FAISS index health, and document
            counts. All values come directly from the API — zero hardcoded demo statistics.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="px-3.5 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle inline-flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh Status
        </button>
      </div>

      {backendOnline === false && (
        <div className="px-4 py-3 rounded border border-[#E5B8B8] border-l-[3px] border-l-danger bg-danger-bg text-[13px] text-danger">
          <strong>Backend API Unreachable:</strong> Could not connect to{" "}
          <code>{API_BASE_URL}</code>. Start the FastAPI server locally (
          <code>uvicorn backend.main:app --port 8000</code>) or configure{" "}
          <code>NEXT_PUBLIC_API_URL</code> in Vercel Environment Variables.
        </div>
      )}

      {status && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            <StatusCard
              label="OCR Engine (EasyOCR)"
              value={status.ocr.available ? "Available" : "Unavailable"}
              sub={status.ocr.detail}
              tone={status.ocr.available ? "ok" : "err"}
            />
            <StatusCard
              label="Embedding Model"
              value={status.embeddings.available ? "Available" : "Unavailable"}
              sub={status.embeddings.detail}
              tone={status.embeddings.available ? "ok" : "err"}
            />
            <StatusCard
              label="FAISS Index Status"
              value={status.faiss.built ? "Built" : "Not Built"}
              sub={
                status.faiss.built
                  ? `${status.faiss.chunk_count} vectors · ${status.faiss.dimension}-dim`
                  : "Index documents in Knowledge Assistant"
              }
              tone={status.faiss.built ? "ok" : "warn"}
            />
            <StatusCard
              label="LLM Connection (Groq)"
              value={status.groq.configured ? "Configured" : "Fallback"}
              sub={status.groq.detail}
              tone={status.groq.configured ? "ok" : "warn"}
            />
            <StatusCard
              label="Indexed Documents"
              value={String(status.counts.indexed_documents)}
              sub={`${status.counts.kb_documents} loaded in session KB`}
              tone="neutral"
            />
            <StatusCard
              label="Processed Pages"
              value={String(Math.max(status.counts.processed_pages, workspacePageCount))}
              sub="Uploaded & preprocessed in workspace"
              tone="neutral"
            />
          </div>

          {/* Active Configuration */}
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted mb-2.5">
              Active Configuration
            </div>
            <div className="bg-surface border border-border rounded-md overflow-hidden">
              <table className="w-full text-[13px]">
                <tbody className="divide-y divide-border">
                  <tr>
                    <td className="px-4 py-2.5 text-muted w-1/3">API Endpoint</td>
                    <td className="px-4 py-2.5 text-navy font-mono text-[12.5px]">
                      {API_BASE_URL}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 text-muted">Embedding Model</td>
                    <td className="px-4 py-2.5 text-navy">{status.config.embedding_model}</td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 text-muted">Groq LLM Model</td>
                    <td className="px-4 py-2.5 text-navy">{status.config.groq_model}</td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 text-muted">Compute Device</td>
                    <td className="px-4 py-2.5 text-navy">
                      {status.config.use_gpu ? "CUDA GPU" : "CPU"}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 text-muted">Default Chunk Size / Overlap</td>
                    <td className="px-4 py-2.5 text-navy tabular-nums">
                      {status.config.chunk_size} / {status.config.chunk_overlap} chars
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 text-muted">Default Top-K / Min Similarity</td>
                    <td className="px-4 py-2.5 text-navy tabular-nums">
                      {status.config.top_k_results} / {status.config.min_similarity_score}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 text-muted">RAG Dependency Check</td>
                    <td className="px-4 py-2.5 text-navy">
                      {status.rag_dependencies.available
                        ? "Complete"
                        : `Missing: ${status.rag_dependencies.missing.join(", ")}`}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* Indexed Document Inventory */}
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted mb-2.5">
              Indexed Document Inventory
            </div>
            {status.indexed_documents.length > 0 ? (
              <div className="bg-surface border border-border rounded-md overflow-hidden">
                <table className="w-full text-[13px]">
                  <thead className="bg-canvas text-muted text-[11px] uppercase tracking-wider">
                    <tr>
                      <th className="text-left px-4 py-2.5">Document</th>
                      <th className="text-left px-4 py-2.5">Source Type</th>
                      <th className="text-right px-4 py-2.5">Pages</th>
                      <th className="text-right px-4 py-2.5">Indexed Chunks</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {status.indexed_documents.map((d) => (
                      <tr key={d.document_name}>
                        <td className="px-4 py-2.5 text-navy font-medium">
                          {d.document_name}
                        </td>
                        <td className="px-4 py-2.5 text-muted uppercase text-[11.5px]">
                          {d.source_type}
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">
                          {d.page_count}
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">
                          {d.chunk_count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-[13px] text-muted">
                No documents are currently indexed in FAISS.
              </p>
            )}
          </div>
        </>
      )}
    </div>
  );
}
