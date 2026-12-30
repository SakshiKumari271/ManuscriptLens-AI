"use client";

import {
  Activity,
  BookOpen,
  FileImage,
  ScanText,
  Scale,
} from "lucide-react";
import type { NavPage, SystemStatus } from "@/lib/types";

const NAV_ITEMS: Array<{
  id: NavPage;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "workspace", label: "Document Workspace", icon: FileImage },
  { id: "ocr", label: "OCR & Extraction", icon: ScanText },
  { id: "assistant", label: "Knowledge Assistant", icon: BookOpen },
  { id: "evaluation", label: "OCR Evaluation Lab", icon: Scale },
  { id: "dashboard", label: "System Dashboard", icon: Activity },
];

interface SidebarProps {
  activePage: NavPage;
  onSelectPage: (page: NavPage) => void;
  status: SystemStatus | null;
  backendOnline: boolean | null;
  workspacePageCount: number;
}

function StatusDot({ state }: { state: "ok" | "warn" | "err" }) {
  const color =
    state === "ok"
      ? "bg-success"
      : state === "warn"
      ? "bg-bronze"
      : "bg-danger";
  return <span className={`inline-block w-1.5 h-1.5 rounded-full shrink-0 ${color}`} />;
}

export function Sidebar({
  activePage,
  onSelectPage,
  status,
  backendOnline,
  workspacePageCount,
}: SidebarProps) {
  const ocrOk = status?.ocr.available ?? false;
  const embedOk = status?.embeddings.available ?? false;
  const groqOk = status?.groq.configured ?? false;
  const indexedChunks = status?.faiss.chunk_count ?? 0;
  const indexedDocs = status?.counts.indexed_documents ?? 0;

  return (
    <aside className="w-64 shrink-0 bg-surface border-r border-border flex flex-col justify-between min-h-screen sticky top-0 h-screen overflow-y-auto px-4 py-5">
      <div>
        {/* Brand */}
        <div className="pb-4 mb-5 border-b border-border">
          <div className="flex items-center gap-2.5">
            <span className="w-[3px] h-5 bg-bronze rounded-[1px] shrink-0" />
            <span className="text-[17px] font-bold tracking-tight text-navy leading-none">
              ManuscriptLens
            </span>
          </div>
          <p className="text-[11.5px] text-muted mt-1.5 ml-[13px]">
            Digital Manuscript Intelligence
          </p>
        </div>

        {/* Navigation */}
        <div className="text-[10.5px] font-semibold uppercase tracking-[0.08em] text-muted px-2 mb-2">
          Navigation
        </div>
        <nav className="flex flex-col gap-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectPage(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-left text-[13.5px] transition-colors border-l-[3px] whitespace-nowrap ${
                  active
                    ? "bg-subtle text-navy font-semibold border-bronze"
                    : "text-body font-medium border-transparent hover:bg-subtle/70"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0 opacity-80" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Compact System Status */}
      <div className="pt-4 mt-6 border-t border-border">
        <div className="text-[10.5px] font-semibold uppercase tracking-[0.08em] text-muted mb-2">
          System Status
        </div>
        <div className="text-[12px] divide-y divide-[#F1F3F6]">
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">Backend API</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot
                state={
                  backendOnline === null
                    ? "warn"
                    : backendOnline
                    ? "ok"
                    : "err"
                }
              />
              {backendOnline === null
                ? "Checking"
                : backendOnline
                ? "Online"
                : "Offline"}
            </span>
          </div>
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">Pages</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot state={workspacePageCount > 0 ? "ok" : "warn"} />
              {workspacePageCount}
            </span>
          </div>
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">Indexed Docs</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot state={indexedDocs > 0 ? "ok" : "warn"} />
              {indexedDocs}
            </span>
          </div>
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">FAISS Index</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot state={indexedChunks > 0 ? "ok" : "warn"} />
              {indexedChunks > 0 ? `${indexedChunks} chunks` : "Not built"}
            </span>
          </div>
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">EasyOCR</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot state={status ? (ocrOk ? "ok" : "err") : "warn"} />
              {status ? (ocrOk ? "Ready" : "Missing") : "—"}
            </span>
          </div>
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">Embeddings</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot state={status ? (embedOk ? "ok" : "err") : "warn"} />
              {status ? (embedOk ? "Ready" : "Missing") : "—"}
            </span>
          </div>
          <div className="flex items-center justify-between py-1.5">
            <span className="text-muted">Groq LLM</span>
            <span className="inline-flex items-center gap-1.5 text-navy font-medium text-[11.5px]">
              <StatusDot state={status ? (groqOk ? "ok" : "warn") : "warn"} />
              {status ? (groqOk ? "Connected" : "Fallback") : "—"}
            </span>
          </div>
        </div>

        <p className="text-[11px] text-muted leading-relaxed mt-3 pt-3 border-t border-border">
          EasyOCR Hindi targets modern printed Devanagari. Handwritten Sanskrit
          accuracy requires evaluation against ground truth.
        </p>
      </div>
    </aside>
  );
}
