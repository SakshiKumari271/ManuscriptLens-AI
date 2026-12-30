"use client";

import { useCallback, useEffect, useState } from "react";
import { DocumentWorkspaceView } from "@/components/DocumentWorkspaceView";
import { EvaluationLabView } from "@/components/EvaluationLabView";
import { KnowledgeAssistantView } from "@/components/KnowledgeAssistantView";
import { OcrExtractionView } from "@/components/OcrExtractionView";
import { Sidebar } from "@/components/Sidebar";
import { SystemDashboardView } from "@/components/SystemDashboardView";
import { api } from "@/lib/api";
import type {
  NavPage,
  ProcessingParams,
  SampleManuscript,
  SystemStatus,
  WorkspacePage,
} from "@/lib/types";

const DEFAULT_PARAMS: ProcessingParams = {
  denoise_method: "Bilateral",
  denoise_strength: 5,
  apply_clahe: true,
  clahe_clip_limit: 2.0,
  clahe_tile_size: 8,
  apply_sharpen: false,
  sharpen_amount: 0.6,
  apply_threshold: true,
  threshold_method: "Gaussian",
  threshold_block_size: 21,
  threshold_c: 10,
  deskew: false,
};

export default function HomePage() {
  const [activePage, setActivePage] = useState<NavPage>("workspace");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const [pages, setPages] = useState<WorkspacePage[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [params, setParams] = useState<ProcessingParams>(DEFAULT_PARAMS);

  const [manuscriptText, setManuscriptTextState] = useState("");
  const [manuscriptLabel, setManuscriptLabel] = useState("");

  const [samples, setSamples] = useState<SampleManuscript[]>([]);
  const [sampleQuestions, setSampleQuestions] = useState<string[]>([]);

  const refreshStatus = useCallback(async () => {
    try {
      const s = await api.status();
      setStatus(s);
      setBackendOnline(true);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    api
      .samples()
      .then((res) => {
        setSamples(res.manuscripts);
        setSampleQuestions(res.questions);
      })
      .catch(() => {});
  }, [refreshStatus]);

  function handleAddPages(newPages: WorkspacePage[]) {
    setPages((prev) => {
      const next = [...prev, ...newPages];
      setActiveIdx(prev.length);
      return next;
    });
  }

  function handleUpdatePage(idx: number, patch: Partial<WorkspacePage>) {
    setPages((prev) => prev.map((p, i) => (i === idx ? { ...p, ...patch } : p)));
  }

  function handleRemovePage(idx: number) {
    setPages((prev) => {
      const target = prev[idx];
      if (target?.previewUrl?.startsWith("blob:")) {
        URL.revokeObjectURL(target.previewUrl);
      }
      const next = prev.filter((_, i) => i !== idx);
      setActiveIdx((cur) => Math.max(0, Math.min(cur, next.length - 1)));
      return next;
    });
  }

  function setManuscriptText(text: string, label?: string) {
    setManuscriptTextState(text);
    if (label !== undefined) setManuscriptLabel(label);
  }

  return (
    <div className="flex min-h-screen bg-canvas">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        status={status}
        backendOnline={backendOnline}
        workspacePageCount={pages.length}
      />

      <main className="flex-1 min-w-0 px-6 lg:px-10 py-7 max-w-[1380px] mx-auto w-full">
        {activePage === "workspace" && (
          <DocumentWorkspaceView
            pages={pages}
            activeIdx={activeIdx}
            setActiveIdx={setActiveIdx}
            onAddPages={handleAddPages}
            onUpdatePage={handleUpdatePage}
            onRemovePage={handleRemovePage}
            params={params}
            setParams={setParams}
            onNext={() => setActivePage("ocr")}
            onRefreshStatus={refreshStatus}
          />
        )}

        {activePage === "ocr" && (
          <OcrExtractionView
            pages={pages}
            activeIdx={activeIdx}
            setActiveIdx={setActiveIdx}
            onUpdatePage={handleUpdatePage}
            params={params}
            manuscriptText={manuscriptText}
            manuscriptLabel={manuscriptLabel}
            setManuscriptText={setManuscriptText}
            samples={samples}
            status={status}
            onAddedToKB={refreshStatus}
          />
        )}

        {activePage === "assistant" && (
          <KnowledgeAssistantView
            manuscriptText={manuscriptText}
            manuscriptLabel={manuscriptLabel}
            samples={samples}
            sampleQuestions={sampleQuestions}
            status={status}
            onRefreshStatus={refreshStatus}
          />
        )}

        {activePage === "evaluation" && (
          <EvaluationLabView manuscriptText={manuscriptText} />
        )}

        {activePage === "dashboard" && (
          <SystemDashboardView
            status={status}
            backendOnline={backendOnline}
            workspacePageCount={pages.length}
            onRefresh={refreshStatus}
          />
        )}
      </main>
    </div>
  );
}
