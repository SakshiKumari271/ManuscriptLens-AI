"use client";

import { useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Download,
  Loader2,
  Plus,
  Trash2,
  Upload,
} from "lucide-react";
import { api, dataUrlToFile } from "@/lib/api";
import type {
  DenoiseMethod,
  ProcessingParams,
  ThresholdMethod,
  WorkspacePage,
} from "@/lib/types";

interface Props {
  pages: WorkspacePage[];
  activeIdx: number;
  setActiveIdx: (idx: number) => void;
  onAddPages: (newPages: WorkspacePage[]) => void;
  onUpdatePage: (idx: number, patch: Partial<WorkspacePage>) => void;
  onRemovePage: (idx: number) => void;
  params: ProcessingParams;
  setParams: (p: ProcessingParams) => void;
  onNext: () => void;
  onRefreshStatus: () => void;
}

const DENOISE_OPTIONS: DenoiseMethod[] = [
  "Bilateral",
  "Gaussian",
  "Median",
  "Non-Local Means",
  "None",
];

const THRESH_OPTIONS: ThresholdMethod[] = ["Gaussian", "Mean"];

export function DocumentWorkspaceView({
  pages,
  activeIdx,
  setActiveIdx,
  onAddPages,
  onUpdatePage,
  onRemovePage,
  params,
  setParams,
  onNext,
  onRefreshStatus,
}: Props) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [stagesOpen, setStagesOpen] = useState(false);
  const [applyAll, setApplyAll] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const activePage = pages[activeIdx] || null;

  async function handleFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    setBusy(true);
    try {
      const additions: WorkspacePage[] = [];
      const existing = new Set(pages.map((p) => p.name));
      for (const file of Array.from(fileList)) {
        if (existing.has(file.name)) continue;
        const previewUrl = URL.createObjectURL(file);
        const proc = await api.processImage(file, params, {
          includeStages: true,
          includeComparison: false,
        });
        additions.push({
          id: `${file.name}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: file.name,
          file,
          previewUrl,
          processing: proc,
          ocr: null,
          extractedText: "",
        });
      }
      if (additions.length > 0) {
        onAddPages(additions);
        onRefreshStatus();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload/process image.");
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleLoadDemo() {
    setError(null);
    setBusy(true);
    try {
      if (pages.some((p) => p.name === "synthetic_folio_demo.png")) {
        setActiveIdx(pages.findIndex((p) => p.name === "synthetic_folio_demo.png"));
        return;
      }
      const demo = await api.demoImage();
      const file = dataUrlToFile(demo.data_url, demo.filename);
      const proc = await api.processImage(file, params, {
        includeStages: true,
        includeComparison: false,
      });
      onAddPages([
        {
          id: `demo-${Date.now()}`,
          name: demo.filename,
          file,
          previewUrl: demo.data_url,
          processing: proc,
          ocr: null,
          extractedText: "",
        },
      ]);
      onRefreshStatus();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not load demo scan. Is the FastAPI backend running?"
      );
    } finally {
      setBusy(false);
    }
  }

  async function handleProcess(includeComparison = false) {
    if (!activePage) return;
    setError(null);
    setBusy(true);
    try {
      const targetIndexes = applyAll ? pages.map((_, i) => i) : [activeIdx];
      for (const idx of targetIndexes) {
        const target = pages[idx];
        const res = await api.processImage(target.file, params, {
          includeStages: true,
          includeComparison: includeComparison && idx === activeIdx,
        });
        onUpdatePage(idx, { processing: res });
      }
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Image preprocessing failed.");
    } finally {
      setBusy(false);
    }
  }

  function handleDownloadProcessed() {
    if (!activePage?.processing) return;
    const link = document.createElement("a");
    link.href = activePage.processing.final_output;
    link.download = `processed_${activePage.name}.png`;
    link.click();
  }

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-[24px] font-semibold tracking-tight text-navy leading-tight">
            Document Workspace
          </h1>
          <p className="text-[14px] text-muted mt-1">
            Upload single or multiple manuscript images (JPG, JPEG, PNG) and tune OpenCV
            preprocessing before OCR.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            multiple
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
          />
          <button
            type="button"
            disabled={busy}
            onClick={handleLoadDemo}
            className="px-3.5 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle disabled:opacity-50 inline-flex items-center gap-1.5"
          >
            {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
            Load Demo Scan
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => fileInputRef.current?.click()}
            className="px-3.5 py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-50 inline-flex items-center gap-1.5"
          >
            <Upload className="w-3.5 h-3.5" />
            Upload Scans
          </button>
        </div>
      </div>

      {error && (
        <div className="px-4 py-3 rounded border border-[#E5B8B8] border-l-[3px] border-l-danger bg-danger-bg text-danger text-[13px]">
          {error}
        </div>
      )}

      {/* Empty State */}
      {!activePage ? (
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFiles(e.dataTransfer.files);
          }}
          className="bg-surface border border-dashed border-border-strong rounded-lg py-16 px-6 text-center hover:border-navy transition-colors"
        >
          <Upload className="w-7 h-7 mx-auto text-muted mb-3" />
          <p className="text-[15px] font-semibold text-navy">
            Drop JPG, JPEG, or PNG manuscript scans here
          </p>
          <p className="text-[13.5px] text-muted mt-1.5 max-w-lg mx-auto">
            Upload one or multiple pages to compare OpenCV denoising, CLAHE contrast enhancement,
            adaptive thresholding, and deskewing — or click <strong>Load Demo Scan</strong>.
          </p>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="mt-5 px-4 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle"
          >
            Browse Files
          </button>
        </div>
      ) : (
        <>
          {/* Active page toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 flex-wrap">
              <label className="text-[12px] font-medium text-muted">Active page</label>
              <select
                value={activeIdx}
                onChange={(e) => setActiveIdx(Number(e.target.value))}
                className="px-3 py-1.5 rounded-md border border-border-strong bg-surface text-[13px] text-navy focus:outline-none focus:border-navy"
              >
                {pages.map((p, i) => (
                  <option key={p.id} value={i}>
                    Page {i + 1} · {p.name}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="px-2.5 py-1.5 rounded-md border border-border bg-surface text-[12.5px] text-navy hover:bg-subtle inline-flex items-center gap-1"
              >
                <Plus className="w-3.5 h-3.5" /> Add
              </button>
            </div>
            <button
              type="button"
              onClick={() => onRemovePage(activeIdx)}
              className="px-2.5 py-1.5 rounded-md border border-border bg-surface text-[12.5px] text-muted hover:text-danger hover:border-[#E5B8B8] inline-flex items-center gap-1"
            >
              <Trash2 className="w-3.5 h-3.5" /> Remove Page
            </button>
          </div>

          {/* Collapsible Preprocessing Settings */}
          <div className="bg-surface border border-border rounded-md">
            <button
              type="button"
              onClick={() => setSettingsOpen((o) => !o)}
              className="w-full flex items-center justify-between px-4 py-3 text-[13.5px] font-medium text-navy hover:bg-subtle/50"
            >
              <span>Preprocessing Settings</span>
              {settingsOpen ? (
                <ChevronDown className="w-4 h-4 text-muted" />
              ) : (
                <ChevronRight className="w-4 h-4 text-muted" />
              )}
            </button>

            {settingsOpen && (
              <div className="px-4 pb-4 pt-2 border-t border-border space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                  {/* Column 1 */}
                  <div className="space-y-3">
                    <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted">
                      Noise Removal & Deskew
                    </div>
                    <div>
                      <label className="block text-[12.5px] text-body mb-1">
                        Denoising filter
                      </label>
                      <select
                        value={params.denoise_method}
                        onChange={(e) =>
                          setParams({
                            ...params,
                            denoise_method: e.target.value as DenoiseMethod,
                          })
                        }
                        className="w-full px-2.5 py-1.5 rounded-md border border-border-strong bg-surface text-[13px] text-navy"
                      >
                        {DENOISE_OPTIONS.map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="text-body">Filter strength</span>
                        <span className="text-muted tabular-nums">
                          {params.denoise_strength}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={15}
                        step={2}
                        value={params.denoise_strength}
                        onChange={(e) =>
                          setParams({ ...params, denoise_strength: Number(e.target.value) })
                        }
                        className="w-full accent-navy"
                      />
                    </div>
                    <label className="flex items-center gap-2 text-[13px] text-body cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.deskew}
                        onChange={(e) => setParams({ ...params, deskew: e.target.checked })}
                        className="accent-navy"
                      />
                      Auto-deskew slight tilt (0.3°–15°)
                    </label>
                  </div>

                  {/* Column 2 */}
                  <div className="space-y-3">
                    <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted">
                      Contrast & Sharpness
                    </div>
                    <label className="flex items-center gap-2 text-[13px] text-body cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.apply_clahe}
                        onChange={(e) =>
                          setParams({ ...params, apply_clahe: e.target.checked })
                        }
                        className="accent-navy"
                      />
                      CLAHE contrast enhancement
                    </label>
                    <div>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="text-body">CLAHE clip limit</span>
                        <span className="text-muted tabular-nums">
                          {params.clahe_clip_limit.toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={5}
                        step={0.2}
                        value={params.clahe_clip_limit}
                        onChange={(e) =>
                          setParams({ ...params, clahe_clip_limit: Number(e.target.value) })
                        }
                        className="w-full accent-navy"
                      />
                    </div>
                    <label className="flex items-center gap-2 text-[13px] text-body cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.apply_sharpen}
                        onChange={(e) =>
                          setParams({ ...params, apply_sharpen: e.target.checked })
                        }
                        className="accent-navy"
                      />
                      Unsharp mask sharpening
                    </label>
                    <div>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="text-body">Sharpen amount</span>
                        <span className="text-muted tabular-nums">
                          {params.sharpen_amount.toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={2}
                        step={0.1}
                        value={params.sharpen_amount}
                        onChange={(e) =>
                          setParams({ ...params, sharpen_amount: Number(e.target.value) })
                        }
                        className="w-full accent-navy"
                      />
                    </div>
                  </div>

                  {/* Column 3 */}
                  <div className="space-y-3">
                    <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted">
                      Adaptive Thresholding
                    </div>
                    <label className="flex items-center gap-2 text-[13px] text-body cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.apply_threshold}
                        onChange={(e) =>
                          setParams({ ...params, apply_threshold: e.target.checked })
                        }
                        className="accent-navy"
                      />
                      Enable adaptive thresholding
                    </label>
                    <div>
                      <label className="block text-[12.5px] text-body mb-1">
                        Threshold method
                      </label>
                      <select
                        value={params.threshold_method}
                        onChange={(e) =>
                          setParams({
                            ...params,
                            threshold_method: e.target.value as ThresholdMethod,
                          })
                        }
                        className="w-full px-2.5 py-1.5 rounded-md border border-border-strong bg-surface text-[13px] text-navy"
                      >
                        {THRESH_OPTIONS.map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="text-body">Block size (odd)</span>
                        <span className="text-muted tabular-nums">
                          {params.threshold_block_size}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={3}
                        max={51}
                        step={2}
                        value={params.threshold_block_size}
                        onChange={(e) =>
                          setParams({
                            ...params,
                            threshold_block_size: Number(e.target.value),
                          })
                        }
                        className="w-full accent-navy"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="text-body">Constant C</span>
                        <span className="text-muted tabular-nums">
                          {params.threshold_c}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={-10}
                        max={30}
                        step={1}
                        value={params.threshold_c}
                        onChange={(e) =>
                          setParams({ ...params, threshold_c: Number(e.target.value) })
                        }
                        className="w-full accent-navy"
                      />
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-border">
                  <label className="flex items-center gap-2 text-[13px] text-body cursor-pointer">
                    <input
                      type="checkbox"
                      checked={applyAll}
                      onChange={(e) => setApplyAll(e.target.checked)}
                      className="accent-navy"
                    />
                    Apply to all uploaded pages ({pages.length})
                  </label>
                  <div className="flex items-center gap-2.5">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleProcess(true)}
                      className="px-3.5 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle disabled:opacity-50"
                    >
                      Compare Denoisers
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleProcess(false)}
                      className="px-4 py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-50 inline-flex items-center gap-1.5"
                    >
                      {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                      Process Document
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Side-by-side Image Comparison */}
          {activePage.processing && (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div>
                  <div className="flex items-baseline justify-between pb-2 mb-2.5 border-b border-border">
                    <span className="text-[13.5px] font-semibold text-navy">
                      Original Document
                    </span>
                    <span className="text-[12px] text-muted">{activePage.name}</span>
                  </div>
                  <div className="bg-surface border border-border rounded-md p-2">
                    <img
                      src={activePage.processing.original}
                      alt={`Original ${activePage.name}`}
                      className="w-full h-auto rounded-[3px]"
                    />
                  </div>
                </div>

                <div>
                  <div className="flex items-baseline justify-between pb-2 mb-2.5 border-b border-border">
                    <span className="text-[13.5px] font-semibold text-navy">
                      Processed Output
                    </span>
                    <span className="text-[12px] text-muted">
                      {activePage.processing.params.apply_threshold
                        ? `Adaptive (${activePage.processing.params.threshold_method})`
                        : "Enhanced Grayscale"}{" "}
                      · {activePage.processing.params.denoise_method}
                    </span>
                  </div>
                  <div className="bg-surface border border-border rounded-md p-2">
                    <img
                      src={activePage.processing.final_output}
                      alt={`Processed ${activePage.name}`}
                      className="w-full h-auto rounded-[3px]"
                    />
                  </div>
                </div>
              </div>

              {/* Metrics Strip */}
              <div className="bg-surface border border-border rounded-md px-4 py-3 flex flex-wrap gap-8">
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Resolution
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy mt-0.5 tabular-nums">
                    {activePage.processing.metrics.resolution}
                  </div>
                </div>
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Contrast (Std Dev)
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy mt-0.5 tabular-nums">
                    {activePage.processing.metrics.contrast_before} →{" "}
                    {activePage.processing.metrics.contrast_after}
                  </div>
                </div>
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Sharpness (Laplacian Var)
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy mt-0.5 tabular-nums">
                    {activePage.processing.metrics.sharpness_before} →{" "}
                    {activePage.processing.metrics.sharpness_after}
                  </div>
                </div>
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Deskew Angle
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy mt-0.5 tabular-nums">
                    {activePage.processing.metrics.deskew_angle}°
                  </div>
                </div>
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Workspace Pages
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy mt-0.5 tabular-nums">
                    {pages.length}
                  </div>
                </div>
              </div>

              {/* Intermediate stages */}
              {activePage.processing.stages && (
                <div className="bg-surface border border-border rounded-md">
                  <button
                    type="button"
                    onClick={() => setStagesOpen((o) => !o)}
                    className="w-full flex items-center justify-between px-4 py-3 text-[13.5px] font-medium text-navy hover:bg-subtle/50"
                  >
                    <span>Intermediate Pipeline Stages</span>
                    {stagesOpen ? (
                      <ChevronDown className="w-4 h-4 text-muted" />
                    ) : (
                      <ChevronRight className="w-4 h-4 text-muted" />
                    )}
                  </button>
                  {stagesOpen && (
                    <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 px-4 pb-4 pt-2 border-t border-border">
                      {(
                        [
                          ["1. Grayscale", activePage.processing.stages.grayscale],
                          [
                            `2. Denoised (${activePage.processing.params.denoise_method})`,
                            activePage.processing.stages.denoised,
                          ],
                          ["3. Enhanced", activePage.processing.stages.enhanced],
                          [
                            "4. Adaptive Threshold",
                            activePage.processing.stages.thresholded,
                          ],
                        ] as const
                      ).map(([label, src]) => (
                        <div key={label}>
                          <img
                            src={src}
                            alt={label}
                            className="w-full h-auto border border-border rounded-[4px] bg-white p-1"
                          />
                          <p className="text-[11.5px] text-muted mt-1">{label}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* 3-way Denoiser Comparison */}
              {activePage.processing.comparisons && (
                <div className="bg-surface border border-border rounded-md p-4">
                  <div className="text-[13px] font-semibold text-navy mb-3">
                    Method Comparison: Gaussian vs Bilateral vs CLAHE Only
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {activePage.processing.comparisons.map((cmp) => (
                      <div key={cmp.label}>
                        <img
                          src={cmp.image}
                          alt={cmp.label}
                          className="w-full h-auto border border-border rounded-[4px] p-1"
                        />
                        <div className="text-[12.5px] font-medium text-navy mt-1.5">
                          {cmp.label}
                        </div>
                        <div className="text-[11.5px] text-muted tabular-nums">
                          Contrast: {cmp.metrics.contrast_after} · Sharpness:{" "}
                          {cmp.metrics.sharpness_after}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Bottom Action Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-border">
                <p className="text-[12.5px] text-muted">
                  Review original and processed scans before running OCR extraction.
                </p>
                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={handleDownloadProcessed}
                    className="px-3.5 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle inline-flex items-center gap-1.5"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download Processed PNG
                  </button>
                  <button
                    type="button"
                    onClick={onNext}
                    className="px-4 py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover"
                  >
                    Continue to OCR & Extraction
                  </button>
                </div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}
