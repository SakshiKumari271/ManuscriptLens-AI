"use client";

import { useState } from "react";
import { Check, Copy, Download, Loader2, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type {
  ProcessingParams,
  SampleManuscript,
  SystemStatus,
  WorkspacePage,
} from "@/lib/types";

interface Props {
  pages: WorkspacePage[];
  activeIdx: number;
  setActiveIdx: (idx: number) => void;
  onUpdatePage: (idx: number, patch: Partial<WorkspacePage>) => void;
  params: ProcessingParams;
  manuscriptText: string;
  manuscriptLabel: string;
  setManuscriptText: (text: string, label?: string) => void;
  samples: SampleManuscript[];
  status: SystemStatus | null;
  onAddedToKB: () => void;
}

export function OcrExtractionView({
  pages,
  activeIdx,
  setActiveIdx,
  onUpdatePage,
  params,
  manuscriptText,
  manuscriptLabel,
  setManuscriptText,
  samples,
  status,
  onAddedToKB,
}: Props) {
  const [previewTab, setPreviewTab] = useState<"original" | "processed" | "boxes">(
    "original"
  );
  const [sourceChoice, setSourceChoice] = useState<"processed" | "enhanced" | "original">(
    "processed"
  );
  const [includeEnglish, setIncludeEnglish] = useState(false);
  const [paragraphMode, setParagraphMode] = useState(false);
  const [minConf, setMinConf] = useState(0.15);
  const [extractAll, setExtractAll] = useState(false);
  const [selectedSample, setSelectedSample] = useState(samples[0]?.name || "");
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [message, setMessage] = useState<{ kind: "ok" | "err"; text: string } | null>(
    null
  );

  const activePage = pages[activeIdx] || null;
  const lastOcr = activePage?.ocr || null;
  const ocrAvailable = status ? status.ocr.available : true;

  async function handleRunOcr() {
    if (!activePage) return;
    setMessage(null);
    setBusy(true);
    try {
      const targetIndices = extractAll ? pages.map((_, i) => i) : [activeIdx];
      const parts: string[] = [];

      for (let idx = 0; idx < targetIndices.length; idx += 1) {
        const pageIndex = targetIndices[idx];
        const target = pages[pageIndex];
        const res = await api.extractOcr(target.file, params, {
          sourceChoice,
          includeEnglish,
          paragraph: paragraphMode,
          minConfidence: minConf,
        });
        onUpdatePage(pageIndex, { ocr: res, extractedText: res.text });
        if (res.success && res.text) {
          parts.push(
            targetIndices.length > 1
              ? `--- Page ${pageIndex + 1} (${target.name}) ---\n${res.text}`
              : res.text
          );
        } else if (!res.success && res.error_message) {
          setMessage({ kind: "err", text: `${target.name}: ${res.error_message}` });
        }
      }

      if (parts.length > 0) {
        setManuscriptText(
          parts.join("\n\n"),
          targetIndices.length > 1
            ? `OCR Batch (${targetIndices.length} pages)`
            : activePage.name
        );
        if (targetIndices.length === 1) setPreviewTab("boxes");
        setMessage({
          kind: "ok",
          text: `Extracted text from ${parts.length} page(s). Review and edit before adding to the Knowledge Base.`,
        });
      }
    } catch (err) {
      setMessage({
        kind: "err",
        text: err instanceof Error ? err.message : "OCR extraction failed.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleLoadSample() {
    const sample = samples.find((s) => s.name === selectedSample) || samples[0];
    if (!sample) return;
    setManuscriptText(sample.text, sample.name);
    try {
      await api.addKBText({
        document_name: sample.name,
        text: sample.text,
        source_type: "sample",
        page_number: 1,
      });
      onAddedToKB();
      setMessage({ kind: "ok", text: `Loaded sample '${sample.name}' and added to Knowledge Base.` });
    } catch {
      setMessage({ kind: "ok", text: `Loaded sample '${sample.name}' into editor.` });
    }
  }

  async function handleAddToKB() {
    const trimmed = manuscriptText.trim();
    if (!trimmed) return;
    setMessage(null);
    try {
      const name = manuscriptLabel || activePage?.name || "OCR Manuscript";
      await api.addKBText({
        document_name: name,
        text: trimmed,
        source_type: "ocr",
        page_number: activePage ? activeIdx + 1 : 1,
      });
      onAddedToKB();
      setMessage({ kind: "ok", text: `Added '${name}' to Knowledge Base.` });
    } catch (err) {
      setMessage({
        kind: "err",
        text: err instanceof Error ? err.message : "Failed to add document to KB.",
      });
    }
  }

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(manuscriptText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // clipboard fallback ignored
    }
  }

  function handleDownloadTxt() {
    const blob = new Blob([manuscriptText], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "extracted_manuscript.txt";
    link.click();
    URL.revokeObjectURL(url);
  }

  const charCount = manuscriptText.trim().length;
  const wordCount = charCount ? manuscriptText.trim().split(/\s+/).length : 0;

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-[24px] font-semibold tracking-tight text-navy leading-tight">
            OCR & Extraction
          </h1>
          <p className="text-[14px] text-muted mt-1">
            Extract Devanagari text using EasyOCR, inspect bounding boxes, correct errors manually,
            and save text to the Knowledge Base.
          </p>
        </div>

        {samples.length > 0 && (
          <div className="flex items-center gap-2">
            <select
              value={selectedSample || samples[0].name}
              onChange={(e) => setSelectedSample(e.target.value)}
              className="px-2.5 py-2 rounded-md border border-border-strong bg-surface text-[12.5px] text-navy max-w-[240px]"
            >
              {samples.map((s) => (
                <option key={s.name} value={s.name}>
                  {s.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={handleLoadSample}
              className="px-3 py-2 rounded-md border border-border-strong bg-surface text-navy text-[12.5px] font-medium hover:bg-subtle whitespace-nowrap"
            >
              Load Sample Text
            </button>
          </div>
        )}
      </div>

      {/* Scope notice */}
      <div className="px-4 py-2.5 rounded border border-[#EAE0D0] border-l-[3px] border-l-bronze bg-warning-bg text-[12.5px] text-[#4B4337] leading-relaxed">
        {!ocrAvailable && status ? (
          <>
            <strong>EasyOCR Unavailable:</strong> {status.ocr.detail}. You can still edit text
            manually or load a built-in Devanagari sample above.
          </>
        ) : (
          <>
            <strong>OCR Scope:</strong> EasyOCR&apos;s pretrained <code>hi</code> model targets
            modern printed Devanagari. Reliable handwritten Sanskrit recognition is not claimed
            without benchmarking in the <strong>OCR Evaluation Lab</strong>.
          </>
        )}
      </div>

      {message && (
        <div
          className={`px-4 py-2.5 rounded border text-[13px] ${
            message.kind === "ok"
              ? "border-[#CFE3DC] border-l-[3px] border-l-success bg-success-bg text-[#1F4E42]"
              : "border-[#E5B8B8] border-l-[3px] border-l-danger bg-danger-bg text-danger"
          }`}
        >
          {message.text}
        </div>
      )}

      {pages.length > 0 && (
        <div className="flex items-center gap-2.5">
          <label className="text-[12px] font-medium text-muted">Active page</label>
          <select
            value={activeIdx}
            onChange={(e) => {
              const next = Number(e.target.value);
              setActiveIdx(next);
              if (pages[next]?.extractedText) {
                setManuscriptText(pages[next].extractedText, pages[next].name);
              }
            }}
            className="px-3 py-1.5 rounded-md border border-border-strong bg-surface text-[13px] text-navy"
          >
            {pages.map((p, i) => (
              <option key={p.id} value={i}>
                Page {i + 1} · {p.name}
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Main two-pane layout */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        {/* Left: Previews + OCR controls */}
        <div className="space-y-4">
          <div className="flex items-baseline justify-between pb-2 border-b border-border">
            <span className="text-[13.5px] font-semibold text-navy">Document Previews</span>
            <span className="text-[12px] text-muted">Visual reference</span>
          </div>

          {!activePage ? (
            <div className="bg-surface border border-dashed border-border-strong rounded-md p-10 text-center">
              <p className="text-[14px] font-semibold text-navy">No scan uploaded</p>
              <p className="text-[13px] text-muted mt-1">
                Upload scans in <strong>Document Workspace</strong> to run EasyOCR, or paste text /
                load a sample directly in the editor.
              </p>
            </div>
          ) : (
            <>
              <div className="flex items-center gap-1 border-b border-border">
                {(
                  [
                    ["original", "Original"],
                    ["processed", "Processed"],
                    ...(lastOcr?.annotated_image ? [["boxes", "Detected Regions"] as const] : []),
                  ] as Array<["original" | "processed" | "boxes", string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setPreviewTab(id)}
                    className={`px-3 py-2 text-[12.5px] font-medium border-b-2 -mb-[1px] transition-colors ${
                      previewTab === id
                        ? "border-navy text-navy"
                        : "border-transparent text-muted hover:text-navy"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="bg-surface border border-border rounded-md p-2">
                {previewTab === "original" && (
                  <img
                    src={activePage.processing?.original || activePage.previewUrl}
                    alt="Original manuscript"
                    className="w-full h-auto rounded-[3px]"
                  />
                )}
                {previewTab === "processed" && activePage.processing && (
                  <img
                    src={activePage.processing.final_output}
                    alt="Processed manuscript"
                    className="w-full h-auto rounded-[3px]"
                  />
                )}
                {previewTab === "boxes" && lastOcr?.annotated_image && (
                  <>
                    <img
                      src={lastOcr.annotated_image}
                      alt="Detected OCR regions"
                      className="w-full h-auto rounded-[3px]"
                    />
                    <p className="text-[11.5px] text-muted mt-2 px-1">
                      Navy: conf ≥ 0.50 · Red: conf &lt; 0.50 · Slate: conf N/A (paragraph mode)
                    </p>
                  </>
                )}
              </div>

              {/* Controls */}
              <div className="bg-surface border border-border rounded-md p-4 space-y-3">
                <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted">
                  EasyOCR Extraction
                </div>
                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-2.5">
                    <div>
                      <label className="block text-[12px] text-body mb-1">Source image</label>
                      <select
                        value={sourceChoice}
                        onChange={(e) =>
                          setSourceChoice(
                            e.target.value as "processed" | "enhanced" | "original"
                          )
                        }
                        className="w-full px-2.5 py-1.5 rounded-md border border-border-strong bg-surface text-[12.5px] text-navy"
                      >
                        <option value="processed">Processed output</option>
                        <option value="enhanced">Enhanced grayscale</option>
                        <option value="original">Original image</option>
                      </select>
                    </div>
                    <div>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="text-body">Min confidence</span>
                        <span className="text-muted tabular-nums">{minConf.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={0.9}
                        step={0.05}
                        value={minConf}
                        onChange={(e) => setMinConf(Number(e.target.value))}
                        className="w-full accent-navy"
                      />
                    </div>
                  </div>
                  <div className="space-y-2 pt-5">
                    <label className="flex items-center gap-2 text-[12.5px] text-body cursor-pointer">
                      <input
                        type="checkbox"
                        checked={includeEnglish}
                        onChange={(e) => setIncludeEnglish(e.target.checked)}
                        className="accent-navy"
                      />
                      Include English (en)
                    </label>
                    <label className="flex items-center gap-2 text-[12.5px] text-body cursor-pointer">
                      <input
                        type="checkbox"
                        checked={paragraphMode}
                        onChange={(e) => setParagraphMode(e.target.checked)}
                        className="accent-navy"
                      />
                      Merge nearby lines (paragraph)
                    </label>
                    <label
                      className={`flex items-center gap-2 text-[12.5px] ${
                        pages.length <= 1 ? "text-muted opacity-60" : "text-body cursor-pointer"
                      }`}
                    >
                      <input
                        type="checkbox"
                        disabled={pages.length <= 1}
                        checked={extractAll}
                        onChange={(e) => setExtractAll(e.target.checked)}
                        className="accent-navy"
                      />
                      Extract all pages ({pages.length})
                    </label>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={busy || !ocrAvailable}
                  onClick={handleRunOcr}
                  className="w-full py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-50 inline-flex items-center justify-center gap-2"
                >
                  {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  Run OCR Extraction
                </button>
              </div>
            </>
          )}
        </div>

        {/* Right: Editable Text & Honest Confidence */}
        <div className="space-y-3">
          <div className="flex items-baseline justify-between pb-2 border-b border-border">
            <span className="text-[13.5px] font-semibold text-navy">Extracted Text</span>
            <span className="text-[12px] text-muted truncate max-w-[240px]">
              {manuscriptLabel || "Editable transcription"}
            </span>
          </div>

          {lastOcr && lastOcr.success && lastOcr.blocks.length > 0 && (
            <div>
              <div className="bg-surface border border-border rounded-md px-4 py-2.5 flex flex-wrap gap-7">
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    OCR Regions
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy tabular-nums">
                    {lastOcr.blocks.length}
                  </div>
                </div>
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Mean Confidence
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy tabular-nums">
                    {lastOcr.mean_confidence !== null
                      ? `${(lastOcr.mean_confidence * 100).toFixed(1)}%`
                      : "N/A"}
                  </div>
                </div>
                <div>
                  <div className="text-[10.5px] uppercase tracking-[0.06em] text-muted font-medium">
                    Languages
                  </div>
                  <div className="text-[13.5px] font-semibold text-navy">
                    {lastOcr.languages.join(", ")}
                  </div>
                </div>
              </div>
              {lastOcr.mean_confidence === null && (
                <p className="text-[11.5px] text-muted mt-1">
                  Confidence scores are not returned by EasyOCR in paragraph mode.
                </p>
              )}
            </div>
          )}

          <textarea
            value={manuscriptText}
            onChange={(e) => {
              setManuscriptText(e.target.value, manuscriptLabel);
              if (activePage) onUpdatePage(activeIdx, { extractedText: e.target.value });
            }}
            rows={16}
            placeholder="Run EasyOCR on the document, paste Devanagari/Hindi text here, or load a sample manuscript from the top right…"
            className="w-full devanagari-text text-[14px] bg-surface text-body border border-border-strong rounded-md p-3.5 focus:outline-none focus:border-navy resize-y"
          />

          <p className="text-[12px] text-muted tabular-nums">
            {charCount.toLocaleString()} characters · {wordCount.toLocaleString()} words
          </p>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={charCount === 0}
              onClick={handleCopy}
              className="px-3 py-2 rounded-md border border-border-strong bg-surface text-navy text-[12.5px] font-medium hover:bg-subtle disabled:opacity-40 inline-flex items-center gap-1.5"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-success" /> Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" /> Copy Text
                </>
              )}
            </button>
            <button
              type="button"
              disabled={charCount === 0}
              onClick={handleDownloadTxt}
              className="px-3 py-2 rounded-md border border-border-strong bg-surface text-navy text-[12.5px] font-medium hover:bg-subtle disabled:opacity-40 inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Download .txt
            </button>
            <button
              type="button"
              disabled={charCount === 0}
              onClick={handleAddToKB}
              className="px-3.5 py-2 rounded-md bg-navy text-white text-[12.5px] font-medium hover:bg-navy-hover disabled:opacity-40"
            >
              Add to Knowledge Base
            </button>
            <button
              type="button"
              disabled={charCount === 0}
              onClick={() => setManuscriptText("", "")}
              className="px-2.5 py-2 rounded-md border border-border bg-surface text-muted text-[12.5px] hover:text-danger disabled:opacity-40 inline-flex items-center gap-1"
            >
              <Trash2 className="w-3.5 h-3.5" /> Clear
            </button>
          </div>

          {lastOcr && lastOcr.success && lastOcr.blocks.length > 0 && (
            <details className="bg-surface border border-border rounded-md mt-2">
              <summary className="px-3.5 py-2.5 text-[12.5px] font-medium text-navy cursor-pointer">
                OCR Region Breakdown ({lastOcr.blocks.length} detections)
              </summary>
              <div className="border-t border-border max-h-60 overflow-y-auto">
                <table className="w-full text-[12.5px]">
                  <thead className="bg-canvas text-muted text-[11px] uppercase tracking-wider sticky top-0">
                    <tr>
                      <th className="text-left px-3 py-2 w-10">#</th>
                      <th className="text-left px-3 py-2">Text</th>
                      <th className="text-right px-3 py-2 w-24">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {lastOcr.blocks.map((b, i) => (
                      <tr key={i}>
                        <td className="px-3 py-1.5 text-muted tabular-nums">{i + 1}</td>
                        <td className="px-3 py-1.5 devanagari-text text-body">{b.text}</td>
                        <td className="px-3 py-1.5 text-right tabular-nums text-navy">
                          {b.confidence !== null ? b.confidence.toFixed(3) : "N/A"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </div>
      </div>
    </div>
  );
}
