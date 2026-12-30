"use client";

import { useState } from "react";
import { Loader2 } from "lucide-react";
import { api } from "@/lib/api";
import type { EvaluationReport } from "@/lib/types";

interface Props {
  manuscriptText: string;
}

export function EvaluationLabView({ manuscriptText }: Props) {
  const [reference, setReference] = useState("");
  const [hypothesis, setHypothesis] = useState(manuscriptText || "");
  const [normUnicode, setNormUnicode] = useState(true);
  const [collapseWs, setCollapseWs] = useState(true);
  const [ignorePunct, setIgnorePunct] = useState(false);
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleCompute() {
    setError(null);
    setBusy(true);
    try {
      const res = await api.evaluateOcr({
        reference_text: reference,
        hypothesis_text: hypothesis,
        normalize_unicode: normUnicode,
        collapse_whitespace: collapseWs,
        ignore_punctuation: ignorePunct,
      });
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed.");
    } finally {
      setBusy(false);
    }
  }

  const barMax = report
    ? Math.max(
        1,
        report.correct_words,
        report.substitutions,
        report.insertions,
        report.deletions
      )
    : 1;

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="pb-4 border-b border-border">
        <h1 className="text-[24px] font-semibold tracking-tight text-navy leading-tight">
          OCR Evaluation Lab
        </h1>
        <p className="text-[14px] text-muted mt-1">
          Measure exact Character Error Rate (CER), Word Error Rate (WER), and Levenshtein edit
          distances by comparing OCR output against manually verified ground truth.
        </p>
      </div>

      {/* Options */}
      <div className="flex flex-wrap items-center gap-6 text-[13px] text-body">
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={normUnicode}
            onChange={(e) => setNormUnicode(e.target.checked)}
            className="accent-navy"
          />
          Normalize Unicode (NFC)
        </label>
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={collapseWs}
            onChange={(e) => setCollapseWs(e.target.checked)}
            className="accent-navy"
          />
          Collapse extra whitespace
        </label>
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={ignorePunct}
            onChange={(e) => setIgnorePunct(e.target.checked)}
            className="accent-navy"
          />
          Ignore punctuation & dandas (। ॥)
        </label>
      </div>

      {/* Dual text areas */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div>
          <div className="flex items-baseline justify-between pb-2 mb-2 border-b border-border">
            <span className="text-[13.5px] font-semibold text-navy">
              Ground-Truth Reference
            </span>
            <span className="text-[12px] text-muted">Manually verified text</span>
          </div>
          <textarea
            value={reference}
            onChange={(e) => setReference(e.target.value)}
            rows={9}
            placeholder="Paste or type the manually verified transcription here…"
            className="w-full devanagari-text text-[14px] bg-surface text-body border border-border-strong rounded-md p-3.5 focus:outline-none focus:border-navy resize-y"
          />
        </div>

        <div>
          <div className="flex items-baseline justify-between pb-2 mb-2 border-b border-border">
            <span className="text-[13.5px] font-semibold text-navy">
              OCR Output (Hypothesis)
            </span>
            {manuscriptText.trim() && (
              <button
                type="button"
                onClick={() => setHypothesis(manuscriptText)}
                className="text-[12px] text-navy hover:underline font-medium"
              >
                Use current OCR text
              </button>
            )}
          </div>
          <textarea
            value={hypothesis}
            onChange={(e) => setHypothesis(e.target.value)}
            rows={9}
            placeholder="Paste OCR output to benchmark against the reference…"
            className="w-full devanagari-text text-[14px] bg-surface text-body border border-border-strong rounded-md p-3.5 focus:outline-none focus:border-navy resize-y"
          />
        </div>
      </div>

      {error && (
        <div className="px-4 py-2.5 rounded border border-[#E5B8B8] border-l-[3px] border-l-danger bg-danger-bg text-danger text-[13px]">
          {error}
        </div>
      )}

      <div className="flex items-center gap-2.5">
        <button
          type="button"
          disabled={busy}
          onClick={handleCompute}
          className="px-4 py-2 rounded-md bg-navy text-white text-[13px] font-medium hover:bg-navy-hover disabled:opacity-50 inline-flex items-center gap-2"
        >
          {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
          Compute CER & WER
        </button>
        {report && (
          <button
            type="button"
            onClick={() => setReport(null)}
            className="px-3.5 py-2 rounded-md border border-border-strong bg-surface text-navy text-[13px] font-medium hover:bg-subtle"
          >
            Reset Report
          </button>
        )}
      </div>

      {report && (
        <div className="space-y-5 pt-2">
          {/* KPI Grid */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-surface border border-border rounded-md p-4">
              <div className="text-[11px] uppercase tracking-[0.06em] text-muted font-semibold">
                Character Error Rate (CER)
              </div>
              <div className="text-[24px] font-semibold text-navy mt-1 tabular-nums">
                {(report.cer * 100).toFixed(2)}%
              </div>
              <div className="text-[12px] text-muted mt-0.5 tabular-nums">
                {report.char_distance} / {report.ref_chars} chars
              </div>
            </div>
            <div className="bg-surface border border-border rounded-md p-4">
              <div className="text-[11px] uppercase tracking-[0.06em] text-muted font-semibold">
                Word Error Rate (WER)
              </div>
              <div className="text-[24px] font-semibold text-navy mt-1 tabular-nums">
                {(report.wer * 100).toFixed(2)}%
              </div>
              <div className="text-[12px] text-muted mt-0.5 tabular-nums">
                {report.word_distance} / {report.ref_words} words
              </div>
            </div>
            <div className="bg-surface border border-border rounded-md p-4">
              <div className="text-[11px] uppercase tracking-[0.06em] text-muted font-semibold">
                Character Edit Distance
              </div>
              <div className="text-[24px] font-semibold text-navy mt-1 tabular-nums">
                {report.char_distance}
              </div>
              <div className="text-[12px] text-muted mt-0.5 tabular-nums">
                Ref: {report.ref_chars} · Hyp: {report.hyp_chars}
              </div>
            </div>
            <div className="bg-surface border border-border rounded-md p-4">
              <div className="text-[11px] uppercase tracking-[0.06em] text-muted font-semibold">
                Word Edit Distance
              </div>
              <div className="text-[24px] font-semibold text-navy mt-1 tabular-nums">
                {report.word_distance}
              </div>
              <div className="text-[12px] text-muted mt-0.5">
                Exact match: {report.exact_match ? "Yes" : "No"}
              </div>
            </div>
          </div>

          {/* Chart + Diff */}
          <div className="grid grid-cols-1 lg:grid-cols-[1fr_1.4fr] gap-6">
            <div className="bg-surface border border-border rounded-md p-4">
              <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted mb-4">
                Word-Level Operation Breakdown
              </div>
              <div className="space-y-3.5">
                {(
                  [
                    ["Correct", report.correct_words, "bg-success"],
                    ["Substitutions", report.substitutions, "bg-bronze"],
                    ["Insertions", report.insertions, "bg-danger"],
                    ["Deletions", report.deletions, "bg-muted"],
                  ] as const
                ).map(([label, count, colorClass]) => (
                  <div key={label}>
                    <div className="flex justify-between text-[12.5px] mb-1">
                      <span className="text-body font-medium">{label}</span>
                      <span className="text-navy font-semibold tabular-nums">{count}</span>
                    </div>
                    <div className="w-full h-2.5 bg-subtle rounded overflow-hidden">
                      <div
                        className={`h-full ${colorClass} rounded transition-all`}
                        style={{ width: `${(count / barMax) * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-surface border border-border rounded-md p-4">
              <div className="text-[11px] font-semibold uppercase tracking-[0.07em] text-muted mb-3">
                Word Alignment Diff
              </div>
              <div className="devanagari-text text-[14px] leading-[2.1]">
                {report.alignment.map((step, i) => {
                  if (step.op === "equal") {
                    return (
                      <span key={i} className="inline-block px-1 py-0.5 mr-1 text-body">
                        {step.ref_token}
                      </span>
                    );
                  }
                  if (step.op === "substitute") {
                    return (
                      <span
                        key={i}
                        className="inline-block px-1.5 py-0.5 mr-1 rounded-[3px] bg-[#FBF4EA] border-b-2 border-bronze text-[#5E4320]"
                      >
                        {step.ref_token} → {step.hyp_token}
                      </span>
                    );
                  }
                  if (step.op === "insert") {
                    return (
                      <span
                        key={i}
                        className="inline-block px-1.5 py-0.5 mr-1 rounded-[3px] bg-danger-bg text-danger underline"
                      >
                        +{step.hyp_token}
                      </span>
                    );
                  }
                  return (
                    <span
                      key={i}
                      className="inline-block px-1.5 py-0.5 mr-1 rounded-[3px] bg-[#F1F3F6] text-muted line-through"
                    >
                      −{step.ref_token}
                    </span>
                  );
                })}
              </div>
              <p className="text-[11.5px] text-muted mt-3 pt-2.5 border-t border-border">
                Plain = match · Amber = substitution (ref → hyp) · Red + = insertion · Gray − =
                deletion
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
