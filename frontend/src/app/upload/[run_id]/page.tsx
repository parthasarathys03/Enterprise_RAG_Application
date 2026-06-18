"use client";

import { useParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft, CheckCircle2, XCircle, Loader2, Clock,
  FileText, ChevronDown, AlertTriangle,
} from "lucide-react";
import { usePipeline } from "@/hooks/useDocuments";
import { cn, formatBytes, formatDate } from "@/lib/utils";
import type { PipelineDocumentDetail, PipelineStage, PipelineRunStatus } from "@/lib/types";

const STAGES: PipelineStage[] = ["queued", "parsing", "routing", "chunking", "embedding", "storing", "done"];
const STAGE_LABELS: Record<string, string> = {
  queued: "Queued", parsing: "Parsing", routing: "Routing",
  chunking: "Chunking", embedding: "Embedding", storing: "Storing", done: "Done",
};

// Rough expected durations (seconds) used for estimated-time display and fill %
const STAGE_ESTIMATES: Record<string, number> = {
  queued: 2, parsing: 20, routing: 3, chunking: 2, embedding: 8, storing: 2, done: 0,
};

function fmtTime(seconds: number, live = false): string {
  if (seconds < 0.05) return "< 0.1s";
  if (live && seconds < 100) return `${seconds.toFixed(2)}s`;
  if (seconds < 10) return `${seconds.toFixed(1)}s`;
  return `${Math.round(seconds)}s`;
}

export default function PipelineDetailPage() {
  const { run_id } = useParams<{ run_id: string }>();
  const { data: run, isLoading, isError } = usePipeline(run_id);

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-64">
        <Loader2 className="h-6 w-6 animate-spin text-blue-500" />
      </div>
    );
  }

  if (isError || !run) {
    return (
      <div className="max-w-4xl mx-auto mt-16 text-center text-gray-500 dark:text-gray-400">
        <AlertTriangle className="h-8 w-8 mx-auto mb-2 text-red-400" />
        Pipeline run not found.
      </div>
    );
  }

  const totalDuration = run.documents.reduce(
    (sum, d) => sum + (d.duration_seconds ?? 0), 0
  );

  return (
    <div className="max-w-6xl mx-auto space-y-6">

      {/* ── Back + header ─────────────────────────────────────── */}
      <div className="flex items-start gap-4">
        <Link
          href="/upload"
          className="mt-1 text-gray-400 dark:text-gray-500 hover:text-gray-600 transition-colors"
        >
          <ArrowLeft className="h-5 w-5" />
        </Link>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-3 flex-wrap">
            <h1 className="text-2xl font-bold text-gray-900 dark:text-gray-100 truncate">{run.name}</h1>
            <StatusBadge status={run.status as PipelineRunStatus} />
          </div>
          {run.description && (
            <p className="text-sm text-gray-500 dark:text-gray-400 mt-0.5">{run.description}</p>
          )}
          <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2 text-xs text-gray-400 dark:text-gray-500">
            {run.domain && <span>{run.domain}{run.sub_domain ? ` › ${run.sub_domain}` : ""}{run.category ? ` › ${run.category}` : ""}</span>}
            <span>Started {formatDate(run.started_at ?? run.created_at)}</span>
            <span className="capitalize">{run.source}</span>
          </div>
        </div>
      </div>

      {/* ── Summary cards ─────────────────────────────────────── */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <StatCard label="Files Found" value={run.files_found} color="text-gray-700 dark:text-gray-300" />
        <StatCard label="Processed" value={run.files_processed} color="text-green-600 dark:text-green-300" />
        <StatCard label="Failed" value={run.files_failed} color="text-red-500" />
        <StatCard
          label="Total Duration"
          value={totalDuration > 0 ? `${totalDuration.toFixed(1)}s` : "—"}
          color="text-blue-600 dark:text-blue-300"
        />
      </div>

      {/* ── Documents ─────────────────────────────────────────── */}
      <div className="bg-white dark:bg-gray-900 rounded-2xl border border-gray-200 dark:border-gray-800 shadow-sm">
        <div className="px-6 py-4 border-b border-gray-100 dark:border-gray-800">
          <h2 className="text-base font-semibold text-gray-900 dark:text-gray-100">
            Documents ({run.documents.length})
          </h2>
        </div>
        <div className="divide-y divide-gray-50">
          {run.documents.length === 0 && (
            <p className="px-6 py-10 text-center text-sm text-gray-400 dark:text-gray-500">No documents in this run.</p>
          )}
          {run.documents.map((doc) => (
            <DocumentRow key={doc.document_id} doc={doc} />
          ))}
        </div>
      </div>
    </div>
  );
}

// ── DocumentRow ───────────────────────────────────────────────────────────────

function DocumentRow({ doc }: { doc: PipelineDocumentDetail }) {
  const isFailed = doc.doc_status === "failed";

  return (
    <div className="px-6 py-5 space-y-4">
      {/* File info row */}
      <div className="flex items-start gap-3">
        <FileText className="h-5 w-5 text-gray-400 dark:text-gray-500 flex-shrink-0 mt-0.5" />
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-medium text-gray-900 dark:text-gray-100 truncate">{doc.original_filename}</span>
            {doc.document_type && (
              <span className="text-xs px-2 py-0.5 rounded-full border border-gray-200 dark:border-gray-800 bg-gray-50 dark:bg-gray-800/50 text-gray-600 dark:text-gray-300 capitalize">
                {doc.document_type}
              </span>
            )}
            {doc.router_confidence != null && (
              <span className="text-xs text-gray-400 dark:text-gray-500">{(doc.router_confidence * 100).toFixed(0)}% confidence</span>
            )}
          </div>
          <div className="flex flex-wrap gap-x-4 text-xs text-gray-400 dark:text-gray-500 mt-0.5">
            <span>{formatBytes(doc.file_size_bytes)}</span>
            {doc.page_count != null && <span>{doc.page_count} pages</span>}
            {doc.word_count != null && <span>{doc.word_count.toLocaleString()} words</span>}
            {doc.doc_status === "completed" ? (
              <>
                {doc.vector_chunks > 0 && <span className="text-blue-500">{doc.vector_chunks} vectors</span>}
                {doc.table_count > 0 && <span className="text-green-600 dark:text-green-300">{doc.table_count} tables</span>}
                {doc.clause_count > 0 && <span className="text-purple-600 dark:text-purple-300">{doc.clause_count} clauses</span>}
                {doc.research_chunks > 0 && <span className="text-orange-500">{doc.research_chunks} chunks</span>}
                {doc.vector_chunks === 0 && doc.table_count === 0 && doc.clause_count === 0 && doc.research_chunks === 0 && (
                  <span>0 chunks</span>
                )}
              </>
            ) : (
              doc.total_chunks != null && doc.total_chunks > 0 && <span>{doc.total_chunks} chunks</span>
            )}
            {doc.duration_seconds != null && <span>{doc.duration_seconds.toFixed(1)}s total</span>}
          </div>
        </div>
        <DocStatusBadge status={doc.doc_status} />
      </div>

      {/* Stage flow */}
      <StageFlow doc={doc} />

      {/* Error message */}
      {isFailed && doc.error_message && (
        <div className="flex items-start gap-2 rounded-lg bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-900 px-3 py-2 text-xs text-red-700 dark:text-red-300">
          <AlertTriangle className="h-3.5 w-3.5 flex-shrink-0 mt-0.5" />
          <span><span className="font-semibold">{doc.error_stage}:</span> {doc.error_message}</span>
        </div>
      )}
    </div>
  );
}

// ── StageFlow ─────────────────────────────────────────────────────────────────

function StageFlow({ doc }: { doc: PipelineDocumentDetail }) {
  const activeIdx = STAGES.indexOf((doc.current_stage ?? "queued") as PipelineStage);
  const isFailed = doc.doc_status === "failed";
  const isCompleted = doc.doc_status === "completed";
  const failedStage = doc.error_stage;

  const [elapsed, setElapsed] = useState(0);

  // Anchors set once when the stage first starts — never updated by background polls.
  // wallStart: performance.now() when we anchored
  // initialElapsed: seconds already spent before this client attached (estimated from DB data)
  const wallStartRef = useRef(0);
  const initialElapsedRef = useRef(0);
  const prevStageRef = useRef<string | null>(null);

  // Mirror latest props in refs so the interval closure can read them without
  // being in the effect dependency array (avoids re-anchoring on every poll).
  const latestTimingsRef = useRef(doc.stage_timings);
  const latestStartedAtRef = useRef(doc.started_at);
  latestTimingsRef.current = doc.stage_timings;
  latestStartedAtRef.current = doc.started_at;

  useEffect(() => {
    if (!doc.current_stage || isCompleted || isFailed) {
      setElapsed(0);
      prevStageRef.current = null;
      return;
    }

    // Only re-anchor when the stage actually changes, not on every background poll.
    if (doc.current_stage !== prevStageRef.current) {
      prevStageRef.current = doc.current_stage;

      const completedSecs = Object.values(latestTimingsRef.current ?? {}).reduce((s, t) => s + t, 0);
      const pipelineStart = latestStartedAtRef.current
        ? new Date(latestStartedAtRef.current).getTime()
        : Date.now();
      const stageStartMs = pipelineStart + completedSecs * 1000;

      // How much of this stage had already elapsed before this client opened the page
      initialElapsedRef.current = Math.max(0, (Date.now() - stageStartMs) / 1000);
      wallStartRef.current = performance.now();
    }

    // 50 ms tick → smooth 2-decimal display
    const id = setInterval(() => {
      const wallElapsed = (performance.now() - wallStartRef.current) / 1000;
      setElapsed(initialElapsedRef.current + wallElapsed);
    }, 50);
    return () => clearInterval(id);
  // Only re-run when the stage itself changes, not when poll data refreshes.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc.current_stage, isCompleted, isFailed]);

  return (
    <div className="flex flex-col items-center gap-0 py-2">
      {STAGES.map((stage, idx) => {
        const timing = doc.stage_timings?.[stage];
        const estimate = STAGE_ESTIMATES[stage] ?? 5;
        const isError = isFailed && stage === failedStage;
        const isDone = (idx < activeIdx || isCompleted) && !isError;
        const isCurrent = stage === doc.current_stage && !isDone && !isFailed;
        const isPending = !isDone && !isCurrent && !isError;

        // Fill percentage for the sweep animation
        const fillPct = isDone
          ? 100
          : isCurrent
          ? Math.min(99, doc.stage_progress > 0
              ? doc.stage_progress
              : estimate > 0 ? (elapsed / estimate) * 100 : 50)
          : 0;

        // Right-side timing label — always show estimate; replace with actual when done
        const estimateLabel = estimate > 0 ? `~${estimate}s est.` : null;
        const timingLabel = isDone && timing != null
          ? `${fmtTime(timing)} / ${estimateLabel}`
          : isCurrent
          ? `${fmtTime(elapsed, true)} / ${estimateLabel}`
          : estimateLabel;

        return (
          <div key={stage} className="flex flex-col items-center">
            <div
              className={cn(
                "relative overflow-hidden rounded-xl w-80 shadow-sm border transition-colors",
                isDone && !isError && "border-green-200 dark:border-green-900 text-green-700 dark:text-green-300",
                isCurrent && !isFailed && "border-blue-300 dark:border-blue-900 text-blue-700 dark:text-blue-300",
                isError && "border-red-200 dark:border-red-900 text-red-700 dark:text-red-300",
                isPending && "border-gray-200 dark:border-gray-800 text-gray-400 dark:text-gray-500",
              )}
            >
              {/* Fill sweep */}
              <div
                className={cn(
                  "absolute inset-0 transition-all duration-500 ease-out",
                  isDone && !isError && "bg-green-100 dark:bg-green-950",
                  isCurrent && !isFailed && "bg-blue-100 dark:bg-blue-950",
                  isError && "bg-red-100 dark:bg-red-950",
                  isPending && "bg-gray-50 dark:bg-gray-800/50",
                )}
                style={{ width: `${fillPct}%` }}
              />
              {/* Unfilled background */}
              <div
                className={cn(
                  "absolute inset-0",
                  isDone && !isError && "bg-green-50 dark:bg-green-950",
                  isCurrent && !isFailed && "bg-blue-50/40",
                  isError && "bg-red-50 dark:bg-red-950",
                  isPending && "bg-gray-50 dark:bg-gray-800/50",
                )}
              />

              {/* Content */}
              <div className="relative z-10 flex items-center gap-3 px-5 py-4">
                <div className="flex-shrink-0">
                  {isDone && !isError && <CheckCircle2 className="h-5 w-5" />}
                  {isCurrent && !isFailed && <Loader2 className="h-5 w-5 animate-spin" />}
                  {isError && <XCircle className="h-5 w-5" />}
                  {isPending && <Clock className="h-5 w-5" />}
                </div>
                <span className="text-sm font-semibold">{STAGE_LABELS[stage]}</span>
                {timingLabel && (
                  <span className="ml-auto text-xs font-normal opacity-70 tabular-nums whitespace-nowrap">
                    {timingLabel}
                  </span>
                )}
              </div>
            </div>

            {idx < STAGES.length - 1 && (
              <div className="py-1">
                <ChevronDown className="h-4 w-4 text-gray-300" />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

// ── Small helpers ─────────────────────────────────────────────────────────────

function StatCard({ label, value, color }: { label: string; value: number | string; color: string }) {
  return (
    <div className="bg-white dark:bg-gray-900 rounded-xl border border-gray-200 dark:border-gray-800 shadow-sm px-4 py-3">
      <p className="text-xs text-gray-400 dark:text-gray-500 font-medium">{label}</p>
      <p className={cn("text-2xl font-bold mt-0.5", color)}>{value}</p>
    </div>
  );
}

function StatusBadge({ status }: { status: PipelineRunStatus }) {
  const styles: Record<PipelineRunStatus, string> = {
    completed: "bg-green-50 dark:bg-green-950 text-green-700 dark:text-green-300 border-green-200 dark:border-green-900",
    failed: "bg-red-50 dark:bg-red-950 text-red-700 dark:text-red-300 border-red-200 dark:border-red-900",
    running: "bg-blue-50 dark:bg-blue-950 text-blue-700 dark:text-blue-300 border-blue-200 dark:border-blue-900",
    empty: "bg-gray-50 dark:bg-gray-800/50 text-gray-500 dark:text-gray-400 border-gray-200 dark:border-gray-800",
  };
  const labels: Record<PipelineRunStatus, string> = {
    completed: "Completed", failed: "Failed", running: "Processing", empty: "Empty",
  };
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium", styles[status])}>
      {status === "running" && <Loader2 className="h-3 w-3 animate-spin" />}
      {labels[status]}
    </span>
  );
}

function DocStatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    completed: "text-green-600 dark:text-green-300", failed: "text-red-500",
    parsing: "text-blue-500", routing: "text-blue-500",
    chunking: "text-blue-500", embedding: "text-blue-500",
    storing: "text-blue-500", uploaded: "text-gray-400 dark:text-gray-500",
  };
  const processing = ["parsing", "routing", "chunking", "embedding", "storing"].includes(status);
  return (
    <span className={cn("flex items-center gap-1 text-xs font-medium capitalize", map[status] ?? "text-gray-400 dark:text-gray-500")}>
      {processing && <Loader2 className="h-3 w-3 animate-spin" />}
      {status === "completed" && <CheckCircle2 className="h-3 w-3" />}
      {status === "failed" && <XCircle className="h-3 w-3" />}
      {status}
    </span>
  );
}
