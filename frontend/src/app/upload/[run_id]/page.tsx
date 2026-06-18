"use client";

import { useParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft, CheckCircle2, XCircle, Loader2, Clock,
  FileText, ChevronDown, AlertTriangle, ExternalLink,
} from "lucide-react";
import { usePipeline, useDocument } from "@/hooks/useDocuments";
import { cn, formatBytes, formatDate, capitalize } from "@/lib/utils";
import type {
  PipelineDocumentDetail, PipelineStage, PipelineRunStatus, DocumentType,
} from "@/lib/types";
import { DOC_TYPE_COLORS } from "@/lib/types";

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
  const [expanded, setExpanded] = useState(false);
  const isFailed = doc.doc_status === "failed";

  return (
    <div className="px-6 py-5 space-y-4">
      {/* File info row — click to expand/collapse detail panel */}
      <button
        className="w-full flex items-start gap-3 text-left group"
        onClick={() => setExpanded((p) => !p)}
      >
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
        <ChevronDown
          className={cn(
            "h-4 w-4 text-gray-400 flex-shrink-0 transition-transform mt-0.5 group-hover:text-gray-600",
            expanded && "rotate-180"
          )}
        />
      </button>

      {/* Stage flow */}
      <StageFlow doc={doc} />

      {/* Expanded detail panel */}
      {expanded && <DocumentDetailPanel doc={doc} />}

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

// ── DocumentDetailPanel ───────────────────────────────────────────────────────

function DocumentDetailPanel({ doc }: { doc: PipelineDocumentDetail }) {
  const { data: docDetail, isLoading } = useDocument(doc.document_id);
  const timings = doc.stage_timings ?? {};
  const completedStageSet = new Set(Object.keys(timings));
  const isCompleted = doc.doc_status === "completed";

  const hasParsingResult = completedStageSet.has("parsing") || isCompleted;
  const hasRoutingResult = (completedStageSet.has("routing") || isCompleted) && doc.document_type != null;
  const hasChunkingResult = (completedStageSet.has("chunking") || isCompleted) && doc.total_chunks != null;
  const hasEmbeddingResult = completedStageSet.has("embedding") || isCompleted;
  const hasStoringResult = isCompleted;

  if (!hasParsingResult) {
    return (
      <div className="rounded-xl bg-gray-50 border border-gray-100 px-4 py-3 text-xs text-gray-400 text-center">
        No stage results yet — document is queued.
      </div>
    );
  }

  return (
    <div className="rounded-xl bg-gray-50 border border-gray-100 overflow-hidden divide-y divide-gray-100">

      {/* ── Parsing ── */}
      {hasParsingResult && (
        <div className="px-4 py-3 space-y-2">
          <SectionHeader label="Parsing" timing={timings.parsing} />
          <div className="flex flex-wrap gap-2">
            {doc.page_count != null && <Pill label="Pages" value={String(doc.page_count)} />}
            {doc.word_count != null && <Pill label="Words" value={doc.word_count.toLocaleString()} />}
            {isLoading ? (
              <Pill label="..." value="loading" dimmed />
            ) : (
              <>
                {docDetail?.has_tables != null && (
                  <Pill
                    label="Tables"
                    value={docDetail.has_tables ? "Detected" : "None"}
                    accent={docDetail.has_tables ? "green" : undefined}
                  />
                )}
                {docDetail?.has_images != null && (
                  <Pill
                    label="Images"
                    value={docDetail.has_images ? "Detected" : "None"}
                    accent={docDetail.has_images ? "blue" : undefined}
                  />
                )}
                {docDetail?.language_detected && (
                  <Pill label="Language" value={docDetail.language_detected.toUpperCase()} />
                )}
              </>
            )}
          </div>
        </div>
      )}

      {/* ── Classification / Routing ── */}
      {hasRoutingResult && (
        <div className="px-4 py-3 space-y-2">
          <SectionHeader label="Classification" timing={timings.routing} />
          <div className="flex items-center gap-3 flex-wrap">
            <span
              className={cn(
                "inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border capitalize",
                DOC_TYPE_COLORS[doc.document_type as DocumentType]
              )}
            >
              {doc.document_type}
            </span>
            {doc.router_confidence != null && (
              <div className="flex items-center gap-2">
                <div className="w-24 h-1.5 bg-gray-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-500 rounded-full"
                    style={{ width: `${doc.router_confidence * 100}%` }}
                  />
                </div>
                <span className="text-xs text-gray-600">
                  {(doc.router_confidence * 100).toFixed(0)}% confidence
                </span>
              </div>
            )}
          </div>
          {!isLoading && docDetail?.router_reasoning && (
            <p className="text-xs text-gray-500 leading-relaxed line-clamp-3 italic">
              &ldquo;{docDetail.router_reasoning}&rdquo;
            </p>
          )}
        </div>
      )}

      {/* ── Chunking ── */}
      {hasChunkingResult && (
        <div className="px-4 py-3 space-y-2">
          <SectionHeader label="Chunking" timing={timings.chunking} />
          <div className="flex flex-wrap gap-2">
            <Pill label="Chunks Created" value={String(doc.total_chunks)} />
          </div>
        </div>
      )}

      {/* ── Embedding ── */}
      {hasEmbeddingResult && (
        <div className="px-4 py-3 space-y-2">
          <SectionHeader label="Embedding" timing={timings.embedding} />
          <div className="flex flex-wrap gap-2">
            <Pill label="Model" value="BGE-large-en-v1.5" />
            <Pill label="Dimensions" value="1024" />
          </div>
        </div>
      )}

      {/* ── Knowledge Store ── */}
      {hasStoringResult && (
        <div className="px-4 py-3 space-y-2">
          <div className="flex items-center justify-between">
            <SectionHeader label="Knowledge Store" timing={timings.storing} />
            <Link
              href={`/documents/${doc.document_id}`}
              className="flex items-center gap-1 text-xs text-blue-600 hover:text-blue-700 font-medium"
              onClick={(e) => e.stopPropagation()}
            >
              View document
              <ExternalLink className="h-3 w-3" />
            </Link>
          </div>
          <div className="flex flex-wrap gap-2">
            {doc.vector_chunks > 0 && (
              <Pill label="Vector Chunks" value={String(doc.vector_chunks)} accent="blue" />
            )}
            {doc.table_count > 0 && (
              <Pill label="Tables" value={String(doc.table_count)} accent="green" />
            )}
            {doc.clause_count > 0 && (
              <Pill label="Clauses" value={String(doc.clause_count)} accent="purple" />
            )}
            {doc.research_chunks > 0 && (
              <Pill label="Research Chunks" value={String(doc.research_chunks)} accent="orange" />
            )}
            {doc.vector_chunks === 0 && doc.table_count === 0 && doc.clause_count === 0 && doc.research_chunks === 0 && (
              <span className="text-xs text-gray-400">No chunks stored</span>
            )}
          </div>
          {!isLoading && docDetail?.doc_summary && (
            <p className="text-xs text-gray-500 leading-relaxed line-clamp-3 mt-1">
              {docDetail.doc_summary}
            </p>
          )}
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

  const wallStartRef = useRef(0);
  const initialElapsedRef = useRef(0);
  const prevStageRef = useRef<string | null>(null);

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

    if (doc.current_stage !== prevStageRef.current) {
      prevStageRef.current = doc.current_stage;

      const completedSecs = Object.values(latestTimingsRef.current ?? {}).reduce((s, t) => s + t, 0);
      const pipelineStart = latestStartedAtRef.current
        ? new Date(latestStartedAtRef.current).getTime()
        : Date.now();
      const stageStartMs = pipelineStart + completedSecs * 1000;

      initialElapsedRef.current = Math.max(0, (Date.now() - stageStartMs) / 1000);
      wallStartRef.current = performance.now();
    }

    const id = setInterval(() => {
      const wallElapsed = (performance.now() - wallStartRef.current) / 1000;
      setElapsed(initialElapsedRef.current + wallElapsed);
    }, 50);
    return () => clearInterval(id);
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

        const fillPct = isDone
          ? 100
          : isCurrent
          ? Math.min(99, doc.stage_progress > 0
              ? doc.stage_progress
              : estimate > 0 ? (elapsed / estimate) * 100 : 50)
          : 0;

        const estimateLabel = estimate > 0 ? `~${estimate}s est.` : null;
        const timingLabel = isDone && timing != null
          ? `${fmtTime(timing)} / ${estimateLabel}`
          : isCurrent
          ? `${fmtTime(elapsed, true)} / ${estimateLabel}`
          : estimateLabel;

        // Inline result hint shown on completed stage cards
        const resultHint = isDone
          ? stage === "parsing" && doc.page_count != null
            ? `${doc.page_count} page${doc.page_count !== 1 ? "s" : ""}`
            : stage === "routing" && doc.document_type
            ? capitalize(doc.document_type)
            : stage === "chunking" && doc.total_chunks != null
            ? `${doc.total_chunks} chunks`
            : stage === "storing" && isCompleted
            ? `${doc.vector_chunks + doc.table_count + doc.clause_count + doc.research_chunks} stored`
            : null
          : null;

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

                {/* Result hint badge */}
                {resultHint && (
                  <span className="text-xs font-medium opacity-80 bg-white/60 rounded-md px-1.5 py-0.5 border border-current/20">
                    {resultHint}
                  </span>
                )}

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

function SectionHeader({ label, timing }: { label: string; timing?: number }) {
  return (
    <div className="flex items-center justify-between">
      <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">{label}</p>
      {timing != null && (
        <span className="text-xs text-gray-400 tabular-nums">{fmtTime(timing)}</span>
      )}
    </div>
  );
}

function Pill({
  label,
  value,
  accent,
  dimmed,
}: {
  label: string;
  value: string;
  accent?: "blue" | "green" | "purple" | "orange";
  dimmed?: boolean;
}) {
  const accentStyles: Record<string, string> = {
    blue: "bg-blue-50 text-blue-700 border-blue-200",
    green: "bg-green-50 text-green-700 border-green-200",
    purple: "bg-purple-50 text-purple-700 border-purple-200",
    orange: "bg-orange-50 text-orange-700 border-orange-200",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs font-medium",
        accent
          ? accentStyles[accent]
          : dimmed
          ? "bg-gray-100 text-gray-400 border-gray-200"
          : "bg-white text-gray-700 border-gray-200"
      )}
    >
      <span className="text-gray-400 font-normal">{label}:</span>
      {value}
    </span>
  );
}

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
