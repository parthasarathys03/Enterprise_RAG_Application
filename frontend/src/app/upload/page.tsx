"use client";

import { useState, useCallback, useRef, useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Upload,
  HardDrive,
  Globe,
  Play,
  X,
  RefreshCw,
  FileText,
  CheckCircle2,
  XCircle,
  Loader2,
  Clock,
  ChevronDown,
  Trash2,
} from "lucide-react";
import Link from "next/link";
import { FileDropzone } from "@/components/upload/FileDropzone";
import { apiClient } from "@/lib/api-client";
import { usePipelines, useDeletePipeline, useRenamePipeline, useClearAllPipelines } from "@/hooks/useDocuments";
import { cn, formatBytes, formatDate } from "@/lib/utils";
import { TAXONOMY } from "@/lib/taxonomy";
import type { PipelineRunSummary, PipelineSource } from "@/lib/types";

interface StagedFile {
  id: string;
  file: File;
}

export default function UploadPage() {
  const qc = useQueryClient();
  const { data: runs, isFetching, refetch } = usePipelines({ limit: 10 });
  const { mutate: deleteRun } = useDeletePipeline();
  const { mutate: renameRun } = useRenamePipeline();
  const { mutate: clearAll, isPending: clearingAll } = useClearAllPipelines();

  const domains = Object.keys(TAXONOMY);

  const [source, setSource] = useState<PipelineSource>("local");
  const [pipelineName, setPipelineName] = useState("");
  const [description, setDescription] = useState("");
  // Tracks whether the user typed their own description. When true, leaf
  // selection must NOT overwrite it; auto-fill resumes only if they clear it.
  const [descriptionEdited, setDescriptionEdited] = useState(false);

  // No defaults — user picks one level at a time.
  const [domain, setDomain] = useState("");
  const [subDomain, setSubDomain] = useState("");
  const [category, setCategory] = useState("");
  const [subCategory, setSubCategory] = useState("");

  const subDomains =
    domain && TAXONOMY[domain] ? Object.keys(TAXONOMY[domain]) : [];
  const categories =
    domain && subDomain && TAXONOMY[domain]?.[subDomain]
      ? Object.keys(TAXONOMY[domain][subDomain])
      : [];
  const subCategoryLeaves =
    domain && subDomain && category && TAXONOMY[domain]?.[subDomain]?.[category]
      ? TAXONOMY[domain][subDomain][category]
      : [];
  const subCategoryNames = subCategoryLeaves.map((l) => l.name);

  const [staged, setStaged] = useState<StagedFile[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const onDescriptionChange = (v: string) => {
    setDescription(v);
    setDescriptionEdited(v.trim() !== "");
  };
  const autoFill = (desc: string) => {
    if (!descriptionEdited) setDescription(desc);
  };

  // Each level resets its descendants; auto-description clears until a leaf
  // is chosen again (unless the user has typed their own).
  const onDomainChange = (d: string) => {
    setDomain(d);
    if (d === "Others") {
      setSubDomain("Others");
      setCategory("Others");
      setSubCategory("Others");
    } else {
      setSubDomain("");
      setCategory("");
      setSubCategory("");
    }
    autoFill("");
  };
  const onSubDomainChange = (sd: string) => {
    setSubDomain(sd);
    if (sd === "Others") {
      setCategory("Others");
      setSubCategory("Others");
    } else {
      setCategory("");
      setSubCategory("");
    }
    autoFill("");
  };
  const onCategoryChange = (c: string) => {
    setCategory(c);
    setSubCategory(c === "Others" ? "Others" : "");
    autoFill("");
  };
  const onSubCategoryChange = (name: string) => {
    setSubCategory(name);
    const leaf = subCategoryLeaves.find((l) => l.name === name);
    if (leaf) autoFill(leaf.description);
  };

  const addFiles = useCallback((files: File[]) => {
    setStaged((prev) => [
      ...files.map((file) => ({ id: crypto.randomUUID(), file })),
      ...prev,
    ]);
  }, []);

  const removeFile = (id: string) =>
    setStaged((prev) => prev.filter((f) => f.id !== id));

  const canSubmit =
    source === "local" &&
    pipelineName.trim().length > 0 &&
    !!domain &&
    !!subDomain &&
    !!category &&
    staged.length > 0 &&
    !submitting;

  const handleSubmit = async () => {
    if (!canSubmit) return;
    setSubmitting(true);
    setResult(null);
    setError(null);
    try {
      const res = await apiClient.createPipeline({
        name: pipelineName.trim(),
        description: description.trim() || undefined,
        source,
        domain,
        sub_domain: subDomain,
        category,
        sub_category: subCategory,
        files: staged.map((f) => f.file),
      });
      setResult(
        `Pipeline "${res.name}" started — ${res.files_queued} queued, ${res.files_failed} failed.`
      );
      setStaged([]);
      setPipelineName("");
      setDescription("");
      setDescriptionEdited(false);
      setDomain("");
      setSubDomain("");
      setCategory("");
      setSubCategory("");
      qc.invalidateQueries({ queryKey: ["pipelines"] });
      qc.invalidateQueries({ queryKey: ["documents"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Pipeline failed");
    } finally {
      setSubmitting(false);
    }
  };

  const TABS: { key: PipelineSource; label: string; icon: typeof Upload }[] = [
    { key: "local", label: "Local Upload", icon: Upload },
    { key: "gdrive", label: "Google Drive", icon: HardDrive },
    { key: "sharepoint", label: "SharePoint", icon: Globe },
  ];

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* ── Page header ───────────────────────────────────────────── */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-gray-100">
            Manage RAG Pipelines
          </h1>
          <p className="text-sm text-gray-500 dark:text-gray-400 mt-1">
            Load documents into the vector database for AI-powered retrieval
          </p>
        </div>
        <span className="text-sm font-medium text-blue-600 dark:text-blue-300">Admin Only</span>
      </div>

      {/* ── Upload Files card ─────────────────────────────────────── */}
      <div className="bg-white dark:bg-gray-900 rounded-2xl border border-gray-200 dark:border-gray-800 shadow-sm">
        <div className="px-6 py-4 border-b border-gray-100 dark:border-gray-800">
          <h2 className="text-base font-semibold text-gray-900 dark:text-gray-100">Upload Files</h2>
        </div>

        <div className="p-6 space-y-5">
          {/* Source tabs */}
          <div className="flex flex-wrap gap-2">
            {TABS.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                type="button"
                onClick={() => setSource(key)}
                className={cn(
                  "flex items-center gap-2 px-4 py-2 rounded-lg border text-sm font-medium transition-colors",
                  source === key
                    ? "border-blue-400 bg-blue-50 dark:bg-blue-950 text-blue-700 dark:text-blue-300"
                    : "border-gray-200 dark:border-gray-800 bg-white dark:bg-gray-900 text-gray-600 dark:text-gray-300 hover:bg-gray-50 dark:hover:bg-gray-800"
                )}
              >
                <Icon className="h-4 w-4" />
                {label}
              </button>
            ))}
          </div>

          {source !== "local" && (
            <div className="rounded-lg bg-amber-50 dark:bg-amber-950 border border-amber-200 dark:border-amber-900 px-4 py-3 text-sm text-amber-700 dark:text-amber-300">
              {TABS.find((t) => t.key === source)?.label} integration coming
              soon. Switch to Local Upload to load files now.
            </div>
          )}

          {/* Pipeline name + description */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Field label="Pipeline Name" required>
              <input
                type="text"
                value={pipelineName}
                onChange={(e) => setPipelineName(e.target.value)}
                placeholder="e.g. Sales Docs Q2 2026"
                className="w-full rounded-lg border border-gray-300 dark:border-gray-700 px-3 py-2 text-sm text-gray-900 dark:text-gray-100 placeholder-gray-400 focus:border-blue-400 focus:ring-1 focus:ring-blue-400 outline-none"
              />
            </Field>
            <Field label="Description">
              <input
                type="text"
                value={description}
                onChange={(e) => onDescriptionChange(e.target.value)}
                placeholder="Optional — describe this batch"
                className="w-full rounded-lg border border-gray-300 dark:border-gray-700 px-3 py-2 text-sm text-gray-900 dark:text-gray-100 placeholder-gray-400 focus:border-blue-400 focus:ring-1 focus:ring-blue-400 outline-none"
              />
            </Field>
          </div>

          {/* Taxonomy dropdowns — revealed one level at a time */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <Field label="Domain" required>
              <Dropdown
                value={domain}
                onChange={onDomainChange}
                options={domains}
                placeholder="Select Domain"
              />
            </Field>
            <Field label="Sub-Domain" required>
              <Dropdown
                value={subDomain}
                onChange={onSubDomainChange}
                options={subDomains}
                placeholder="Select Sub-Domain"
                disabled={!domain}
              />
            </Field>
            <Field label="Category" required>
              <Dropdown
                value={category}
                onChange={onCategoryChange}
                options={categories}
                placeholder="Select Category"
                disabled={!subDomain}
              />
            </Field>
            <Field label="Sub-Category">
              <Dropdown
                value={subCategory}
                onChange={onSubCategoryChange}
                options={subCategoryNames}
                placeholder="Select Sub-Category"
                disabled={!category}
              />
            </Field>
          </div>

          {/* Dropzone */}
          <FileDropzone onFiles={addFiles} disabled={source !== "local"} />

          {/* Staged files */}
          {staged.length > 0 && (
            <div className="space-y-2">
              {staged.map((f) => (
                <div
                  key={f.id}
                  className="flex items-center gap-3 rounded-lg border border-gray-200 dark:border-gray-800 px-3 py-2"
                >
                  <FileText className="h-4 w-4 text-gray-400 dark:text-gray-500 flex-shrink-0" />
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium text-gray-800 dark:text-gray-200 truncate">
                      {f.file.name}
                    </p>
                    <p className="text-xs text-gray-400 dark:text-gray-500">
                      {formatBytes(f.file.size)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => removeFile(f.id)}
                    className="text-gray-400 dark:text-gray-500 hover:text-gray-600"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Result / error banners */}
          {result && (
            <div className="flex items-start gap-2 rounded-lg bg-green-50 dark:bg-green-950 border border-green-200 dark:border-green-900 px-4 py-3 text-sm text-green-700 dark:text-green-300">
              <CheckCircle2 className="h-4 w-4 mt-0.5 flex-shrink-0" />
              {result}
            </div>
          )}
          {error && (
            <div className="flex items-start gap-2 rounded-lg bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-900 px-4 py-3 text-sm text-red-600 dark:text-red-300">
              <XCircle className="h-4 w-4 mt-0.5 flex-shrink-0" />
              {error}
            </div>
          )}

          {/* Submit */}
          <button
            type="button"
            onClick={handleSubmit}
            disabled={!canSubmit}
            className={cn(
              "w-full flex items-center justify-center gap-2 rounded-lg py-3 text-sm font-semibold text-white transition-colors",
              canSubmit
                ? "bg-blue-700 hover:bg-blue-800"
                : "bg-blue-700/50 cursor-not-allowed"
            )}
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Load into Vector Database
          </button>
        </div>
      </div>

      {/* ── Pipeline Run History ──────────────────────────────────── */}
      <div className="bg-white dark:bg-gray-900 rounded-2xl border border-gray-200 dark:border-gray-800 shadow-sm">
        <div className="px-6 py-4 border-b border-gray-100 dark:border-gray-800 flex items-center justify-between">
          <h2 className="text-base font-semibold text-gray-900 dark:text-gray-100">
            Pipeline Run History
          </h2>
          <div className="flex items-center gap-3">
            <span className="text-xs font-medium text-gray-500 dark:text-gray-400 bg-gray-100 dark:bg-gray-800 rounded-full px-2.5 py-1">
              {runs?.total ?? 0} runs
            </span>
            {(runs?.total ?? 0) > 0 && (
              <button
                type="button"
                onClick={() => {
                  if (confirm("Clear all pipeline history? Documents and their chunks will be kept.")) {
                    clearAll();
                  }
                }}
                disabled={clearingAll}
                className="flex items-center gap-1.5 rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950 px-3 py-1.5 text-xs font-medium text-red-600 dark:text-red-300 hover:bg-red-100 dark:hover:bg-red-900 disabled:opacity-50 transition-colors"
              >
                {clearingAll ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
                Clear All
              </button>
            )}
            <button
              type="button"
              onClick={() => refetch()}
              className="text-gray-400 dark:text-gray-500 hover:text-gray-600"
            >
              <RefreshCw
                className={cn("h-4 w-4", isFetching && "animate-spin")}
              />
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs font-semibold uppercase tracking-wide text-gray-400 dark:text-gray-500 border-b border-gray-100 dark:border-gray-800">
                <th className="px-6 py-3">Name</th>
                <th className="px-6 py-3">Source</th>
                <th className="px-6 py-3">Found</th>
                <th className="px-6 py-3">Processed</th>
                <th className="px-6 py-3">Failed</th>
                <th className="px-6 py-3">Status</th>
                <th className="px-6 py-3">Started</th>
                <th className="px-6 py-3"></th>
              </tr>
            </thead>
            <tbody>
              {(runs?.items ?? []).map((r) => (
                <RunRow key={r.id} run={r} onDelete={deleteRun} onRename={renameRun} />
              ))}
              {runs && runs.items.length === 0 && (
                <tr>
                  <td
                    colSpan={7}
                    className="px-6 py-10 text-center text-sm text-gray-400 dark:text-gray-500"
                  >
                    No pipeline runs yet. Upload files to get started.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ── Sub-components ────────────────────────────────────────────────────────

function Field({
  label,
  required,
  children,
}: {
  label: string;
  required?: boolean;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <label className="block text-sm font-semibold text-gray-700 dark:text-gray-300">
        {label}
        {required && <span className="text-red-500"> *</span>}
      </label>
      {children}
    </div>
  );
}

/**
 * Custom dropdown: list always opens downward, shows ~5 rows then scrolls,
 * and uses a placeholder until the user picks (no default selection).
 */
function Dropdown({
  value,
  onChange,
  options,
  placeholder,
  disabled,
}: {
  value: string;
  onChange: (v: string) => void;
  options: string[];
  placeholder: string;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onClick);
    return () => document.removeEventListener("mousedown", onClick);
  }, []);

  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        disabled={disabled}
        onClick={() => setOpen((o) => !o)}
        className={cn(
          "w-full flex items-center justify-between rounded-lg border px-3 py-2 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-400 outline-none",
          disabled
            ? "border-gray-200 dark:border-gray-800 bg-gray-100 dark:bg-gray-800 cursor-not-allowed opacity-60"
            : "border-gray-500 bg-white dark:bg-gray-900 hover:border-gray-700"
        )}
      >
        <span className={value ? "text-gray-900 dark:text-gray-100" : "text-gray-400 dark:text-gray-500"}>
          {value || placeholder}
        </span>
        <ChevronDown
          className={cn(
            "h-4 w-4 text-gray-400 dark:text-gray-500 transition-transform",
            open && "rotate-180"
          )}
        />
      </button>

      {open && (
        // max-h ≈ 5 rows (each ~40px) then scrolls.
        <ul className="absolute z-20 mt-1 w-full max-h-[200px] overflow-y-auto rounded-lg border border-gray-200 dark:border-gray-800 bg-white dark:bg-gray-900 py-1 shadow-lg">
          {[...options, "Others"].map((o) => (
            <li key={o}>
              <button
                type="button"
                onClick={() => {
                  onChange(o);
                  setOpen(false);
                }}
                className={cn(
                  "w-full px-3 py-2 text-left text-sm hover:bg-blue-50 dark:hover:bg-blue-950 text-gray-700 dark:text-gray-300",
                  o === value && "bg-blue-50 dark:bg-blue-950 text-blue-700 dark:text-blue-300"
                )}
              >
                {o}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

const SOURCE_LABELS: Record<PipelineSource, string> = {
  local: "Local",
  gdrive: "Google Drive",
  sharepoint: "SharePoint",
};

function RunRow({
  run,
  onDelete,
  onRename,
}: {
  run: PipelineRunSummary;
  onDelete: (id: string) => void;
  onRename: (args: { runId: string; name: string }) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(run.name);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editing) inputRef.current?.select();
  }, [editing]);

  const commitRename = () => {
    const name = draft.trim();
    if (name && name !== run.name) onRename({ runId: run.id, name });
    setEditing(false);
  };
  const statusStyle: Record<PipelineRunSummary["status"], string> = {
    completed: "bg-green-50 dark:bg-green-950 text-green-700 dark:text-green-300 border-green-200 dark:border-green-900",
    failed: "bg-red-50 dark:bg-red-950 text-red-700 dark:text-red-300 border-red-200 dark:border-red-900",
    running: "bg-blue-50 dark:bg-blue-950 text-blue-700 dark:text-blue-300 border-blue-200 dark:border-blue-900",
    empty: "bg-gray-50 dark:bg-gray-800/50 text-gray-500 dark:text-gray-400 border-gray-200 dark:border-gray-800",
  };
  const statusLabel: Record<PipelineRunSummary["status"], string> = {
    completed: "Completed",
    failed: "Failed",
    running: "Processing",
    empty: "Empty",
  };
  const StatusIcon =
    run.status === "running"
      ? Loader2
      : run.status === "failed"
      ? XCircle
      : run.status === "empty"
      ? Clock
      : CheckCircle2;

  return (
    <tr className="border-b border-gray-50 dark:border-gray-800 hover:bg-gray-50 dark:hover:bg-gray-800">
      <td className="px-6 py-4 max-w-[220px]">
        {editing ? (
          <input
            ref={inputRef}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commitRename}
            onKeyDown={(e) => {
              if (e.key === "Enter") commitRename();
              if (e.key === "Escape") { setDraft(run.name); setEditing(false); }
            }}
            className="w-full rounded border border-blue-400 px-2 py-0.5 text-sm font-semibold text-gray-900 dark:text-gray-100 outline-none ring-1 ring-blue-400"
          />
        ) : (
          <div className="flex items-center gap-1 min-w-0">
            <Link
              href={`/upload/${run.id}`}
              className="font-semibold text-gray-900 dark:text-gray-100 truncate hover:text-blue-600 hover:underline"
            >
              {run.name}
            </Link>
            <button
              type="button"
              title="Rename"
              onClick={() => { setDraft(run.name); setEditing(true); }}
              className="flex-shrink-0 text-gray-300 hover:text-gray-500"
            >
              <svg className="h-3 w-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15.232 5.232l3.536 3.536M9 13l6.586-6.586a2 2 0 012.828 2.828L11.828 15.828a2 2 0 01-1.414.586H9v-1.414a2 2 0 01.586-1.414z" />
              </svg>
            </button>
          </div>
        )}
      </td>
      <td className="px-6 py-4">
        <span className="inline-flex items-center gap-1.5 rounded-md border border-gray-200 dark:border-gray-800 bg-gray-50 dark:bg-gray-800/50 px-2 py-1 text-xs text-gray-600 dark:text-gray-300">
          <Upload className="h-3 w-3" />
          {SOURCE_LABELS[run.source] ?? run.source}
        </span>
      </td>
      <td className="px-6 py-4 text-orange-600 dark:text-orange-300">{run.files_found}</td>
      <td className="px-6 py-4 text-orange-600 dark:text-orange-300">{run.files_processed}</td>
      <td className="px-6 py-4 text-gray-700 dark:text-gray-300">{run.files_failed}</td>
      <td className="px-6 py-4">
        <span
          className={cn(
            "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium",
            statusStyle[run.status]
          )}
        >
          <StatusIcon
            className={cn(
              "h-3 w-3",
              run.status === "running" && "animate-spin"
            )}
          />
          {statusLabel[run.status]}
        </span>
      </td>
      <td className="px-6 py-4 text-gray-500 dark:text-gray-400">
        {formatDate(run.started_at ?? run.created_at)}
      </td>
      <td className="px-6 py-4">
        <button
          type="button"
          onClick={() => {
            if (confirm(`Delete history for pipeline "${run.name}"? Documents will be kept.`)) {
              onDelete(run.id);
            }
          }}
          className="text-gray-400 dark:text-gray-500 hover:text-red-600 transition-colors"
          title="Delete pipeline run"
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </td>
    </tr>
  );
}
