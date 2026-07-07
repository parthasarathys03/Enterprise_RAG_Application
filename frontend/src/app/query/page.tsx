"use client";

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeRaw from "rehype-raw";
import {
  Send,
  Loader2,
  Bot,
  User,
  FileText,
  Trash2,
  MessageSquare,
  ChevronDown,
  ChevronRight,
  Clock,
  Zap,
  ExternalLink,
  AlertCircle,
  Info,
  Shield,
  BookOpen,
  PanelLeft,
  Plus,
  Copy,
  Check,
  RotateCcw,
  Pencil,
  Sparkles,
  Cpu,
} from "lucide-react";
import { apiClient } from "@/lib/api-client";
import type {
  CitationItem,
  ChatSession,
  ChatMessageRecord,
  DocumentType,
} from "@/lib/types";
import { cn } from "@/lib/utils";

// ── Local types ────────────────────────────────────────────────────────────────

interface SynthesisInfo {
  model: string;
  maxTokens: number;
  chunksUsed: number;
  storesSearched: string[];
  // GraphRAG (Neo4j) involvement for this answer — "none" means the plain
  // vector/store retrieval path answered it with no graph traversal at all;
  // "local"/"global" mean the Neo4j entity graph was queried server-side.
  // graphExpanded is how many extra chunks the graph search added to the pool
  // beyond what plain vector search already found (0 = graph ran but found
  // nothing new). Surfaced separately from storesSearched because a
  // graph-sourced chunk still reports its underlying Postgres store type
  // (e.g. "vector") — storesSearched alone can't tell you whether Neo4j
  // contributed anything.
  graphMode?: "none" | "local" | "global" | string;
  graphExpanded?: number;
}

interface UserMessage {
  role: "user";
  content: string;
}

interface ConfidenceComponent {
  label: string;
  score: number;
  weight: number;
  detail?: {
    top_chunk_score?: number;
    top3_mean_score?: number;
    weights?: { top_chunk: number; top3_mean: number };
    score?: number;
  } | null;
}

interface ConfidenceBreakdown {
  method: "blended" | "retrieval_only" | "chunk_average" | string;
  final: number;
  components: ConfidenceComponent[];
}

interface AssistantMessage {
  role: "assistant";
  content: string;
  confidence: number;
  confidenceBreakdown?: ConfidenceBreakdown | null;
  citations: CitationItem[];
  processingTime: number;
  storesSearched: string[];
  totalRetrieved: number;
  notes: string | null;
  isError?: boolean;
  synthesisInfo?: SynthesisInfo;
  // Agentic RAG stats (PR #28) — present only when AGENTIC_RAG_ENABLED and the
  // backend returns them; the UI block is guarded on its presence.
  agenticStats?: {
    loops?: number;
    raven?: { reframed?: string | null } | null;
    [key: string]: unknown;
  } | null;
}

type ChatMessage = UserMessage | AssistantMessage;

// ── Constants ──────────────────────────────────────────────────────────────────

const STORE_META: Record<string, { label: string; color: string; icon: typeof BookOpen; title: string }> = {
  vector:   { label: "Document", title: "Semantic vector search on document text",     color: "bg-blue-500/10 text-blue-400 border-blue-500/20",      icon: Zap },
  clause:   { label: "Legal",    title: "Legal clause store",                           color: "bg-purple-500/10 text-purple-400 border-purple-500/20", icon: Shield },
  research: { label: "Research", title: "Research & academic content store",            color: "bg-amber-500/10 text-amber-400 border-amber-500/20",   icon: BookOpen },
  table:    { label: "Table",    title: "Structured table data store",                  color: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20", icon: FileText },
  image:    { label: "Image",    title: "Image & figure store",                         color: "bg-pink-500/10 text-pink-400 border-pink-500/20",      icon: FileText },
};

const SUGGESTED = [
  "What is the data retention policy?",
  "Summarise all NDA termination clauses",
  "What are the key financial metrics?",
  "What are the most significant research findings?",
];

// ── Helpers ────────────────────────────────────────────────────────────────────

function groupSources(
  citations: CitationItem[]
): { filename: string; pages: number[]; pdfUrl: string | null; imageUrl: string | null; storeType: string; relevanceScore: number }[] {
  const map = new Map<string, { pages: Set<number>; pdfUrl: string | null; imageUrl: string | null; storeType: string; maxScore: number }>();
  citations.forEach((c) => {
    if (!map.has(c.filename)) {
      map.set(c.filename, { pages: new Set(), pdfUrl: null, imageUrl: null, storeType: c.store_type, maxScore: c.relevance_score });
    }
    const entry = map.get(c.filename)!;
    if (c.page_number != null) entry.pages.add(c.page_number);
    if (c.pdf_url && !entry.pdfUrl) entry.pdfUrl = c.pdf_url;
    if (c.store_type === "image" && c.image_url && !entry.imageUrl) entry.imageUrl = c.image_url;
    if (c.relevance_score > entry.maxScore) entry.maxScore = c.relevance_score;
  });
  return Array.from(map.entries()).map(([filename, { pages, pdfUrl, imageUrl, storeType, maxScore }]) => ({
    filename,
    pages: Array.from(pages).sort((a, b) => a - b),
    pdfUrl,
    imageUrl,
    storeType,
    relevanceScore: maxScore,
  }));
}

function confidenceInfo(c: number) {
  if (c >= 0.8) return { label: "High", color: "text-emerald-400", bg: "bg-emerald-500" };
  if (c >= 0.6) return { label: "Good", color: "text-blue-400",    bg: "bg-blue-500" };
  if (c >= 0.4) return { label: "Moderate", color: "text-amber-400", bg: "bg-amber-500" };
  return { label: "Low", color: "text-gray-400", bg: "bg-gray-500" };
}

// Compact "Retrieval XX%×YY%wt + Gemma XX%×YY%wt" line shown inline under the
// confidence bar so the weighting is always visible in the chat response — no
// click/hover required. Returns null when there's nothing meaningful to show
// (e.g. confidence_breakdown missing for an older/restored message that
// predates this field).
function confidenceWeightSummary(breakdown?: ConfidenceBreakdown | null): string | null {
  if (!breakdown || !breakdown.components?.length) return null;
  const pct = (n: number) => Math.round(n * 100);

  if (breakdown.method === "blended") {
    const [retrieval, gemma] = breakdown.components;
    if (!retrieval || !gemma) return null;
    return `Retrieval ${pct(retrieval.score)}%×${pct(retrieval.weight)}%wt + Gemma ${pct(gemma.score)}%×${pct(gemma.weight)}%wt`;
  }

  if (breakdown.method === "retrieval_only") {
    const detail = breakdown.components[0]?.detail;
    if (detail?.top_chunk_score != null && detail?.top3_mean_score != null && detail.weights) {
      return `Best chunk ${pct(detail.top_chunk_score)}%×${pct(detail.weights.top_chunk)}%wt + Top-3 avg ${pct(detail.top3_mean_score)}%×${pct(detail.weights.top3_mean)}%wt`;
    }
    return null;
  }

  if (breakdown.method === "chunk_average") {
    return breakdown.components[0]?.label ?? null;
  }

  return null;
}

function formatSessionDate(iso: string) {
  const d = new Date(iso);
  const now = new Date();
  const IST = { timeZone: "Asia/Kolkata" } as const;
  const diffDays = Math.floor(
    (new Date(now.toLocaleString("en-IN", IST)).getTime() -
      new Date(d.toLocaleString("en-IN", IST)).getTime()) /
      (1000 * 60 * 60 * 24)
  );
  if (diffDays === 0) return d.toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", hour12: true, ...IST });
  if (diffDays === 1) return "Yesterday";
  if (diffDays < 7) return d.toLocaleDateString("en-IN", { weekday: "short", ...IST });
  return d.toLocaleDateString("en-IN", { month: "short", day: "numeric", ...IST });
}

// ── Markdown → plain text (for Copy) ───────────────────────────────────────────
// The chat answer is stored as markdown with [n] citation markers. The Copy
// button should yield clean prose: no **, #, `, list/table syntax, and no [n]
// citation numbers — just what the user reads, paste-ready.
function markdownToPlainText(md: string): string {
  let t = md;
  t = t.replace(/[ \t]*\[\d+\]/g, "");                                        // citation refs
  t = t.replace(/```[a-zA-Z0-9]*\r?\n?([\s\S]*?)```/g, "$1");                // fenced code → body
  t = t.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1");                             // images → alt
  t = t.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1");                             // links → text
  t = t.replace(/^#{1,6}\s+/gm, "");                                          // headings
  t = t.replace(/^\s*>\s?/gm, "");                                            // blockquotes
  t = t.replace(/\*\*\*([\s\S]+?)\*\*\*/g, "$1");                            // bold+italic
  t = t.replace(/___?([\s\S]+?)___?/g, "$1");
  t = t.replace(/\*\*([\s\S]+?)\*\*/g, "$1");                                // bold
  t = t.replace(/__([\s\S]+?)__/g, "$1");
  t = t.replace(/\*([\s\S]+?)\*/g, "$1");                                     // italic
  t = t.replace(/_([\s\S]+?)_/g, "$1");
  t = t.replace(/~~([\s\S]+?)~~/g, "$1");                                     // strikethrough
  t = t.replace(/`([^`]+)`/g, "$1");                                          // inline code
  t = t.replace(/^\s*[-*+]\s+/gm, "• ");                                      // unordered list
  t = t.replace(/^\s*\d+\.\s+/gm, (m, off, str) => {                         // ordered list → n.
    const num = str.slice(0, off).match(/^\s*\d+\.\s+/gm)?.length ?? 0;
    return `${num + 1}. `;
  });
  t = t.replace(/^[-*_]{3,}\s*$/gm, "─────");                                // HR
  t = t.replace(/^\s*\|[\s:|-]+\|?\s*$/gm, "");                              // table separator
  t = t.replace(/^\s*\|(.+)\|\s*$/gm, (_m, row) =>                           // table rows
    row.split("|").map((c: string) => c.trim()).filter(Boolean).join("  "));
  t = t.replace(/\n{3,}/g, "\n\n");
  return t.trim();
}

function markdownToHtml(md: string): string {
  // Escape existing HTML entities first so we don't double-encode.
  let h = md
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  h = h.replace(/[ \t]*\[\d+\]/g, "");                                        // strip citation refs

  // Code blocks must be handled before inline code / bold to avoid false matches.
  h = h.replace(/```[a-zA-Z0-9]*\r?\n?([\s\S]*?)```/g,
    (_m, body) => `<pre><code>${body.trim()}</code></pre>`);
  h = h.replace(/`([^`]+)`/g, "<code>$1</code>");                             // inline code

  // Images → alt; Links → anchor.
  h = h.replace(/!\[([^\]]*)\]\(([^)]*)\)/g, "$1");
  h = h.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');

  // Headings (longest first to avoid ### matching #).
  h = h.replace(/^###### (.+)$/gm, "<h6>$1</h6>");
  h = h.replace(/^##### (.+)$/gm,  "<h5>$1</h5>");
  h = h.replace(/^#### (.+)$/gm,   "<h4>$1</h4>");
  h = h.replace(/^### (.+)$/gm,    "<h3>$1</h3>");
  h = h.replace(/^## (.+)$/gm,     "<h2>$1</h2>");
  h = h.replace(/^# (.+)$/gm,      "<h1>$1</h1>");

  // Blockquotes.
  h = h.replace(/^&gt;\s?(.+)$/gm, "<blockquote>$1</blockquote>");

  // Bold+italic before bold/italic alone.
  h = h.replace(/\*\*\*([\s\S]+?)\*\*\*/g, "<strong><em>$1</em></strong>");
  h = h.replace(/___([\s\S]+?)___/g,        "<strong><em>$1</em></strong>");
  h = h.replace(/\*\*([\s\S]+?)\*\*/g,      "<strong>$1</strong>");
  h = h.replace(/__([\s\S]+?)__/g,          "<strong>$1</strong>");
  h = h.replace(/\*([\s\S]+?)\*/g,          "<em>$1</em>");
  h = h.replace(/_([\s\S]+?)_/g,            "<em>$1</em>");
  h = h.replace(/~~([\s\S]+?)~~/g,          "<s>$1</s>");

  // Horizontal rules.
  h = h.replace(/^[-*_]{3,}\s*$/gm, "<hr>");

  // Lists — convert markers then wrap consecutive <li> in <ul>/<ol>.
  h = h.replace(/^[ \t]*[-*+] (.+)$/gm,    "<li>$1</li>");
  h = h.replace(/^[ \t]*(\d+)\. (.+)$/gm,  "<li>$2</li>");
  h = h.replace(/(<li>[\s\S]+?<\/li>)(\n|$)/g, "$1\n");
  h = h.replace(/((?:<li>.*\n?)+)/g, (m) => `<ul>${m}</ul>`);

  // Tables — remove separator rows, convert data rows.
  h = h.replace(/^\|?[\s:|-]+\|?\s*\n/gm, "");
  h = h.replace(/^\|(.+)\|\s*$/gm, (_m, row) => {
    const cells = row.split("|").map((c: string) => c.trim()).filter(Boolean);
    return "<tr>" + cells.map((c: string) => `<td style="padding:2px 8px">${c}</td>`).join("") + "</tr>";
  });
  h = h.replace(/((?:<tr>.*\n?)+)/g, (m) =>
    `<table border="1" cellspacing="0" cellpadding="0" style="border-collapse:collapse">${m}</table>`);

  // Paragraphs — split on blank lines; skip block-level elements.
  const blocks = h.split(/\n{2,}/);
  h = blocks.map((block) => {
    const b = block.trim();
    if (!b) return "";
    if (/^<(h[1-6]|ul|ol|pre|table|blockquote|hr)[\s>]/.test(b)) return b;
    return `<p>${b.replace(/\n/g, "<br>")}</p>`;
  }).filter(Boolean).join("\n");

  return h;
}

// ── Markdown: answer ───────────────────────────────────────────────────────────

function highlightCitations(children: ReactNode): ReactNode {
  if (typeof children === "string") {
    const parts = children.split(/(\[\d+\])/g);
    if (parts.length === 1) return children;
    return parts.map((part, i) => {
      const match = part.match(/^\[(\d+)\]$/);
      if (match) {
        return (
          <span
            key={i}
            className="inline-flex items-center justify-center w-5 h-5 text-[10px] font-bold bg-blue-500/20 text-blue-300 rounded-full mx-0.5 align-text-top border border-blue-500/30"
            title={`Citation ${match[1]}`}
          >
            {match[1]}
          </span>
        );
      }
      return part;
    });
  }
  if (Array.isArray(children)) {
    return children.map((child, i) => <span key={i}>{highlightCitations(child)}</span>);
  }
  return children;
}

function RenderedAnswer({ content, isError }: { content: string; isError?: boolean }) {
  if (isError) {
    return (
      <div className="flex items-start gap-2 text-red-400">
        <AlertCircle className="h-4 w-4 mt-0.5 flex-shrink-0" />
        <p className="text-sm leading-relaxed">{content}</p>
      </div>
    );
  }
  return (
    <div className="prose prose-sm dark:prose-invert prose-p:leading-relaxed prose-li:marker:text-blue-500 prose-a:text-blue-400 max-w-none">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeRaw]}
        components={{
          p: ({ children }) => <p>{highlightCitations(children)}</p>,
          li: ({ children }) => <li>{highlightCitations(children)}</li>,
          u: ({ children }) => (
            <u className="underline decoration-blue-500 decoration-2 underline-offset-2 bg-blue-500/10 px-0.5 rounded-sm">
              {children}
            </u>
          ),
          table: ({ children }) => (
            <div className="overflow-x-auto my-4 rounded-lg border border-gray-200 dark:border-gray-700/50 bg-gray-50 dark:bg-gray-800/30">
              <table className="min-w-full m-0">{children}</table>
            </div>
          ),
          th: ({ children }) => (
            <th className="px-4 py-2 border-b border-gray-200 dark:border-gray-700/50 bg-gray-100 dark:bg-gray-800/50">
              {children}
            </th>
          ),
          td: ({ children }) => (
            <td className="px-4 py-2 border-b border-gray-200/80 dark:border-gray-800/50">{children}</td>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

// ── Markdown: citation ─────────────────────────────────────────────────────────

function CitationMarkdown({ content }: { content: string }) {
  const displayContent = content.length > 2000 ? content.slice(0, 2000) + "…" : content;
  return (
    <div className="prose-citation text-xs text-gray-700 dark:text-gray-300 leading-relaxed bg-gray-100/80 dark:bg-gray-900/40 rounded-md p-3 max-h-64 overflow-y-auto">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeRaw]}
        components={{
          h1: ({ children }) => <strong className="block text-gray-800 dark:text-gray-200 mt-2 mb-1">{children}</strong>,
          h2: ({ children }) => <strong className="block text-gray-800 dark:text-gray-200 mt-2 mb-1">{children}</strong>,
          h3: ({ children }) => <strong className="block text-gray-800 dark:text-gray-200 mt-2 mb-1">{children}</strong>,
          h4: ({ children }) => <strong className="block text-gray-800 dark:text-gray-200 mt-2 mb-1">{children}</strong>,
          p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
          ul: ({ children }) => (
            <ul className="space-y-1 mb-2 ml-4 list-disc text-gray-500 dark:text-gray-400 marker:text-gray-400 dark:marker:text-gray-500">
              {children}
            </ul>
          ),
          ol: ({ children }) => (
            <ol className="space-y-1 mb-2 ml-4 list-decimal text-gray-500 dark:text-gray-400 marker:text-gray-400 dark:marker:text-gray-500">
              {children}
            </ol>
          ),
          li: ({ children }) => <li className="text-gray-700 dark:text-gray-300 pl-1">{children}</li>,
          strong: ({ children }) => <strong className="font-semibold text-gray-800 dark:text-gray-200">{children}</strong>,
          em: ({ children }) => <em className="italic text-gray-500 dark:text-gray-400">{children}</em>,
          u: ({ children }) => <u className="underline decoration-blue-500/50 decoration-2 underline-offset-2">{children}</u>,
          code: ({ children, className }) => {
            if (className) {
              return (
                <code className="block bg-gray-200/80 dark:bg-gray-950/50 rounded p-2 text-[11px] text-gray-600 dark:text-gray-400 overflow-x-auto my-2 font-mono">
                  {children}
                </code>
              );
            }
            return (
              <code className="bg-gray-200/80 dark:bg-gray-800/50 text-gray-700 dark:text-gray-300 px-1 py-0.5 rounded text-[11px] font-mono">
                {children}
              </code>
            );
          },
          table: ({ children }) => (
            <div className="overflow-x-auto my-2 rounded border border-gray-200 dark:border-gray-700/50">
              <table className="min-w-full text-[11px]">{children}</table>
            </div>
          ),
          thead: ({ children }) => <thead className="bg-gray-100 dark:bg-gray-800/50">{children}</thead>,
          th: ({ children }) => (
            <th className="px-2 py-1.5 text-left text-gray-700 dark:text-gray-300 font-medium border-b border-gray-200 dark:border-gray-700/50 whitespace-nowrap">
              {children}
            </th>
          ),
          td: ({ children }) => (
            <td className="px-2 py-1.5 text-gray-600 dark:text-gray-400 border-b border-gray-200/60 dark:border-gray-800/30 min-w-[100px]">
              {children}
            </td>
          ),
        }}
      >
        {displayContent}
      </ReactMarkdown>
    </div>
  );
}

// ── Citation panel ─────────────────────────────────────────────────────────────

function CitationPanel({ citations }: { citations: CitationItem[] }) {
  const [expanded, setExpanded] = useState(false);
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);

  if (citations.length === 0) return null;

  return (
    <div className="mt-1">
      <button
        type="button"
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1.5 text-xs text-gray-500 dark:text-gray-400 hover:text-gray-800 dark:hover:text-gray-200 transition-colors group"
      >
        {expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        <FileText className="h-3 w-3" />
        <span>
          {citations.length} source{citations.length !== 1 ? "s" : ""} cited
        </span>
      </button>

      {expanded && (
        <div className="mt-2 space-y-1.5">
          {citations.map((c, idx) => {
            const storeMeta = STORE_META[c.store_type] ?? STORE_META.vector;
            const StoreIcon = storeMeta.icon;
            const isOpen = expandedIdx === idx;

            return (
              <div
                key={idx}
                className="rounded-lg border border-gray-200 dark:border-gray-700/40 bg-gray-50 dark:bg-gray-800/30 overflow-hidden transition-all"
              >
                <button
                  type="button"
                  onClick={() => setExpandedIdx(isOpen ? null : idx)}
                  className="w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-gray-100/80 dark:hover:bg-gray-700/20 transition-colors"
                >
                  <span className="flex items-center justify-center w-5 h-5 text-[10px] font-bold bg-blue-500/20 text-blue-300 rounded-full border border-blue-500/30 flex-shrink-0">
                    {idx + 1}
                  </span>

                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium text-gray-800 dark:text-gray-200 truncate">
                        {c.filename}
                      </span>
                      {c.page_number != null && (
                        <span className="text-[10px] text-gray-500 flex-shrink-0">p.{c.page_number}</span>
                      )}
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 flex-shrink-0">
                    <span className={cn("inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-full border", storeMeta.color)}>
                      <StoreIcon className="h-2.5 w-2.5" />
                      {storeMeta.label}
                    </span>
                    <span className="text-[10px] text-gray-500 font-mono w-10 text-right">
                      {Math.round(c.relevance_score * 100)}%
                    </span>
                  </div>

                  {isOpen
                    ? <ChevronDown className="h-3 w-3 text-gray-400 dark:text-gray-500" />
                    : <ChevronRight className="h-3 w-3 text-gray-400 dark:text-gray-500" />
                  }
                </button>

                {isOpen && (
                  <div className="px-3 pb-3 border-t border-gray-200 dark:border-gray-700/30">
                    <div className="flex flex-wrap gap-1.5 mt-2 mb-2">
                      {c.clause_type && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/10 text-purple-400 border border-purple-500/20">
                          {c.clause_type}
                        </span>
                      )}
                      {c.risk_level && (
                        <span
                          className={cn(
                            "text-[10px] px-1.5 py-0.5 rounded border",
                            c.risk_level.toLowerCase() === "high"
                              ? "bg-red-500/10 text-red-400 border-red-500/20"
                              : c.risk_level.toLowerCase() === "medium"
                              ? "bg-amber-500/10 text-amber-400 border-amber-500/20"
                              : "bg-green-500/10 text-green-400 border-green-500/20"
                          )}
                        >
                          Risk: {c.risk_level}
                        </span>
                      )}
                      {c.section_title && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-200/80 dark:bg-gray-700/50 text-gray-600 dark:text-gray-400">
                          §{c.section_title}
                        </span>
                      )}
                      {c.source_doi && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-200/80 dark:bg-gray-700/50 text-gray-600 dark:text-gray-400">
                          DOI: {c.source_doi}
                        </span>
                      )}
                    </div>

                    <CitationMarkdown content={c.chunk_text} />

                    {c.table_markdown && (
                      <div className="mt-2">
                        <CitationMarkdown content={c.table_markdown} />
                      </div>
                    )}

                    {c.pdf_url && (
                      <a
                        href={c.pdf_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 mt-2 text-[10px] text-blue-400 hover:text-blue-300 transition-colors"
                      >
                        <ExternalLink className="h-2.5 w-2.5" />
                        Open source PDF
                      </a>
                    )}

                    {/* Image preview + link — shown for image-store citations */}
                    {c.store_type === "image" && c.image_url && (
                      <div className="mt-3 space-y-1.5">
                        <a
                          href={c.image_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          title="Open image in new tab"
                          className="block w-fit"
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={c.image_url}
                            alt={c.caption || "Referenced image"}
                            className="max-h-48 max-w-full rounded-lg border border-gray-700/50 object-contain bg-gray-900/40 hover:opacity-80 hover:border-blue-500/40 transition-all cursor-pointer"
                            onError={(e) => {
                              (e.currentTarget as HTMLImageElement).style.display = "none";
                            }}
                          />
                        </a>
                        <a
                          href={c.image_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-[10px] text-pink-400 hover:text-pink-300 transition-colors"
                        >
                          <ExternalLink className="h-2.5 w-2.5" />
                          View image in new tab
                        </a>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ── Recent chats sidebar ───────────────────────────────────────────────────────

function RecentChatsSidebar({
  sessions,
  currentSessionId,
  isLoading,
  onNewChat,
  onSessionClick,
  onDeleteSession,
}: {
  sessions: ChatSession[];
  currentSessionId: string | null;
  isLoading: boolean;
  onNewChat: () => void;
  onSessionClick: (id: string) => void;
  onDeleteSession: (id: string) => Promise<void>;
}) {
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleDelete = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    setDeletingId(id);
    await onDeleteSession(id);
    setDeletingId(null);
  };

  return (
    <div className="h-full flex flex-col bg-white dark:bg-gray-900 border border-gray-200 dark:border-gray-800 rounded-xl overflow-hidden w-64">
      {/* Header */}
      <div className="flex-shrink-0 px-4 py-3 border-b border-gray-200 dark:border-gray-800 flex items-center gap-2">
        <span className="text-sm font-semibold text-gray-800 dark:text-gray-100">Recent Chats</span>
      </div>

      {/* New chat button */}
      <div className="flex-shrink-0 px-3 py-2 border-b border-gray-100 dark:border-gray-800/60">
        <button
          type="button"
          onClick={onNewChat}
          className="w-full flex items-center gap-2 px-3 py-2 text-sm font-medium text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-500/10 border border-blue-200 dark:border-blue-500/20 rounded-lg hover:bg-blue-100 dark:hover:bg-blue-500/20 transition-all"
        >
          <Plus className="h-3.5 w-3.5" />
          New Chat
        </button>
      </div>

      {/* Sessions list */}
      <div className="flex-1 overflow-y-auto py-1">
        {isLoading && (
          <div className="flex items-center justify-center py-8">
            <Loader2 className="h-4 w-4 animate-spin text-gray-300 dark:text-gray-600" />
          </div>
        )}
        {!isLoading && sessions.length === 0 && (
          <div className="flex flex-col items-center justify-center py-10 px-4 text-center">
            <MessageSquare className="h-6 w-6 text-gray-300 dark:text-gray-600 mb-2" />
            <p className="text-xs text-gray-400 dark:text-gray-600">No chats yet</p>
            <p className="text-[10px] text-gray-300 dark:text-gray-700 mt-0.5">Start asking a question</p>
          </div>
        )}
        {sessions.map((session) => (
          <div key={session.id} className="px-2 py-0.5">
            <button
              type="button"
              onClick={() => onSessionClick(session.id)}
              className={cn(
                "w-full text-left px-3 py-2.5 rounded-lg transition-all group flex items-start gap-2",
                session.id === currentSessionId
                  ? "bg-blue-50 dark:bg-blue-500/10 border border-blue-200 dark:border-blue-500/20"
                  : "hover:bg-gray-100 dark:hover:bg-gray-800 border border-transparent"
              )}
            >
              <div className="flex-1 min-w-0">
                <p
                  className={cn(
                    "text-xs font-medium truncate leading-relaxed",
                    session.id === currentSessionId
                      ? "text-blue-700 dark:text-blue-300"
                      : "text-gray-700 dark:text-gray-300"
                  )}
                >
                  {session.title}
                </p>
                <div className="flex items-center gap-1.5 mt-0.5">
                  <span className="text-[10px] text-gray-400 dark:text-gray-500">
                    {formatSessionDate(session.updated_at)}
                  </span>
                  {session.message_count > 0 && (
                    <span className="text-[10px] text-gray-300 dark:text-gray-600">
                      · {Math.ceil(session.message_count / 2)} turn
                      {Math.ceil(session.message_count / 2) !== 1 ? "s" : ""}
                    </span>
                  )}
                </div>
              </div>

              <button
                type="button"
                onClick={(e) => handleDelete(e, session.id)}
                disabled={deletingId === session.id}
                className="flex-shrink-0 opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-red-100 dark:hover:bg-red-500/10 hover:text-red-500 dark:hover:text-red-400 text-gray-400 dark:text-gray-600 transition-all disabled:opacity-50"
                title="Delete chat"
              >
                {deletingId === session.id ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Trash2 className="h-3 w-3" />
                )}
              </button>
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

// Model names are fetched from /health at runtime so this panel always
// reflects the actual backend config instead of hardcoded stale strings.
function buildPipelineStages(embeddingModel: string, rerankerName: string) {
  return [
    {
      id: "embed",
      label: "Embedding query",
      model: embeddingModel || "BGE-large-en-v1.5",
      detail: "Converting question to 1024-dim BGE vector",
      estimatedMs: 300,
    },
    {
      id: "retrieve",
      label: "Searching documents",
      model: "pgvector · HNSW",
      detail: "Parallel HNSW vector search across knowledge stores",
      estimatedMs: 1200,
    },
    {
      id: "rerank",
      label: "Re-ranking results",
      model: rerankerName || "MiniLM-L-6-v2",
      detail: `Cross-encoder scoring · ${rerankerName || "MiniLM-L-6-v2"}`,
      estimatedMs: 400,
    },
    {
      id: "synthesize",
      label: "Gemma 4 synthesizing",
      model: "",
      detail: "Building answer from retrieved context",
      estimatedMs: Infinity,
    },
  ];
}

// ── Query pipeline timeline ───────────────────────────────────────────────────

function QueryTimeline({ synthesisInfo, embeddingModel, rerankerName }: {
  synthesisInfo: SynthesisInfo | null;
  embeddingModel: string;
  rerankerName: string;
}) {
  const PIPELINE_STAGES = buildPipelineStages(embeddingModel, rerankerName);
  const [activeIdx, setActiveIdx] = useState(0);
  const [elapsedMs, setElapsedMs] = useState(0);
  const startRef = useRef(Date.now());

  // SSE per-stage events are only emitted when AGENTIC_RAG_ENABLED and are not
  // yet plumbed into this component, so activeStageId has no source today. Keep
  // it null → the time-estimate animation below drives the active stage (the
  // documented fallback). When stage events are wired, pass activeStageId in as
  // a prop and this logic activates automatically.
  const activeStageId: string | null = null;
  const sseIdx = activeStageId != null
    ? PIPELINE_STAGES.findIndex((s) => s.id === activeStageId)
    : -1;
  const resolvedActiveIdx = sseIdx >= 0 ? sseIdx : activeIdx;

  useEffect(() => {
    // Only run the time-estimate animation when no SSE stage events are arriving.
    if (activeStageId != null) return;
    const id = setInterval(() => {
      const ms = Date.now() - startRef.current;
      setElapsedMs(ms);
      let cumulative = 0;
      for (let i = 0; i < PIPELINE_STAGES.length - 1; i++) {
        cumulative += PIPELINE_STAGES[i].estimatedMs;
        if (ms >= cumulative) setActiveIdx(i + 1);
        else break;
      }
    }, 80);
    return () => clearInterval(id);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const preSynthMs = PIPELINE_STAGES.slice(0, -1).reduce((s, st) => s + st.estimatedMs, 0);
  const synthElapsed = resolvedActiveIdx === PIPELINE_STAGES.length - 1
    ? Math.max(0, elapsedMs - preSynthMs)
    : 0;

  return (
    <div className="py-1 min-w-[260px]">
      <p className="text-[10px] font-semibold text-gray-400 dark:text-gray-500 uppercase tracking-wider mb-3">
        Processing pipeline
      </p>
      <div className="space-y-0">
        {PIPELINE_STAGES.map((stage, idx) => {
          const isDone = idx < resolvedActiveIdx;
          const isActive = idx === resolvedActiveIdx;

          return (
            <div key={stage.id} className="flex items-start gap-3">
              {/* Icon + connector line */}
              <div className="flex flex-col items-center">
                <div className={cn(
                  "flex-shrink-0 w-5 h-5 rounded-full flex items-center justify-center transition-all duration-300",
                  isDone
                    ? "bg-emerald-500/20 border border-emerald-500/40 text-emerald-400"
                    : isActive
                      ? "bg-blue-500/20 border border-blue-500/40 text-blue-400"
                      : "bg-gray-100 dark:bg-gray-800/50 border border-gray-200 dark:border-gray-700/40 text-gray-400 dark:text-gray-600"
                )}>
                  {isDone ? (
                    <Check className="h-2.5 w-2.5" />
                  ) : isActive ? (
                    <Loader2 className="h-2.5 w-2.5 animate-spin" />
                  ) : (
                    <div className="w-1.5 h-1.5 rounded-full bg-gray-300 dark:bg-gray-600" />
                  )}
                </div>
                {idx < PIPELINE_STAGES.length - 1 && (
                  <div className={cn(
                    "w-px h-6 mt-0.5 transition-colors duration-500",
                    isDone ? "bg-emerald-500/30" : "bg-gray-200 dark:bg-gray-700/40"
                  )} />
                )}
              </div>

              {/* Text */}
              <div className="flex-1 pt-0.5 pb-2">
                <div className="flex items-center gap-2">
                  <span className={cn(
                    "text-xs font-medium transition-colors duration-300",
                    isDone
                      ? "text-emerald-400"
                      : isActive
                        ? "text-gray-800 dark:text-gray-100"
                        : "text-gray-400 dark:text-gray-600"
                  )}>
                    {stage.label}
                  </span>
                  {isActive && stage.id === "synthesize" && synthElapsed > 800 && (
                    <span className="text-[10px] text-gray-400 dark:text-gray-500 font-mono tabular-nums">
                      {(synthElapsed / 1000).toFixed(1)}s
                    </span>
                  )}
                </div>
                {isActive && (
                  <>
                    <p className="text-[10px] text-gray-400 dark:text-gray-500 mt-0.5 leading-relaxed">
                      {stage.detail}
                    </p>
                    {stage.id === "synthesize" && synthesisInfo && (
                      <div className="flex flex-wrap gap-1 mt-1.5">
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-blue-500/10 border border-blue-500/20 text-[9px] font-mono text-blue-400">
                          <Cpu className="h-2 w-2" />
                          {synthesisInfo.model}
                        </span>
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-gray-500/10 border border-gray-500/20 text-[9px] font-mono text-gray-400">
                          {synthesisInfo.chunksUsed} ctx chunks
                        </span>
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-gray-500/10 border border-gray-500/20 text-[9px] font-mono text-gray-400">
                          {synthesisInfo.maxTokens} tok budget
                        </span>
                        {synthesisInfo.storesSearched.length > 0 && (
                          <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-gray-500/10 border border-gray-500/20 text-[9px] font-mono text-gray-400">
                            {synthesisInfo.storesSearched.length} store{synthesisInfo.storesSearched.length !== 1 ? "s" : ""}
                          </span>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Static pipeline (shown in every completed answer) ─────────────────────────

const STAGE_STYLE: Record<string, { bg: string; border: string; numBg: string; label: string; dot: string; short: string }> = {
  embed:     { bg: "bg-blue-500/10",   border: "border-blue-500/30",   numBg: "bg-blue-500/20",   label: "text-blue-400",   dot: "bg-blue-500",   short: "Embedding"  },
  retrieve:  { bg: "bg-cyan-500/10",   border: "border-cyan-500/30",   numBg: "bg-cyan-500/20",   label: "text-cyan-400",   dot: "bg-cyan-500",   short: "Retrieval"  },
  rerank:    { bg: "bg-amber-500/10",  border: "border-amber-500/30",  numBg: "bg-amber-500/20",  label: "text-amber-400",  dot: "bg-amber-500",  short: "Re-ranking" },
  synthesize:{ bg: "bg-violet-500/10", border: "border-violet-500/30", numBg: "bg-violet-500/20", label: "text-violet-400", dot: "bg-violet-500", short: "Synthesis"  },
};

function StaticPipeline({ synthesisInfo, embeddingModel, rerankerName }: {
  synthesisInfo?: SynthesisInfo | null;
  embeddingModel: string;
  rerankerName: string;
}) {
  const PIPELINE_STAGES = buildPipelineStages(embeddingModel, rerankerName);
  return (
    <div className="py-3 border-b border-gray-200/70 dark:border-gray-700/30">
      <p className="text-[11px] font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-3">
        Processing pipeline
      </p>
      <div className="flex items-stretch overflow-x-auto pb-1 gap-0">
        {PIPELINE_STAGES.map((stage, idx) => {
          const s = STAGE_STYLE[stage.id];
          const model = stage.id === "synthesize"
            ? (synthesisInfo?.model || stage.model)
            : stage.model;
          return (
            <div key={stage.id} className="flex items-center flex-shrink-0">
              {/* Stage card */}
              <div className={cn("flex flex-col gap-2 px-4 py-3 rounded-xl border-2 w-[155px]", s.bg, s.border)}>
                {/* Number badge */}
                <span className={cn(
                  "inline-flex items-center justify-center w-6 h-6 rounded-full text-[10px] font-bold self-start",
                  s.numBg, s.label
                )}>
                  {idx + 1}
                </span>
                {/* Stage label */}
                <span className={cn("text-[13px] font-bold leading-tight", s.label)}>{s.short}</span>
                {/* Model name */}
                {model && (
                  <div className={cn("flex items-center gap-1.5 px-2 py-1 rounded-md", s.numBg)}>
                    <div className={cn("w-1.5 h-1.5 rounded-full flex-shrink-0", s.dot)} />
                    <span className={cn("text-[10px] font-mono font-medium truncate", s.label)}>
                      {model}
                    </span>
                  </div>
                )}
              </div>
              {/* Arrow connector */}
              {idx < PIPELINE_STAGES.length - 1 && (
                <div className="flex items-center flex-shrink-0 px-1.5 self-center">
                  <div className="w-4 h-0.5 bg-gray-300 dark:bg-gray-600 rounded-full" />
                  <ChevronRight className="h-4 w-4 text-gray-400 dark:text-gray-500 -ml-1" />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Confidence badge (click to expand full weighted breakdown) ──────────────────

function ConfidenceBadge({
  confidence,
  breakdown,
}: {
  confidence: number;
  breakdown?: ConfidenceBreakdown | null;
}) {
  const [expanded, setExpanded] = useState(false);
  const ci = confidenceInfo(confidence);
  const pct = Math.round(confidence * 100);
  const weightSummary = confidenceWeightSummary(breakdown);
  const pctOf = (n: number) => Math.round(n * 100);

  const methodNote =
    breakdown?.method === "blended"
      ? "Weighted blend of reranker relevance and Gemma's self-rated confidence."
      : breakdown?.method === "retrieval_only"
      ? "Based on reranker relevance scores only — no Gemma self-rating was available for this answer."
      : breakdown?.method === "chunk_average"
      ? "Simple average of the relevance scores across all cited chunks."
      : null;

  return (
    <div className="flex flex-col gap-0.5">
      <button
        type="button"
        onClick={() => breakdown && setExpanded((e) => !e)}
        disabled={!breakdown}
        className={cn("flex flex-col gap-0.5 text-left", breakdown ? "cursor-pointer group" : "cursor-default")}
        title={breakdown ? "Click for confidence details" : `Confidence: ${pct}% (${ci.label})`}
      >
        <div className="flex items-center gap-1.5">
          <div className="w-16 h-1.5 rounded-full bg-gray-200 dark:bg-gray-700/50 overflow-hidden">
            <div
              className={cn("h-full rounded-full transition-all", ci.bg)}
              style={{ width: `${pct}%` }}
            />
          </div>
          <span className={cn("text-[10px] font-medium", ci.color)}>
            {ci.label} confidence · {pct}%
          </span>
          {breakdown && (
            expanded
              ? <ChevronDown className="h-2.5 w-2.5 text-gray-400 group-hover:text-gray-300 transition-colors" />
              : <ChevronRight className="h-2.5 w-2.5 text-gray-400 group-hover:text-gray-300 transition-colors" />
          )}
        </div>
        {weightSummary && (
          <span className="text-[9px] font-mono text-gray-400 dark:text-gray-500 pl-0.5">
            {weightSummary}
          </span>
        )}
      </button>

      {expanded && breakdown && (
        <div className="ml-0.5 pl-2.5 border-l-2 border-gray-200 dark:border-gray-700/50 space-y-2 py-1 max-w-xs">
          {breakdown.components.map((comp, i) => (
            <div key={i} className="space-y-1">
              <div className="flex items-center justify-between gap-2 text-[10px]">
                <span className="text-gray-500 dark:text-gray-400">{comp.label}</span>
                <span className="font-mono text-gray-600 dark:text-gray-300">
                  {pctOf(comp.score)}% <span className="text-gray-400 dark:text-gray-600">× {pctOf(comp.weight)}% wt</span>
                </span>
              </div>
              <div className="w-full h-1 rounded-full bg-gray-200 dark:bg-gray-700/50 overflow-hidden">
                <div className="h-full rounded-full bg-blue-400/70 dark:bg-blue-500/60" style={{ width: `${pctOf(comp.score)}%` }} />
              </div>

              {/* Retrieval sub-components (best chunk vs top-3 mean) */}
              {comp.detail && comp.detail.top_chunk_score != null && (
                <div className="ml-2 pl-2 border-l border-gray-200/70 dark:border-gray-700/40 space-y-1 pt-0.5">
                  <div className="flex items-center justify-between gap-2 text-[9px] text-gray-400 dark:text-gray-500">
                    <span>Best-matching chunk</span>
                    <span className="font-mono">
                      {pctOf(comp.detail.top_chunk_score)}% × {pctOf(comp.detail.weights?.top_chunk ?? 0)}% wt
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2 text-[9px] text-gray-400 dark:text-gray-500">
                    <span>Top-3 chunk average</span>
                    <span className="font-mono">
                      {pctOf(comp.detail.top3_mean_score ?? 0)}% × {pctOf(comp.detail.weights?.top3_mean ?? 0)}% wt
                    </span>
                  </div>
                </div>
              )}
            </div>
          ))}

          <div className="flex items-center justify-between text-[10px] pt-1.5 border-t border-gray-200/70 dark:border-gray-700/40">
            <span className="font-semibold text-gray-600 dark:text-gray-300">Final confidence</span>
            <span className={cn("font-mono font-semibold", ci.color)}>{pctOf(breakdown.final)}%</span>
          </div>

          {methodNote && (
            <p className="text-[9px] text-gray-400 dark:text-gray-500 italic leading-relaxed">
              {methodNote}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

// ── Document chat ──────────────────────────────────────────────────────────────

interface DocumentChatProps {
  sessionId: string | null;
  initialMessages: ChatMessage[];
  resetSignal: number;
  onSessionCreated: (id: string, title: string) => void;
  onMessageSaved: () => void;
  onTitleGenerated: (sessionId: string, title: string) => void;
  selectedTypes: DocumentType[];
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  isSwitchingSession: boolean;
  embeddingModel: string;
  rerankerName: string;
}

function DocumentChat({
  sessionId,
  initialMessages,
  resetSignal,
  onSessionCreated,
  onMessageSaved,
  onTitleGenerated,
  selectedTypes,
  sidebarOpen,
  onToggleSidebar,
  isSwitchingSession,
  embeddingModel,
  rerankerName,
}: DocumentChatProps) {
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages);
  const [input, setInput] = useState("");
  const [saveError, setSaveError] = useState<string | null>(null);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editText, setEditText] = useState("");
  const [isPending, setIsPending] = useState(false);
  const [streamingText, setStreamingText] = useState<string | null>(null);
  const [synthesisInfo, setSynthesisInfo] = useState<SynthesisInfo | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Abort any in-flight stream on unmount
  useEffect(() => () => { abortRef.current?.abort(); }, []);

  // Switching sessions / starting a new chat used to remount this component via a
  // React `key`, which destroyed any in-flight query mutation (its onSuccess —
  // and the DB save inside it — never fired, so the answer was lost). Instead we
  // stay mounted and resync state when the parent bumps `resetSignal`.
  const skipFirstReset = useRef(true);
  useEffect(() => {
    if (skipFirstReset.current) {
      skipFirstReset.current = false;
      return;
    }
    setMessages(initialMessages);
    setInput("");
    setSaveError(null);
    setEditingIdx(null);
    setEditText("");
    setSynthesisInfo(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetSignal]);

  // Live mirror of the active session so the async query result (which may resolve
  // after the user switched away) only renders into the view if it still belongs
  // to the session on screen. The DB save runs regardless of which view is active.
  const sessionIdRef = useRef(sessionId);
  useEffect(() => {
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  const copyToClipboard = async (text: string, idx: number) => {
    const plain = markdownToPlainText(text);
    try {
      // Write both HTML (preserves bold/structure in rich editors) and plain text
      // (no markdown symbols for terminals / plain-text targets).
      await navigator.clipboard.write([
        new ClipboardItem({
          "text/html":  new Blob([markdownToHtml(text)], { type: "text/html" }),
          "text/plain": new Blob([plain],               { type: "text/plain" }),
        }),
      ]);
    } catch {
      // ClipboardItem not supported (Firefox < 127, some mobile) — fall back.
      await navigator.clipboard.writeText(plain);
    }
    setCopiedIdx(idx);
    setTimeout(() => setCopiedIdx(null), 2000);
  };

  const startEdit = (idx: number, content: string) => {
    setEditingIdx(idx);
    setEditText(content);
  };

  const cancelEdit = () => {
    setEditingIdx(null);
    setEditText("");
  };

  const submitEdit = async (idx: number) => {
    const trimmed = editText.trim();
    if (!trimmed || isPending) return;
    setMessages((prev) => [
      ...prev.slice(0, idx),
      { role: "user" as const, content: trimmed },
    ]);
    setEditingIdx(null);
    setEditText("");
    let sid = sessionId;
    if (!sid) {
      try {
        const sess = await apiClient.createChatSession({ title: trimmed.slice(0, 60) });
        sid = sess.id;
        onSessionCreated(sess.id, sess.title);
      } catch (err) {
        console.error("[chat] failed to create session:", err);
      }
    }
    await executeQuery(trimmed, sid, false);
  };

  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const restored = textareaRef.current?.value;
    if (restored && !input) setInput(restored);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 128)}px`;
  }, [input]);

  // Core streaming fetch — called by both send() and submitEdit()
  const executeQuery = async (q: string, sid: string | null, isNewSession: boolean) => {
    setIsPending(true);
    setStreamingText("");
    setSynthesisInfo(null);
    abortRef.current = new AbortController();

    let fullText = "";
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let doneData: any = null;
    // Track synthesis metadata locally — state updates don't reflect inside this
    // async closure, so we need a plain variable to carry it into AssistantMessage.
    let localSynthesisInfo: SynthesisInfo | null = null;

    // Shared request body for both the streaming and the non-streaming fallback.
    const body = JSON.stringify({
      query: q,
      document_types: selectedTypes.length > 0 ? selectedTypes : undefined,
      top_k: 3,
      use_reranker: true,
    });

    try {
      const resp = await fetch("/api/v1/query/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        signal: abortRef.current.signal,
      });

      // Stream endpoint missing (e.g. backend not restarted after it was added)
      // → fall back to the non-streaming /query endpoint so chat still works.
      if (resp.status === 404) {
        const fb = await fetch("/api/v1/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body,
          signal: abortRef.current.signal,
        });
        if (!fb.ok) throw new Error(`HTTP ${fb.status}`);
        const json = await fb.json();
        fullText = json.answer ?? "";
        setStreamingText(fullText);
        doneData = {
          confidence: json.confidence,
          confidence_breakdown: json.confidence_breakdown,
          citations: json.citations,
          processing_time_seconds: json.processing_time_seconds,
          retrieval_stats: json.retrieval_stats,
          notes: json.notes,
        };
      } else {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

        const reader = resp.body!.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

      // eslint-disable-next-line no-constant-condition
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const data = line.slice(6).trim();
          if (data === "[DONE]") break;
          if (!data) continue;
          try {
            const event = JSON.parse(data);
            if (event.type === "token") {
              fullText += event.text;
              setStreamingText(fullText);
            } else if (event.type === "synthesis_start") {
              localSynthesisInfo = {
                model: event.model ?? "Gemma 4",
                maxTokens: event.max_tokens ?? 0,
                chunksUsed: event.chunks_used ?? 0,
                storesSearched: event.stores_searched ?? [],
                graphMode: event.graph_mode ?? "none",
                graphExpanded: event.graph_expanded ?? 0,
              };
              setSynthesisInfo(localSynthesisInfo);
            } else if (event.type === "done") {
              doneData = event;
            }
          } catch { /* ignore malformed SSE lines */ }
        }
      }
      }  // close else block

      const assistantMsg: AssistantMessage = {
        role: "assistant",
        content: fullText || "No response received.",
        confidence: doneData?.confidence ?? 0,
        confidenceBreakdown: doneData?.confidence_breakdown ?? null,
        citations: doneData?.citations ?? [],
        processingTime: doneData?.processing_time_seconds ?? 0,
        storesSearched: doneData?.retrieval_stats?.stores_searched ?? [],
        totalRetrieved: doneData?.retrieval_stats?.total_retrieved ?? 0,
        notes: doneData?.notes ?? null,
        synthesisInfo: localSynthesisInfo ?? undefined,
      };

      if (sid === sessionIdRef.current) {
        setMessages((prev) => [...prev, assistantMsg]);
      }

      if (sid) {
        const activeSid = sid;
        (async () => {
          try {
            await apiClient.addChatMessage(activeSid, { role: "user", content: q });
            await apiClient.addChatMessage(activeSid, {
              role: "assistant",
              content: assistantMsg.content,
              confidence: assistantMsg.confidence,
              processing_time: assistantMsg.processingTime,
              stores_searched: assistantMsg.storesSearched,
              notes: assistantMsg.notes ?? undefined,
              citations: assistantMsg.citations,
            });
            onMessageSaved();
            if (isNewSession) {
              apiClient.generateChatTitle(activeSid)
                .then(({ title }) => onTitleGenerated(activeSid, title))
                .catch(console.error);
            }
          } catch (err) {
            console.error("[chat] failed to save messages:", err);
          }
        })();
      }
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (sid === sessionIdRef.current) {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: "Sorry, something went wrong. Please try again.",
            confidence: 0,
            citations: [],
            processingTime: 0,
            storesSearched: [],
            totalRetrieved: 0,
            notes: err instanceof Error ? err.message : String(err),
            isError: true,
          },
        ]);
      }
    } finally {
      setStreamingText(null);
      setIsPending(false);
    }
  };

  const send = async (query: string) => {
    const q = query.trim();
    if (!q || isPending) return;
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setInput("");

    let sid = sessionId;
    let isNewSession = false;
    if (!sid) {
      try {
        const sess = await apiClient.createChatSession({ title: q.slice(0, 60) });
        sid = sess.id;
        isNewSession = true;
        setSaveError(null);
        onSessionCreated(sess.id, sess.title);
      } catch (err) {
        console.error("[chat] failed to create session:", err);
        setSaveError("Chat history unavailable — your message sent but won't be saved.");
      }
    }

    await executeQuery(q, sid, isNewSession);
  };

  const currentText = () => textareaRef.current?.value || input;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    send(currentText());
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send(currentText());
    }
  };

  const turnCount = Math.ceil(messages.length / 2);

  if (isSwitchingSession) {
    return (
      <div className="h-full flex items-center justify-center bg-white dark:bg-gray-900 rounded-xl border border-gray-200 dark:border-gray-800">
        <div className="flex flex-col items-center gap-3">
          <Loader2 className="h-6 w-6 animate-spin text-blue-400" />
          <p className="text-sm text-gray-500 dark:text-gray-400">Loading chat…</p>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-white dark:bg-gray-900 rounded-xl border border-gray-200 dark:border-gray-800 shadow-xl overflow-hidden">
      {/* ── Header ── */}
      <div className="flex-shrink-0 border-b border-gray-200 dark:border-gray-800 bg-white/80 dark:bg-gray-900/80 backdrop-blur-sm px-5 py-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          {/* Sidebar toggle */}
          <button
            type="button"
            onClick={onToggleSidebar}
            title={sidebarOpen ? "Hide chat history" : "Show chat history"}
            className={cn(
              "p-1.5 rounded-lg transition-all",
              sidebarOpen
                ? "bg-blue-100 dark:bg-blue-500/20 text-blue-600 dark:text-blue-400"
                : "text-gray-400 dark:text-gray-500 hover:text-gray-700 dark:hover:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-800"
            )}
          >
            <PanelLeft className="h-4 w-4" />
          </button>

          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <MessageSquare className="h-3.5 w-3.5 text-white" />
          </div>
          <div>
            <span className="text-sm font-semibold text-gray-900 dark:text-gray-100">
              Document Chat
            </span>
            {turnCount > 0 && (
              <span className="text-xs text-gray-500 ml-2">
                {turnCount} turn{turnCount !== 1 ? "s" : ""}
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 flex-wrap justify-end">
        </div>
      </div>

      {/* ── Messages ── */}
      <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
        {messages.length === 0 && !isPending && (
          <div className="h-full flex flex-col items-center justify-center text-center py-12">
            <div className="w-16 h-16 bg-gradient-to-br from-blue-500/20 to-indigo-600/20 rounded-2xl flex items-center justify-center mb-4 border border-blue-500/20">
              <Bot className="h-8 w-8 text-blue-400" />
            </div>
            <p className="text-base font-medium text-gray-800 dark:text-gray-200 mb-1">
              Ask about your documents
            </p>
            <p className="text-sm text-gray-500 dark:text-gray-500 max-w-sm mb-8">
              I search all uploaded documents using semantic embeddings and synthesise accurate
              answers with source citations.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-w-lg w-full">
              {SUGGESTED.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => send(q)}
                  className="px-4 py-3 text-sm text-gray-700 dark:text-gray-300 bg-gray-100 dark:bg-gray-800/50 border border-gray-200 dark:border-gray-700/50 rounded-xl hover:bg-gray-200 dark:hover:bg-gray-700/50 hover:border-gray-300 dark:hover:border-gray-600 hover:text-gray-900 dark:hover:text-gray-100 transition-all text-left group"
                >
                  <span className="text-blue-400 mr-1.5 group-hover:text-blue-300">→</span>
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg, msgIdx) =>
          msg.role === "user" ? (
            /* User bubble */
            <div key={msgIdx} className="flex items-start justify-end gap-2.5 group/umsg">
              {editingIdx === msgIdx ? (
                /* ── Edit mode ── */
                <div className="max-w-[80%] w-full space-y-2">
                  <textarea
                    value={editText}
                    onChange={(e) => setEditText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submitEdit(msgIdx); }
                      if (e.key === "Escape") cancelEdit();
                    }}
                    autoFocus
                    rows={Math.min(editText.split("\n").length + 1, 8)}
                    className="w-full text-sm bg-white dark:bg-gray-800 border-2 border-blue-400 dark:border-blue-500 rounded-xl px-4 py-3 focus:ring-2 focus:ring-blue-500/30 outline-none resize-none text-gray-900 dark:text-gray-100 leading-relaxed shadow-sm"
                  />
                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={cancelEdit}
                      className="px-3 py-1.5 text-xs text-gray-600 dark:text-gray-400 bg-gray-100 dark:bg-gray-800 border border-gray-300 dark:border-gray-700 rounded-lg hover:bg-gray-200 dark:hover:bg-gray-700 transition-all"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={() => submitEdit(msgIdx)}
                      disabled={!editText.trim() || isPending}
                      className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-40 disabled:cursor-not-allowed transition-all flex items-center gap-1.5"
                    >
                      <Send className="h-3 w-3" />
                      Send
                    </button>
                  </div>
                </div>
              ) : (
                /* ── Normal mode ── */
                <div className="relative max-w-[72%]">
                  {/* Hover actions: edit + copy */}
                  <div className="absolute top-1 -left-[4.5rem] opacity-0 group-hover/umsg:opacity-100 transition-opacity flex gap-1">
                    <button
                      type="button"
                      onClick={() => startEdit(msgIdx, msg.content)}
                      className="p-1.5 rounded-lg bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 shadow-sm hover:bg-gray-50 dark:hover:bg-gray-700 text-gray-400 dark:text-gray-500 hover:text-gray-700 dark:hover:text-gray-200 transition-all"
                      title="Edit message"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => copyToClipboard(msg.content, msgIdx)}
                      className="p-1.5 rounded-lg bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 shadow-sm hover:bg-gray-50 dark:hover:bg-gray-700 text-gray-400 dark:text-gray-500 hover:text-gray-700 dark:hover:text-gray-200 transition-all"
                      title="Copy message"
                    >
                      {copiedIdx === msgIdx
                        ? <Check className="h-3 w-3 text-green-500" />
                        : <Copy className="h-3 w-3" />}
                    </button>
                  </div>
                  <div className="bg-blue-600 text-white text-sm px-4 py-3 rounded-2xl rounded-tr-md whitespace-pre-wrap leading-relaxed shadow-lg shadow-blue-600/10">
                    {msg.content}
                  </div>
                </div>
              )}
              <div className="flex-shrink-0 w-8 h-8 bg-gray-200 dark:bg-gray-700 rounded-xl flex items-center justify-center">
                <User className="h-4 w-4 text-gray-600 dark:text-gray-300" />
              </div>
            </div>
          ) : (
            /* Assistant bubble */
            <div key={msgIdx} className="flex items-start gap-2.5">
              <div className="flex-shrink-0 w-8 h-8 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-xl flex items-center justify-center shadow-lg shadow-blue-500/20">
                <Bot className="h-4 w-4 text-white" />
              </div>

              <div className="max-w-[80%] min-w-[300px] space-y-2">
                {/* Answer card */}
                <div className="bg-gray-50 dark:bg-gray-800/40 border border-gray-200 dark:border-gray-700/40 rounded-2xl rounded-tl-md overflow-hidden backdrop-blur-sm">
                  <div className="px-5 py-4">
                    <RenderedAnswer content={msg.content} isError={msg.isError} />

                    {msg.notes && msg.notes !== "null" && !msg.isError && (
                      <div className="mt-3 flex items-start gap-2 text-xs text-gray-500 bg-gray-100/80 dark:bg-gray-800/40 rounded-lg px-3 py-2 border border-gray-200 dark:border-gray-700/30">
                        <Info className="h-3 w-3 mt-0.5 flex-shrink-0 text-gray-400 dark:text-gray-600" />
                        <span className="italic leading-relaxed">{msg.notes}</span>
                      </div>
                    )}
                    {msg.notes && msg.isError && (
                      <p className="mt-2 text-xs text-red-400/70 italic">{msg.notes}</p>
                    )}
                  </div>

                  {/* Stats bar */}
                  {!msg.isError && (
                    <div className="px-5 py-2.5 bg-gray-100/80 dark:bg-gray-900/40 border-t border-gray-200 dark:border-gray-700/30 space-y-2">
                      {/* Model attribution */}
                      {msg.synthesisInfo && (
                        <div className="flex items-center flex-wrap gap-x-2 gap-y-1 pb-2 border-b border-gray-200/70 dark:border-gray-700/30">

                          <div className="flex items-center gap-1">
                            <Sparkles className="h-2.5 w-2.5 text-blue-400" />
                            <span className="text-[10px] font-mono font-semibold text-blue-400">{msg.synthesisInfo.model}</span>
                          </div>
                          <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                          <span className="text-[10px] text-gray-400 dark:text-gray-500">{msg.synthesisInfo.chunksUsed} chunks synthesized</span>
                          <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                          <span className="text-[10px] text-gray-400 dark:text-gray-500">{msg.synthesisInfo.maxTokens} tok budget</span>
                          {msg.synthesisInfo.storesSearched.length > 0 && (
                            <>
                              <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                              <span className="text-[10px] text-gray-400 dark:text-gray-500">
                                {msg.synthesisInfo.storesSearched.join(", ")}
                              </span>
                            </>
                          )}
                          {msg.synthesisInfo.graphMode && msg.synthesisInfo.graphMode !== "none" && (
                            <>
                              <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                              <span
                                className="text-[10px] font-semibold text-cyan-400"
                                title="This answer's retrieval queried the Neo4j knowledge graph, not just plain vector search"
                              >
                                Graph: {msg.synthesisInfo.graphMode}
                                {typeof msg.synthesisInfo.graphExpanded === "number" &&
                                  ` (+${msg.synthesisInfo.graphExpanded})`}
                              </span>
                            </>
                          )}
                        </div>
                      )}
                      {/* Pipeline stages — always shown as completed */}
                      <StaticPipeline synthesisInfo={msg.synthesisInfo} embeddingModel={embeddingModel} rerankerName={rerankerName} />
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-start gap-3">
                          <ConfidenceBadge confidence={msg.confidence} breakdown={msg.confidenceBreakdown} />

                          <div className="flex items-center gap-1 text-[10px] text-gray-500 dark:text-gray-500 pt-0.5">
                            <Clock className="h-2.5 w-2.5" />
                            {msg.processingTime}s
                          </div>
                        </div>

                        <div className="flex items-center gap-1 flex-shrink-0" title="Knowledge stores searched for this query">
                          {msg.storesSearched.map((s) => {
                            const meta = STORE_META[s] ?? STORE_META.vector;
                            const Icon = meta.icon;
                            return (
                              <span
                                key={s}
                                title={meta.title}
                                className={cn(
                                  "inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-md border cursor-default",
                                  meta.color
                                )}
                              >
                                <Icon className="h-2.5 w-2.5" />
                                {meta.label}
                              </span>
                            );
                          })}

                          {/* Agentic stats badge — visible only when backend flag is on */}
                          {msg.agenticStats && (
                            <span
                              className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-md border bg-violet-500/10 text-violet-400 border-violet-500/20"
                              title={
                                msg.agenticStats.raven?.reframed
                                  ? `RAVEN reframed: "${msg.agenticStats.raven.reframed}"`
                                  : "Agentic RAG"
                              }
                            >
                              <Zap className="h-2.5 w-2.5" />
                              Agentic
                              {(msg.agenticStats.loops ?? 0) > 0 && (
                                <span className="opacity-70">×{msg.agenticStats.loops}</span>
                              )}
                            </span>
                          )}

                          {/* Copy response */}
                          <button
                            type="button"
                            onClick={() => copyToClipboard(msg.content, msgIdx)}
                            className="ml-1 p-1.5 rounded-lg text-gray-400 dark:text-gray-500 hover:text-gray-700 dark:hover:text-gray-200 hover:bg-gray-200 dark:hover:bg-gray-700/50 transition-all"
                            title="Copy response"
                          >
                            {copiedIdx === msgIdx
                              ? <Check className="h-3 w-3 text-green-500" />
                              : <Copy className="h-3 w-3" />}
                          </button>

                          {/* Regenerate (last assistant message only) */}
                          {msgIdx === messages.length - 1 && !isPending && (
                            <button
                              type="button"
                              onClick={() => {
                                const lastUser = [...messages].slice(0, msgIdx).reverse().find((m) => m.role === "user");
                                if (lastUser) send(lastUser.content);
                              }}
                              className="p-1.5 rounded-lg text-gray-400 dark:text-gray-500 hover:text-gray-700 dark:hover:text-gray-200 hover:bg-gray-200 dark:hover:bg-gray-700/50 transition-all"
                              title="Regenerate response"
                            >
                              <RotateCcw className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Source documents */}
                {!msg.isError && msg.citations.length > 0 && (
                  <div className="space-y-2">
                    <div className="flex flex-wrap gap-1.5">
                      {groupSources(msg.citations).map(({ filename, pages, pdfUrl, imageUrl, storeType }) => {
                        const truncatedName = filename.length > 35 ? filename.slice(0, 32) + "…" : filename;
                        const isImageSource = storeType === "image" && imageUrl;
                        const linkHref = isImageSource ? imageUrl : pdfUrl;
                        const linkTitle = isImageSource
                          ? `${filename} — View image`
                          : `${filename} — Open source PDF`;

                        return linkHref ? (
                          <a
                            key={filename}
                            href={linkHref}
                            target="_blank"
                            rel="noopener noreferrer"
                            title={linkTitle}
                            className={cn(
                              "inline-flex items-center gap-1.5 text-[11px] rounded-lg px-2.5 py-1.5 border transition-all group",
                              isImageSource
                                ? "bg-pink-500/5 text-gray-300 hover:text-pink-300 border-pink-700/30 hover:border-pink-500/40"
                                : "bg-gray-100 dark:bg-gray-800/50 text-gray-600 dark:text-gray-300 hover:text-blue-600 dark:hover:text-blue-300 border-gray-200 dark:border-gray-700/40 hover:border-blue-400/50 dark:hover:border-blue-500/30"
                            )}
                          >
                            <FileText className={cn("h-3 w-3 flex-shrink-0", isImageSource ? "text-pink-500/60 group-hover:text-pink-400" : "text-gray-500 group-hover:text-blue-400")} />
                            <span className="font-medium truncate">{truncatedName}</span>
                            {pages.length > 0 && (
                              <span className="text-gray-400 dark:text-gray-600 text-[10px]">
                                p.{pages.join(", ")}
                              </span>
                            )}
                            <ExternalLink className={cn("h-2.5 w-2.5", isImageSource ? "text-pink-500/50 group-hover:text-pink-400" : "text-gray-600 group-hover:text-blue-400")} />
                          </a>
                        ) : (
                          <span
                            key={filename}
                            className="inline-flex items-center gap-1.5 text-[11px] bg-gray-100 dark:bg-gray-800/50 text-gray-500 dark:text-gray-400 rounded-lg px-2.5 py-1.5 border border-gray-200 dark:border-gray-700/40"
                          >
                            <FileText className="h-3 w-3 text-gray-500 flex-shrink-0" />
                            <span className="font-medium truncate">{truncatedName}</span>
                            {pages.length > 0 && (
                              <span className="text-gray-400 dark:text-gray-600 text-[10px]">
                                p.{pages.join(", ")}
                              </span>
                            )}
                          </span>
                        );
                      })}
                    </div>

                    <CitationPanel citations={msg.citations} />
                  </div>
                )}
              </div>
            </div>
          )
        )}

        {/* Streaming bubble: QueryTimeline while retrieving, live markdown once tokens arrive */}
        {streamingText !== null && (
          <div className="flex items-start gap-2.5">
            <div className="flex-shrink-0 w-8 h-8 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-xl flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Bot className="h-4 w-4 text-white" />
            </div>
            <div className="max-w-[80%] min-w-[300px]">
              <div className="bg-gray-50 dark:bg-gray-800/40 border border-gray-200 dark:border-gray-700/40 rounded-2xl rounded-tl-md overflow-hidden backdrop-blur-sm px-5 py-4">
                {streamingText.length > 0 ? (
                  <>
                    {synthesisInfo && (
                      <div className="flex items-center flex-wrap gap-x-2 gap-y-1 mb-3 pb-2.5 border-b border-gray-200 dark:border-gray-700/40">
                        <div className="flex items-center gap-1.5">
                          <Sparkles className="h-3 w-3 text-blue-400 flex-shrink-0" />
                          <span className="text-[10px] font-mono font-semibold text-blue-400">{synthesisInfo.model}</span>
                        </div>
                        <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                        <span className="text-[10px] text-gray-400 dark:text-gray-500">{synthesisInfo.chunksUsed} chunks in context</span>
                        <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                        <span className="text-[10px] text-gray-400 dark:text-gray-500">{synthesisInfo.maxTokens} token budget</span>
                        {synthesisInfo.storesSearched.length > 0 && (
                          <>
                            <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                            <span className="text-[10px] text-gray-400 dark:text-gray-500">
                              {synthesisInfo.storesSearched.join(", ")}
                            </span>
                          </>
                        )}
                        {synthesisInfo.graphMode && synthesisInfo.graphMode !== "none" && (
                          <>
                            <span className="text-[10px] text-gray-300 dark:text-gray-600 select-none">·</span>
                            <span
                              className="text-[10px] font-semibold text-cyan-400"
                              title="This answer's retrieval queried the Neo4j knowledge graph, not just plain vector search"
                            >
                              Graph: {synthesisInfo.graphMode}
                              {typeof synthesisInfo.graphExpanded === "number" && ` (+${synthesisInfo.graphExpanded})`}
                            </span>
                          </>
                        )}
                      </div>
                    )}
                    <RenderedAnswer content={streamingText} />
                    <span className="inline-block w-1.5 h-4 bg-blue-400 animate-pulse ml-0.5 rounded-sm align-middle" />
                  </>
                ) : (
                  <QueryTimeline synthesisInfo={synthesisInfo} embeddingModel={embeddingModel} rerankerName={rerankerName} />
                )}
              </div>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* ── Save error banner ── */}
      {saveError && (
        <div className="mx-5 mb-0 mt-2 rounded-lg bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800 px-3 py-2 text-sm text-amber-700 dark:text-amber-300 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 flex-shrink-0" />
          {saveError}
        </div>
      )}

      {/* ── Input ── */}
      <div className="flex-shrink-0 border-t border-gray-200 dark:border-gray-800 bg-white/80 dark:bg-gray-900/80 backdrop-blur-sm px-5 py-4">
        <form onSubmit={handleSubmit} className="flex items-end gap-3">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about your documents… (Enter to send, Shift+Enter for new line)"
            rows={1}
            disabled={isPending}
            className="flex-1 resize-none text-sm bg-white dark:bg-gray-800/50 border-2 border-blue-400 dark:border-blue-500/40 shadow-sm rounded-xl px-4 py-3 focus:ring-2 focus:ring-blue-500/40 focus:border-blue-600 dark:focus:border-blue-400 outline-none disabled:opacity-50 overflow-y-auto leading-relaxed text-gray-900 dark:text-gray-100 placeholder:text-gray-400 dark:placeholder:text-gray-500 transition-all"
            style={{ minHeight: "46px", maxHeight: "128px" }}
          />
          <button
            type="submit"
            disabled={isPending || !input.trim()}
            className="flex-shrink-0 w-11 h-11 bg-gradient-to-r from-blue-500 to-indigo-600 text-white rounded-xl hover:from-blue-600 hover:to-indigo-700 disabled:opacity-40 disabled:cursor-not-allowed flex items-center justify-center transition-all shadow-lg shadow-blue-500/20 disabled:shadow-none"
          >
            {isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          </button>
        </form>
        <p className="text-[10px] text-gray-400 dark:text-gray-600 mt-2 text-center tracking-wide">
          BGE similarity search · Re-Ranker · Gemma 4 synthesis
        </p>
      </div>
    </div>
  );
}

// ── Page ───────────────────────────────────────────────────────────────────────

export default function QueryPage() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const [loadedMessages, setLoadedMessages] = useState<ChatMessage[]>([]);
  const [selectedTypes] = useState<DocumentType[]>([]);
  const [switchingSession, setSwitchingSession] = useState(false);
  const [newChatKey, setNewChatKey] = useState(0);
  // Live model names fetched from the backend /health endpoint so the pipeline
  // display always shows what is actually configured, not a hardcoded string.
  const [embeddingModel, setEmbeddingModel] = useState("bge-large-en-v1.5");
  const [rerankerName, setRerankerName] = useState("ms-marco-MiniLM-L-6-v2");

  useEffect(() => {
    const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
    fetch(`${API}/api/v1/health`)
      .then((r) => r.json())
      .then((d) => {
        if (d.embedding_model) setEmbeddingModel(d.embedding_model);
        if (d.reranker_name) setRerankerName(d.reranker_name);
      })
      .catch(() => { /* keep defaults on error */ });
  }, []);

  const loadSessions = useCallback(async () => {
    setSessionsLoading(true);
    try {
      const data = await apiClient.listChatSessions();
      setSessions(data);
    } catch (err) {
      console.error("[chat] failed to load sessions:", err);
    } finally {
      setSessionsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSessions();
  }, [loadSessions]);

  const handleNewChat = () => {
    setCurrentSessionId(null);
    setLoadedMessages([]);
    setNewChatKey((k) => k + 1);
  };

  const handleSwitchSession = async (sessionId: string) => {
    if (sessionId === currentSessionId) return;
    setSwitchingSession(true);
    try {
      const data = await apiClient.getChatSession(sessionId);
      const msgs: ChatMessage[] = (data.messages as ChatMessageRecord[]).map((m) => {
        if (m.role === "user") return { role: "user" as const, content: m.content };
        return {
          role: "assistant" as const,
          content: m.content,
          confidence: m.confidence ?? 0,
          citations: (m.citations as CitationItem[]) ?? [],
          processingTime: m.processing_time ?? 0,
          storesSearched: m.stores_searched ?? [],
          totalRetrieved: 0,
          notes: m.notes ?? null,
        };
      });
      setLoadedMessages(msgs);
      setCurrentSessionId(sessionId);
      setNewChatKey((k) => k + 1); // force DocumentChat remount with loaded messages
    } catch (err) {
      console.error("[chat] failed to switch session:", err);
    } finally {
      setSwitchingSession(false);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    await apiClient.deleteChatSession(sessionId);
    setSessions((prev) => prev.filter((s) => s.id !== sessionId));
    if (currentSessionId === sessionId) {
      setCurrentSessionId(null);
      setLoadedMessages([]);
      setNewChatKey((k) => k + 1);
    }
  };

  const handleSessionCreated = (id: string, title: string) => {
    setCurrentSessionId(id);
    setSessions((prev) => [
      {
        id,
        title,
        message_count: 0,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      },
      ...prev,
    ]);
  };

  const handleMessageSaved = useCallback(() => {
    apiClient.listChatSessions().then(setSessions).catch(console.error);
  }, []);

  const handleTitleGenerated = useCallback((sessionId: string, title: string) => {
    setSessions((prev) =>
      prev.map((s) => (s.id === sessionId ? { ...s, title } : s))
    );
  }, []);

  return (
    <div className="flex gap-3 h-full overflow-hidden">
      {/* Sidebar */}
      <div
        className={cn(
          "transition-all duration-300 flex-shrink-0 overflow-hidden",
          sidebarOpen ? "w-64 opacity-100" : "w-0 opacity-0 pointer-events-none"
        )}
      >
        <RecentChatsSidebar
          sessions={sessions}
          currentSessionId={currentSessionId}
          isLoading={sessionsLoading}
          onNewChat={handleNewChat}
          onSessionClick={handleSwitchSession}
          onDeleteSession={handleDeleteSession}
        />
      </div>

      {/* Chat panel */}
      <div className="flex-1 min-w-0">
        <DocumentChat
          resetSignal={newChatKey}
          sessionId={currentSessionId}
          initialMessages={loadedMessages}
          onSessionCreated={handleSessionCreated}
          onMessageSaved={handleMessageSaved}
          onTitleGenerated={handleTitleGenerated}
          selectedTypes={selectedTypes}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((o) => !o)}
          isSwitchingSession={switchingSession}
          embeddingModel={embeddingModel}
          rerankerName={rerankerName}
        />
      </div>
    </div>
  );
}
