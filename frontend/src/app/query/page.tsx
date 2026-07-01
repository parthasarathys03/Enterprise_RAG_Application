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

interface UserMessage {
  role: "user";
  content: string;
}

interface AssistantMessage {
  role: "assistant";
  content: string;
  confidence: number;
  citations: CitationItem[];
  processingTime: number;
  storesSearched: string[];
  totalRetrieved: number;
  notes: string | null;
  isError?: boolean;
  agenticStats?: {
    raven?: { reframed?: string; sub_queries?: string[]; used_fallback?: boolean };
    loops?: number;
    hybrid?: boolean;
  } | null;
}

type ChatMessage = UserMessage | AssistantMessage;

// ── Constants ──────────────────────────────────────────────────────────────────

const STORE_META: Record<string, { label: string; color: string; icon: typeof BookOpen }> = {
  vector:   { label: "Semantic", color: "bg-blue-500/10 text-blue-400 border-blue-500/20",     icon: Zap },
  clause:   { label: "Legal",    color: "bg-purple-500/10 text-purple-400 border-purple-500/20", icon: Shield },
  research: { label: "Research", color: "bg-amber-500/10 text-amber-400 border-amber-500/20",   icon: BookOpen },
  table:    { label: "Table",    color: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20", icon: FileText },
  image:    { label: "Image",    color: "bg-pink-500/10 text-pink-400 border-pink-500/20",      icon: FileText },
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
  // citation markers: [2], [12], runs like [1][2] — in a RAG answer [n] is
  // always a source ref, so strip every one (with any leading space).
  t = t.replace(/[ \t]*\[\d+\]/g, "");
  // fenced code blocks → keep inner text
  t = t.replace(/```[a-zA-Z0-9]*\n?([\s\S]*?)```/g, "$1");
  // images ![alt](url) → alt ; links [text](url) → text
  t = t.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1");
  t = t.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1");
  // headings: drop leading #'s
  t = t.replace(/^#{1,6}\s+/gm, "");
  // blockquote markers
  t = t.replace(/^\s*>\s?/gm, "");
  // bold/italic/strikethrough markers
  t = t.replace(/(\*\*|__)(.*?)\1/g, "$2");
  t = t.replace(/(\*|_)(.*?)\1/g, "$2");
  t = t.replace(/~~(.*?)~~/g, "$1");
  // inline code backticks
  t = t.replace(/`([^`]*)`/g, "$1");
  // unordered list markers → bullet
  t = t.replace(/^\s*[-*+]\s+/gm, "• ");
  // table separator rows (|---|---|)
  t = t.replace(/^\s*\|?[\s:|-]+\|?\s*$/gm, "");
  // table cell pipes → spaced
  t = t.replace(/^\s*\|(.+)\|\s*$/gm, (_m, row) =>
    row.split("|").map((c: string) => c.trim()).filter(Boolean).join("  "));
  // collapse 3+ blank lines
  t = t.replace(/\n{3,}/g, "\n\n");
  return t.trim();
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

// ── Query pipeline timeline ───────────────────────────────────────────────────

const PIPELINE_STAGES: { id: string; label: string; detail: string; estimatedMs: number }[] = [
  {
    id: "embed",
    label: "Embedding query",
    detail: "Converting question to 1024-dim BGE vector",
    estimatedMs: 300,
  },
  // Agentic stages (raven, hybrid, spyder) — inserted by SSE stage events when
  // AGENTIC_RAG_ENABLED=True. They appear here as fallback time-estimate entries
  // so the animation degrades gracefully when the backend flag is off.
  {
    id: "raven",
    label: "Reframing query",
    detail: "RAVEN expanding and decomposing the query",
    estimatedMs: 800,
  },
  {
    id: "hybrid",
    label: "Hybrid keyword + semantic search",
    detail: "Fusing HNSW vector search with full-text GIN keyword search",
    estimatedMs: 1500,
  },
  {
    id: "retrieve",
    label: "Searching documents",
    detail: "Parallel HNSW vector search across knowledge stores",
    estimatedMs: 1200,
  },
  {
    id: "rerank",
    label: "Re-ranking results",
    detail: "Cross-encoder scoring · MiniLM-L-6-v2",
    estimatedMs: 400,
  },
  {
    id: "spyder",
    label: "Refining results",
    detail: "SPYDER judging retrieval sufficiency",
    estimatedMs: 600,
  },
  {
    id: "synthesize",
    label: "Gemma 4 synthesizing",
    detail: "Building answer from retrieved context",
    estimatedMs: Infinity,
  },
];

function QueryTimeline({ activeStageId }: { activeStageId?: string | null }) {
  const [activeIdx, setActiveIdx] = useState(0);
  const [elapsedMs, setElapsedMs] = useState(0);
  const startRef = useRef(Date.now());

  // When the backend emits SSE stage events, activeStageId drives the active
  // stage directly. When it is absent (old backend / flag off), the time-estimate
  // animation below keeps working unchanged as a fallback.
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
  }, [activeStageId]);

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
                  <p className="text-[10px] text-gray-400 dark:text-gray-500 mt-0.5 leading-relaxed">
                    {stage.detail}
                  </p>
                )}
              </div>
            </div>
          );
        })}
      </div>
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
}: DocumentChatProps) {
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages);
  const [input, setInput] = useState("");
  const [saveError, setSaveError] = useState<string | null>(null);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editText, setEditText] = useState("");
  const [isPending, setIsPending] = useState(false);
  const [streamingText, setStreamingText] = useState<string | null>(null);
  // Tracks the latest SSE stage event stage id for QueryTimeline.
  // Null when no agentic stage events have arrived (old backend / flag off).
  const [activeStageId, setActiveStageId] = useState<string | null>(null);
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetSignal]);

  // Live mirror of the active session so the async query result (which may resolve
  // after the user switched away) only renders into the view if it still belongs
  // to the session on screen. The DB save runs regardless of which view is active.
  const sessionIdRef = useRef(sessionId);
  useEffect(() => {
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  const copyToClipboard = (text: string, idx: number) => {
    navigator.clipboard.writeText(markdownToPlainText(text)).then(() => {
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx(null), 2000);
    });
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
    setActiveStageId(null);
    abortRef.current = new AbortController();

    let fullText = "";
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let doneData: any = null;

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
              } else if (event.type === "done") {
                doneData = event;
              } else if (event.type === "stage" && typeof event.stage === "string") {
                // Agentic SSE stage event — advance the QueryTimeline indicator.
                // stage may be "raven", "hybrid", "spyder" (with loop n) or any
                // future stage. Falls back to time-estimate animation if absent.
                const stageLabel = event.stage === "spyder" && event.loop > 1
                  ? `spyder`  // same id; label shown is the static one
                  : event.stage;
                setActiveStageId(stageLabel);
              }
            } catch { /* ignore malformed SSE lines */ }
          }
        }
      }

      const assistantMsg: AssistantMessage = {
        role: "assistant",
        content: fullText || "No response received.",
        confidence: doneData?.confidence ?? 0,
        citations: doneData?.citations ?? [],
        processingTime: doneData?.processing_time_seconds ?? 0,
        storesSearched: doneData?.retrieval_stats?.stores_searched ?? [],
        totalRetrieved: doneData?.retrieval_stats?.total_retrieved ?? 0,
        notes: doneData?.notes ?? null,
        // Optional agentic stats — present only when AGENTIC_RAG_ENABLED=True.
        agenticStats: doneData?.agentic_stats ?? null,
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
                    <div className="px-5 py-2.5 bg-gray-100/80 dark:bg-gray-900/40 border-t border-gray-200 dark:border-gray-700/30">
                      <div className="flex items-center justify-between gap-3">
                        <div className="flex items-center gap-3">
                          {(() => {
                            const ci = confidenceInfo(msg.confidence);
                            return (
                              <div className="flex items-center gap-1.5">
                                <div className="w-16 h-1.5 rounded-full bg-gray-200 dark:bg-gray-700/50 overflow-hidden">
                                  <div
                                    className={cn("h-full rounded-full transition-all", ci.bg)}
                                    style={{ width: `${Math.round(msg.confidence * 100)}%` }}
                                  />
                                </div>
                                <span className={cn("text-[10px] font-medium", ci.color)}>
                                  {Math.round(msg.confidence * 100)}%
                                </span>
                              </div>
                            );
                          })()}

                          <div className="flex items-center gap-1 text-[10px] text-gray-500 dark:text-gray-500">
                            <Clock className="h-2.5 w-2.5" />
                            {msg.processingTime}s
                          </div>
                        </div>

                        <div className="flex items-center gap-1">
                          {msg.storesSearched.map((s) => {
                            const meta = STORE_META[s] ?? STORE_META.vector;
                            const Icon = meta.icon;
                            return (
                              <span
                                key={s}
                                className={cn(
                                  "inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-md border",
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
                    <RenderedAnswer content={streamingText} />
                    <span className="inline-block w-1.5 h-4 bg-blue-400 animate-pulse ml-0.5 rounded-sm align-middle" />
                  </>
                ) : (
                  <QueryTimeline activeStageId={activeStageId} />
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
        />
      </div>
    </div>
  );
}
