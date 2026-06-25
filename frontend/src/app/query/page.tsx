"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { useMutation } from "@tanstack/react-query";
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
} from "lucide-react";
import { apiClient } from "@/lib/api-client";
import type { CitationItem, DocumentType, QueryResponse } from "@/lib/types";
import { DOC_TYPE_COLORS } from "@/lib/types";
import { cn } from "@/lib/utils";

// ── Types ──────────────────────────────────────────────────────────────────────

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
}

type ChatMessage = UserMessage | AssistantMessage;

// ── Constants ──────────────────────────────────────────────────────────────────

const DOC_TYPES: { value: DocumentType; label: string }[] = [
  { value: "policy", label: "Policy" },
  { value: "financial", label: "Financial" },
  { value: "legal", label: "Legal" },
  { value: "entity", label: "Entity" },
  { value: "research", label: "Research" },
];

const STORE_META: Record<string, { label: string; color: string; icon: typeof BookOpen }> = {
  vector:   { label: "Semantic", color: "bg-blue-500/10 text-blue-400 border-blue-500/20", icon: Zap },
  clause:   { label: "Legal",   color: "bg-purple-500/10 text-purple-400 border-purple-500/20", icon: Shield },
  research: { label: "Research",color: "bg-amber-500/10 text-amber-400 border-amber-500/20", icon: BookOpen },
  table:    { label: "Table",   color: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20", icon: FileText },
  image:    { label: "Image",   color: "bg-pink-500/10 text-pink-400 border-pink-500/20", icon: FileText },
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
): { filename: string; pages: number[]; pdfUrl: string | null; storeType: string; relevanceScore: number }[] {
  const map = new Map<string, { pages: Set<number>; pdfUrl: string | null; storeType: string; maxScore: number }>();
  citations.forEach((c) => {
    if (!map.has(c.filename)) {
      map.set(c.filename, { pages: new Set(), pdfUrl: null, storeType: c.store_type, maxScore: c.relevance_score });
    }
    const entry = map.get(c.filename)!;
    if (c.page_number != null) entry.pages.add(c.page_number);
    if (c.pdf_url && !entry.pdfUrl) entry.pdfUrl = c.pdf_url;
    if (c.relevance_score > entry.maxScore) entry.maxScore = c.relevance_score;
  });
  return Array.from(map.entries()).map(([filename, { pages, pdfUrl, storeType, maxScore }]) => ({
    filename,
    pages: Array.from(pages).sort((a, b) => a - b),
    pdfUrl,
    storeType,
    relevanceScore: maxScore,
  }));
}

/** Confidence label + colour. */
function confidenceInfo(c: number) {
  if (c >= 0.8) return { label: "High confidence", color: "text-emerald-400", bg: "bg-emerald-500" };
  if (c >= 0.6) return { label: "Good confidence", color: "text-blue-400", bg: "bg-blue-500" };
  if (c >= 0.4) return { label: "Moderate", color: "text-amber-400", bg: "bg-amber-500" };
  return { label: "Low confidence", color: "text-gray-400", bg: "bg-gray-500" };
}

// ── Markdown renderer with citation highlighting ──────────────────────────────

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
    <div className="prose prose-sm prose-invert prose-p:leading-relaxed prose-li:marker:text-blue-500 prose-a:text-blue-400 max-w-none">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeRaw]}
        components={{
          // Intercept paragraph and list items to highlight citations [1], [2]
          p: ({ children }) => <p>{highlightCitations(children)}</p>,
          li: ({ children }) => <li>{highlightCitations(children)}</li>,
          
          // Custom underline for important metrics
          u: ({ children }) => <u className="underline decoration-blue-500 decoration-2 underline-offset-2 bg-blue-500/10 px-0.5 rounded-sm">{children}</u>,
          
          // Wrap tables so they don't break flex layout
          table: ({ children }) => (
            <div className="overflow-x-auto my-4 rounded-lg border border-gray-700/50 bg-gray-800/30">
              <table className="min-w-full m-0">{children}</table>
            </div>
          ),
          th: ({ children }) => <th className="px-4 py-2 border-b border-gray-700/50 bg-gray-800/50">{children}</th>,
          td: ({ children }) => <td className="px-4 py-2 border-b border-gray-800/50">{children}</td>,
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

/** Render citation chunk texts and table markdowns as compact readable HTML instead of raw markdown symbols. */
function CitationMarkdown({ content }: { content: string }) {
  // Truncate incredibly long text to avoid browser lag, but keep it generous.
  const displayContent = content.length > 2000 ? content.slice(0, 2000) + "…" : content;
  return (
    <div className="prose-citation text-xs text-gray-300 leading-relaxed bg-gray-900/40 rounded-md p-3 max-h-64 overflow-y-auto">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeRaw]}
        components={{
          h1: ({ children }) => <strong className="block text-gray-200 mt-2 mb-1">{children}</strong>,
          h2: ({ children }) => <strong className="block text-gray-200 mt-2 mb-1">{children}</strong>,
          h3: ({ children }) => <strong className="block text-gray-200 mt-2 mb-1">{children}</strong>,
          h4: ({ children }) => <strong className="block text-gray-200 mt-2 mb-1">{children}</strong>,
          p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
          ul: ({ children }) => <ul className="space-y-1 mb-2 ml-4 list-disc text-gray-400 marker:text-gray-500">{children}</ul>,
          ol: ({ children }) => <ol className="space-y-1 mb-2 ml-4 list-decimal text-gray-400 marker:text-gray-500">{children}</ol>,
          li: ({ children }) => <li className="text-gray-300 pl-1">{children}</li>,
          strong: ({ children }) => <strong className="font-semibold text-gray-200">{children}</strong>,
          em: ({ children }) => <em className="italic text-gray-400">{children}</em>,
          u: ({ children }) => <u className="underline decoration-blue-500/50 decoration-2 underline-offset-2">{children}</u>,
          code: ({ children, className }) => {
            if (className) {
              return <code className="block bg-gray-950/50 rounded p-2 text-[11px] text-gray-400 overflow-x-auto my-2 font-mono">{children}</code>;
            }
            return <code className="bg-gray-800/50 text-gray-300 px-1 py-0.5 rounded text-[11px] font-mono">{children}</code>;
          },
          table: ({ children }) => (
            <div className="overflow-x-auto my-2 rounded border border-gray-700/50">
              <table className="min-w-full text-[11px]">{children}</table>
            </div>
          ),
          thead: ({ children }) => <thead className="bg-gray-800/50">{children}</thead>,
          th: ({ children }) => <th className="px-2 py-1.5 text-left text-gray-300 font-medium border-b border-gray-700/50 whitespace-nowrap">{children}</th>,
          td: ({ children }) => <td className="px-2 py-1.5 text-gray-400 border-b border-gray-800/30 min-w-[100px]">{children}</td>,
        }}
      >
        {displayContent}
      </ReactMarkdown>
    </div>
  );
}

/** Walk through React children and highlight [1], [2] etc. citation markers. */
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

// ── Collapsible citation detail ───────────────────────────────────────────────

function CitationPanel({ citations }: { citations: CitationItem[] }) {
  const [expanded, setExpanded] = useState(false);
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);

  if (citations.length === 0) return null;

  return (
    <div className="mt-1">
      <button
        type="button"
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1.5 text-xs text-gray-400 hover:text-gray-200 transition-colors group"
      >
        {expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        <FileText className="h-3 w-3" />
        <span>{citations.length} source{citations.length !== 1 ? "s" : ""} cited</span>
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
                className="rounded-lg border border-gray-700/40 bg-gray-800/30 overflow-hidden transition-all"
              >
                {/* Citation header */}
                <button
                  type="button"
                  onClick={() => setExpandedIdx(isOpen ? null : idx)}
                  className="w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-gray-700/20 transition-colors"
                >
                  <span className="flex items-center justify-center w-5 h-5 text-[10px] font-bold bg-blue-500/20 text-blue-300 rounded-full border border-blue-500/30 flex-shrink-0">
                    {idx + 1}
                  </span>

                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium text-gray-200 truncate">
                        {c.filename}
                      </span>
                      {c.page_number != null && (
                        <span className="text-[10px] text-gray-500 flex-shrink-0">
                          p.{c.page_number}
                        </span>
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

                  {isOpen ? <ChevronDown className="h-3 w-3 text-gray-500" /> : <ChevronRight className="h-3 w-3 text-gray-500" />}
                </button>

                {/* Expanded chunk text */}
                {isOpen && (
                  <div className="px-3 pb-3 border-t border-gray-700/30">
                    {/* Metadata tags */}
                    <div className="flex flex-wrap gap-1.5 mt-2 mb-2">
                      {c.clause_type && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/10 text-purple-400 border border-purple-500/20">
                          {c.clause_type}
                        </span>
                      )}
                      {c.risk_level && (
                        <span className={cn(
                          "text-[10px] px-1.5 py-0.5 rounded border",
                          c.risk_level.toLowerCase() === "high" ? "bg-red-500/10 text-red-400 border-red-500/20" :
                          c.risk_level.toLowerCase() === "medium" ? "bg-amber-500/10 text-amber-400 border-amber-500/20" :
                          "bg-green-500/10 text-green-400 border-green-500/20"
                        )}>
                          Risk: {c.risk_level}
                        </span>
                      )}
                      {c.section_title && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-700/50 text-gray-400">
                          §{c.section_title}
                        </span>
                      )}
                      {c.source_doi && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-700/50 text-gray-400">
                          DOI: {c.source_doi}
                        </span>
                      )}
                    </div>

                    {/* Chunk text rendered as markdown */}
                    <CitationMarkdown content={c.chunk_text} />

                    {/* Table markdown rendered as table */}
                    {c.table_markdown && (
                      <div className="mt-2">
                        <CitationMarkdown content={c.table_markdown} />
                      </div>
                    )}

                    {/* PDF link */}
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

// ── Component ─────────────────────────────────────────────────────────────────

export default function QueryPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [selectedTypes, setSelectedTypes] = useState<DocumentType[]>([]);

  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // On mount the browser may restore a previously-typed value into the
  // textarea (form restoration on reload/back-nav) WITHOUT firing onChange,
  // leaving React state empty — which disables the send button even though
  // text is visible. Adopt any restored value into state so the UI matches.
  useEffect(() => {
    const restored = textareaRef.current?.value;
    if (restored && !input) setInput(restored);
    // run once on mount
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

  const { mutate, isPending } = useMutation<QueryResponse, Error, string>({
    mutationFn: (query) =>
      apiClient.submitQuery({
        query,
        document_types: selectedTypes.length > 0 ? selectedTypes : undefined,
        top_k: 5,
        use_reranker: true,
      }),
    onSuccess: (data) => {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          confidence: data.confidence,
          citations: data.citations,
          processingTime: data.processing_time_seconds,
          storesSearched: data.retrieval_stats.stores_searched,
          totalRetrieved: data.retrieval_stats.total_retrieved,
          notes: data.notes,
        },
      ]);
    },
    onError: (error) => {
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
          notes: error.message,
          isError: true,
        },
      ]);
    },
  });

  const send = (query: string) => {
    const q = query.trim();
    if (!q || isPending) return;
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setInput("");
    mutate(q);
  };

  // Prefer the live textarea value over state — covers the case where the
  // browser restored text that state hasn't adopted yet.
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

  const toggleType = (type: DocumentType) =>
    setSelectedTypes((prev) =>
      prev.includes(type) ? prev.filter((t) => t !== type) : [...prev, type]
    );

  const clearChat = () => setMessages([]);

  const turnCount = Math.ceil(messages.length / 2);

  return (
    <div className="h-full flex flex-col bg-gray-900 rounded-xl border border-gray-800 shadow-xl overflow-hidden">
      {/* ── Header ── */}
      <div className="flex-shrink-0 border-b border-gray-800 bg-gray-900/80 backdrop-blur-sm px-5 py-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <MessageSquare className="h-3.5 w-3.5 text-white" />
          </div>
          <div>
            <span className="text-sm font-semibold text-gray-100">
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
          <div className="flex items-center gap-1">
            {DOC_TYPES.map(({ value, label }) => (
              <button
                key={value}
                type="button"
                onClick={() => toggleType(value)}
                className={cn(
                  "px-2.5 py-1 text-xs font-medium rounded-lg border transition-all duration-200",
                  selectedTypes.includes(value)
                    ? DOC_TYPE_COLORS[value] + " border-current shadow-sm"
                    : "bg-gray-800/50 text-gray-400 border-gray-700/50 hover:border-gray-600 hover:text-gray-300"
                )}
              >
                {label}
              </button>
            ))}
          </div>

          {messages.length > 0 && (
            <button
              type="button"
              onClick={clearChat}
              className="flex items-center gap-1 text-xs text-gray-500 hover:text-red-400 transition-colors ml-1 px-2 py-1 rounded-lg hover:bg-red-500/10"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </div>
      </div>

      {/* ── Messages ── */}
      <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
        {/* Empty state */}
        {messages.length === 0 && !isPending && (
          <div className="h-full flex flex-col items-center justify-center text-center py-12">
            <div className="w-16 h-16 bg-gradient-to-br from-blue-500/20 to-indigo-600/20 rounded-2xl flex items-center justify-center mb-4 border border-blue-500/20">
              <Bot className="h-8 w-8 text-blue-400" />
            </div>
            <p className="text-base font-medium text-gray-200 mb-1">
              Ask about your documents
            </p>
            <p className="text-sm text-gray-500 max-w-sm mb-8">
              I search all uploaded documents using semantic embeddings and synthesise
              accurate answers with source citations.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-w-lg w-full">
              {SUGGESTED.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => send(q)}
                  className="px-4 py-3 text-sm text-gray-300 bg-gray-800/50 border border-gray-700/50 rounded-xl hover:bg-gray-700/50 hover:border-gray-600 hover:text-gray-100 transition-all text-left group"
                >
                  <span className="text-blue-400 mr-1.5 group-hover:text-blue-300">→</span>
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Chat messages */}
        {messages.map((msg, msgIdx) =>
          msg.role === "user" ? (
            /* User bubble */
            <div key={msgIdx} className="flex items-start justify-end gap-2.5">
              <div className="max-w-[72%] bg-blue-600 text-white text-sm px-4 py-3 rounded-2xl rounded-tr-md whitespace-pre-wrap leading-relaxed shadow-lg shadow-blue-600/10">
                {msg.content}
              </div>
              <div className="flex-shrink-0 w-8 h-8 bg-gray-700 rounded-xl flex items-center justify-center">
                <User className="h-4 w-4 text-gray-300" />
              </div>
            </div>
          ) : (
            /* Assistant bubble */
            <div key={msgIdx} className="flex items-start gap-2.5">
              <div className="flex-shrink-0 w-8 h-8 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-xl flex items-center justify-center shadow-lg shadow-blue-500/20">
                <Bot className="h-4 w-4 text-white" />
              </div>

              <div className="max-w-[80%] min-w-[300px] space-y-2">
                {/* Main answer card */}
                <div className="bg-gray-800/40 border border-gray-700/40 rounded-2xl rounded-tl-md overflow-hidden backdrop-blur-sm">
                  {/* Answer content */}
                  <div className="px-5 py-4">
                    <RenderedAnswer content={msg.content} isError={msg.isError} />

                    {/* Notes */}
                    {msg.notes && !msg.isError && (
                      <div className="mt-3 flex items-start gap-2 text-xs text-gray-500 bg-gray-800/40 rounded-lg px-3 py-2 border border-gray-700/30">
                        <Info className="h-3 w-3 mt-0.5 flex-shrink-0 text-gray-600" />
                        <span className="italic leading-relaxed">{msg.notes}</span>
                      </div>
                    )}
                    {msg.notes && msg.isError && (
                      <p className="mt-2 text-xs text-red-400/70 italic">{msg.notes}</p>
                    )}
                  </div>

                  {/* Stats bar */}
                  {!msg.isError && (
                    <div className="px-5 py-2.5 bg-gray-900/40 border-t border-gray-700/30">
                      <div className="flex items-center justify-between gap-3">
                        {/* Left: confidence + time */}
                        <div className="flex items-center gap-3">
                          {/* Confidence indicator */}
                          {(() => {
                            const ci = confidenceInfo(msg.confidence);
                            return (
                              <div className="flex items-center gap-1.5">
                                <div className="w-16 h-1.5 rounded-full bg-gray-700/50 overflow-hidden">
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

                          {/* Processing time */}
                          <div className="flex items-center gap-1 text-[10px] text-gray-500">
                            <Clock className="h-2.5 w-2.5" />
                            {msg.processingTime}s
                          </div>
                        </div>

                        {/* Right: store badges */}
                        <div className="flex items-center gap-1">
                          {msg.storesSearched.map((s) => {
                            const meta = STORE_META[s] ?? STORE_META.vector;
                            const Icon = meta.icon;
                            return (
                              <span
                                key={s}
                                className={cn("inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-md border", meta.color)}
                              >
                                <Icon className="h-2.5 w-2.5" />
                                {meta.label}
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Source documents */}
                {!msg.isError && msg.citations.length > 0 && (
                  <div className="space-y-2">
                    {/* Quick source summary */}
                    <div className="flex flex-wrap gap-1.5">
                      {groupSources(msg.citations).map(({ filename, pages, pdfUrl }) => {
                        const truncatedName = filename.length > 35 ? filename.slice(0, 32) + "…" : filename;
                        return pdfUrl ? (
                          <a
                            key={filename}
                            href={pdfUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            title={`${filename} — Open source PDF`}
                            className="inline-flex items-center gap-1.5 text-[11px] bg-gray-800/50 text-gray-300 hover:text-blue-300 rounded-lg px-2.5 py-1.5 border border-gray-700/40 hover:border-blue-500/30 transition-all group"
                          >
                            <FileText className="h-3 w-3 text-gray-500 group-hover:text-blue-400 flex-shrink-0" />
                            <span className="font-medium truncate">{truncatedName}</span>
                            {pages.length > 0 && (
                              <span className="text-gray-600 text-[10px]">
                                p.{pages.join(", ")}
                              </span>
                            )}
                            <ExternalLink className="h-2.5 w-2.5 text-gray-600 group-hover:text-blue-400" />
                          </a>
                        ) : (
                          <span
                            key={filename}
                            className="inline-flex items-center gap-1.5 text-[11px] bg-gray-800/50 text-gray-400 rounded-lg px-2.5 py-1.5 border border-gray-700/40"
                          >
                            <FileText className="h-3 w-3 text-gray-500 flex-shrink-0" />
                            <span className="font-medium truncate">{truncatedName}</span>
                            {pages.length > 0 && (
                              <span className="text-gray-600 text-[10px]">
                                p.{pages.join(", ")}
                              </span>
                            )}
                          </span>
                        );
                      })}
                    </div>

                    {/* Expandable citation details */}
                    <CitationPanel citations={msg.citations} />
                  </div>
                )}
              </div>
            </div>
          )
        )}

        {/* Typing indicator */}
        {isPending && (
          <div className="flex items-start gap-2.5">
            <div className="flex-shrink-0 w-8 h-8 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-xl flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Bot className="h-4 w-4 text-white" />
            </div>
            <div className="bg-gray-800/40 border border-gray-700/40 rounded-2xl rounded-tl-md px-5 py-4">
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-1">
                  <span
                    className="w-2 h-2 bg-blue-400 rounded-full animate-bounce"
                    style={{ animationDelay: "-0.3s" }}
                  />
                  <span
                    className="w-2 h-2 bg-blue-400 rounded-full animate-bounce"
                    style={{ animationDelay: "-0.15s" }}
                  />
                  <span className="w-2 h-2 bg-blue-400 rounded-full animate-bounce" />
                </div>
                <span className="text-xs text-gray-500 ml-1">Searching & synthesising…</span>
              </div>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* ── Input ── */}
      <div className="flex-shrink-0 border-t border-gray-800 bg-gray-900/80 backdrop-blur-sm px-5 py-4">
        <form onSubmit={handleSubmit} className="flex items-end gap-3">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about your documents… (Enter to send, Shift+Enter for new line)"
            rows={1}
            disabled={isPending}
            className="flex-1 resize-none text-sm bg-gray-800/50 border border-gray-700/50 rounded-xl px-4 py-3 focus:ring-2 focus:ring-blue-500/40 focus:border-blue-500/50 outline-none disabled:opacity-50 overflow-y-auto leading-relaxed text-gray-100 placeholder:text-gray-500 transition-all"
            style={{ minHeight: "46px", maxHeight: "128px" }}
          />
          <button
            type="submit"
            disabled={isPending || !input.trim()}
            className="flex-shrink-0 w-11 h-11 bg-gradient-to-r from-blue-500 to-indigo-600 text-white rounded-xl hover:from-blue-600 hover:to-indigo-700 disabled:opacity-40 disabled:cursor-not-allowed flex items-center justify-center transition-all shadow-lg shadow-blue-500/20 disabled:shadow-none"
          >
            {isPending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </form>
        <p className="text-[10px] text-gray-600 mt-2 text-center tracking-wide">
          BGE similarity search · Re-Ranker · Gemma 4 synthesis
        </p>
      </div>
    </div>
  );
}
