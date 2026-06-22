"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  Send,
  Loader2,
  Bot,
  User,
  FileText,
  Trash2,
  MessageSquare,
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

const STORE_COLORS: Record<string, string> = {
  vector: "bg-blue-100 dark:bg-blue-950 text-blue-700 dark:text-blue-300",
  clause: "bg-purple-100 dark:bg-purple-950 text-purple-700 dark:text-purple-300",
  research: "bg-orange-100 dark:bg-orange-950 text-orange-700 dark:text-orange-300",
  table: "bg-green-100 dark:bg-green-950 text-green-700 dark:text-green-300",
};

const SUGGESTED = [
  "What is the data retention policy?",
  "Summarise all NDA termination clauses",
  "What are the key financial metrics?",
  "What are the most significant research findings?",
];

// ── Helper — group citations by filename, collect sorted page numbers ──────────

function groupSources(
  citations: CitationItem[]
): { filename: string; pages: number[]; pdfUrl: string | null }[] {
  const pages = new Map<string, Set<number>>();
  const urls = new Map<string, string>();
  citations.forEach((c) => {
    if (!pages.has(c.filename)) pages.set(c.filename, new Set());
    if (c.page_number != null) pages.get(c.filename)!.add(c.page_number);
    // first citation with a signed PDF url wins (page anchor already baked in)
    if (c.pdf_url && !urls.has(c.filename)) urls.set(c.filename, c.pdf_url);
  });
  return Array.from(pages.entries()).map(([filename, pageSet]) => ({
    filename,
    pages: Array.from(pageSet).sort((a, b) => a - b),
    pdfUrl: urls.get(filename) ?? null,
  }));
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
    <div className="h-full flex flex-col bg-white dark:bg-gray-900 rounded-xl border border-gray-200 dark:border-gray-800 shadow-sm overflow-hidden">
      {/* ── Header ── */}
      <div className="flex-shrink-0 border-b border-gray-200 dark:border-gray-800 px-4 py-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <MessageSquare className="h-4 w-4 text-blue-600 dark:text-blue-300" />
          <span className="text-sm font-semibold text-gray-900 dark:text-gray-100">
            Document Chat
          </span>
          {turnCount > 0 && (
            <span className="text-xs text-gray-400 dark:text-gray-500">
              {turnCount} turn{turnCount !== 1 ? "s" : ""}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 flex-wrap justify-end">
          <div className="flex items-center gap-1">
            {DOC_TYPES.map(({ value, label }) => (
              <button
                key={value}
                type="button"
                onClick={() => toggleType(value)}
                className={cn(
                  "px-2 py-0.5 text-xs font-medium rounded-full border transition-colors",
                  selectedTypes.includes(value)
                    ? DOC_TYPE_COLORS[value] + " border-current"
                    : "bg-white dark:bg-gray-900 text-gray-400 dark:text-gray-500 border-gray-200 dark:border-gray-800 hover:border-gray-400 hover:text-gray-600"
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
              className="flex items-center gap-1 text-xs text-gray-400 dark:text-gray-500 hover:text-red-500 transition-colors ml-1"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </div>
      </div>

      {/* ── Messages ── */}
      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-4">
        {/* Empty state */}
        {messages.length === 0 && !isPending && (
          <div className="h-full flex flex-col items-center justify-center text-center py-8">
            <div className="w-12 h-12 bg-blue-100 dark:bg-blue-950 rounded-full flex items-center justify-center mb-3">
              <Bot className="h-6 w-6 text-blue-600 dark:text-blue-300" />
            </div>
            <p className="text-sm font-medium text-gray-800 dark:text-gray-200 mb-1">
              Ask about your documents
            </p>
            <p className="text-xs text-gray-500 dark:text-gray-400 max-w-xs mb-6">
              I search all uploaded documents using BGE embeddings and Gemma 4
              to synthesise accurate answers with citations.
            </p>
            <div className="flex flex-wrap justify-center gap-2 max-w-sm">
              {SUGGESTED.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => send(q)}
                  className="px-3 py-1.5 text-xs text-blue-700 dark:text-blue-300 bg-blue-50 dark:bg-blue-950 border border-blue-200 dark:border-blue-900 rounded-lg hover:bg-blue-100 dark:hover:bg-blue-900 transition-colors text-left"
                >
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
            <div key={msgIdx} className="flex items-end justify-end gap-2">
              <div className="max-w-[72%] bg-blue-600 text-white text-sm px-4 py-2.5 rounded-2xl rounded-br-sm whitespace-pre-wrap leading-relaxed">
                {msg.content}
              </div>
              <div className="flex-shrink-0 w-7 h-7 bg-gray-200 dark:bg-gray-700 rounded-full flex items-center justify-center">
                <User className="h-3.5 w-3.5 text-gray-600 dark:text-gray-300" />
              </div>
            </div>
          ) : (
            /* Assistant bubble */
            <div key={msgIdx} className="flex items-end gap-2">
              <div className="flex-shrink-0 w-7 h-7 bg-blue-600 rounded-full flex items-center justify-center mb-1">
                <Bot className="h-3.5 w-3.5 text-white" />
              </div>

              <div className="max-w-[75%] bg-gray-50 dark:bg-gray-800/50 border border-gray-200 dark:border-gray-800 rounded-2xl rounded-bl-sm overflow-hidden">
                {/* Answer */}
                <div className="px-4 py-3">
                  <p
                    className={cn(
                      "text-sm leading-relaxed whitespace-pre-wrap",
                      msg.isError ? "text-red-600 dark:text-red-300" : "text-gray-800 dark:text-gray-200"
                    )}
                  >
                    {msg.content}
                  </p>
                  {msg.notes && (
                    <p
                      className={cn(
                        "mt-2 text-xs italic",
                        msg.isError ? "text-red-400" : "text-gray-400"
                      )}
                    >
                      {msg.notes}
                    </p>
                  )}
                </div>

                {/* Stats + sources */}
                {!msg.isError && (
                  <div className="px-4 py-2 bg-white dark:bg-gray-900 border-t border-gray-100 dark:border-gray-800 space-y-1.5 text-xs">
                    {/* Confidence / time / store pills */}
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={cn(
                          "px-1.5 py-0.5 rounded-full font-medium",
                          msg.confidence >= 0.7
                            ? "bg-green-100 dark:bg-green-950 text-green-700 dark:text-green-300"
                            : msg.confidence >= 0.4
                              ? "bg-yellow-100 dark:bg-yellow-950 text-yellow-700 dark:text-yellow-300"
                              : "bg-gray-100 dark:bg-gray-800 text-gray-500 dark:text-gray-400"
                        )}
                      >
                        {Math.round(msg.confidence * 100)}%
                      </span>
                      <span className="text-gray-400 dark:text-gray-500">{msg.processingTime}s</span>
                      {msg.storesSearched.map((s) => (
                        <span
                          key={s}
                          className={cn(
                            "px-1.5 py-0.5 rounded font-medium",
                            STORE_COLORS[s] ?? "bg-gray-100 dark:bg-gray-800 text-gray-500 dark:text-gray-400"
                          )}
                        >
                          {s}
                        </span>
                      ))}
                    </div>

                    {/* Source documents — grouped by filename with page numbers */}
                    {msg.citations.length > 0 && (
                      <div className="flex items-start gap-1.5 flex-wrap">
                        <FileText className="h-3 w-3 text-gray-400 dark:text-gray-500 flex-shrink-0 mt-0.5" />
                        {groupSources(msg.citations).map(({ filename, pages, pdfUrl }) => {
                          const label = (
                            <>
                              {filename}
                              {pages.length > 0 && (
                                <span className="text-gray-400 dark:text-gray-500 font-normal">
                                  {" · "}p.{pages.join(", ")}
                                </span>
                              )}
                            </>
                          );
                          return pdfUrl ? (
                            <a
                              key={filename}
                              href={pdfUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              title="Open source PDF at the cited page"
                              className="bg-gray-100 dark:bg-gray-800 text-blue-700 dark:text-blue-400 hover:underline rounded px-2 py-0.5 font-medium"
                            >
                              {label} ↗
                            </a>
                          ) : (
                            <span
                              key={filename}
                              className="bg-gray-100 dark:bg-gray-800 text-gray-700 dark:text-gray-300 rounded px-2 py-0.5 font-medium"
                            >
                              {label}
                            </span>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )
        )}

        {/* Typing indicator */}
        {isPending && (
          <div className="flex items-end gap-2">
            <div className="flex-shrink-0 w-7 h-7 bg-blue-600 rounded-full flex items-center justify-center mb-1">
              <Bot className="h-3.5 w-3.5 text-white" />
            </div>
            <div className="bg-gray-50 dark:bg-gray-800/50 border border-gray-200 dark:border-gray-800 rounded-2xl rounded-bl-sm px-4 py-3">
              <div className="flex items-center gap-1.5">
                <span
                  className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"
                  style={{ animationDelay: "-0.3s" }}
                />
                <span
                  className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"
                  style={{ animationDelay: "-0.15s" }}
                />
                <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" />
              </div>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* ── Input ── */}
      <div className="flex-shrink-0 border-t border-gray-200 dark:border-gray-800 bg-white dark:bg-gray-900 px-4 py-3">
        <form onSubmit={handleSubmit} className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about your documents… (Enter to send, Shift+Enter for new line)"
            rows={1}
            disabled={isPending}
            className="flex-1 resize-none text-sm border border-gray-300 dark:border-gray-700 rounded-xl px-4 py-2.5 focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50 overflow-y-auto leading-relaxed"
            style={{ minHeight: "42px", maxHeight: "128px" }}
          />
          <button
            type="submit"
            disabled={isPending || !input.trim()}
            className="flex-shrink-0 w-10 h-10 bg-blue-600 text-white rounded-xl hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center transition-colors"
          >
            {isPending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </form>
        <p className="text-xs text-gray-400 dark:text-gray-500 mt-1.5 text-center">
          BGE similarity search · Re-Ranker · Gemma 4 synthesis
        </p>
      </div>
    </div>
  );
}
