"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  Send,
  Loader2,
  Bot,
  User,
  FileText,
  ChevronDown,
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
  vector: "bg-blue-100 text-blue-700",
  clause: "bg-purple-100 text-purple-700",
  research: "bg-orange-100 text-orange-700",
  table: "bg-green-100 text-green-700",
};

const RISK_COLORS: Record<string, string> = {
  high: "bg-red-100 text-red-700",
  medium: "bg-yellow-100 text-yellow-700",
  low: "bg-green-100 text-green-700",
};

const SUGGESTED = [
  "What is the data retention policy?",
  "Summarise all NDA termination clauses",
  "What are the key financial metrics?",
  "What are the most significant research findings?",
];

// ── Component ─────────────────────────────────────────────────────────────────

export default function QueryPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [selectedTypes, setSelectedTypes] = useState<DocumentType[]>([]);
  const [expandedCitations, setExpandedCitations] = useState<Set<string>>(
    new Set()
  );
  const [openPanels, setOpenPanels] = useState<Set<number>>(new Set());

  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Scroll to bottom whenever messages or pending state changes
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Auto-resize textarea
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

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    send(input);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send(input);
    }
  };

  const toggleType = (type: DocumentType) =>
    setSelectedTypes((prev) =>
      prev.includes(type) ? prev.filter((t) => t !== type) : [...prev, type]
    );

  const toggleCitationText = (msgIdx: number, citIdx: number) => {
    const key = `${msgIdx}-${citIdx}`;
    setExpandedCitations((prev) => {
      const next = new Set(prev);
      next.has(key) ? next.delete(key) : next.add(key);
      return next;
    });
  };

  const togglePanel = (msgIdx: number) =>
    setOpenPanels((prev) => {
      const next = new Set(prev);
      next.has(msgIdx) ? next.delete(msgIdx) : next.add(msgIdx);
      return next;
    });

  const clearChat = () => {
    setMessages([]);
    setExpandedCitations(new Set());
    setOpenPanels(new Set());
  };

  const turnCount = Math.ceil(messages.length / 2);

  return (
    <div className="h-full flex flex-col bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
      {/* ── Header ── */}
      <div className="flex-shrink-0 border-b border-gray-200 px-4 py-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <MessageSquare className="h-4 w-4 text-blue-600" />
          <span className="text-sm font-semibold text-gray-900">
            Document Chat
          </span>
          {turnCount > 0 && (
            <span className="text-xs text-gray-400">
              {turnCount} turn{turnCount !== 1 ? "s" : ""}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 flex-wrap justify-end">
          {/* Type filter chips */}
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
                    : "bg-white text-gray-400 border-gray-200 hover:border-gray-400 hover:text-gray-600"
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
              className="flex items-center gap-1 text-xs text-gray-400 hover:text-red-500 transition-colors ml-1"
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
            <div className="w-12 h-12 bg-blue-100 rounded-full flex items-center justify-center mb-3">
              <Bot className="h-6 w-6 text-blue-600" />
            </div>
            <p className="text-sm font-medium text-gray-800 mb-1">
              Ask about your documents
            </p>
            <p className="text-xs text-gray-500 max-w-xs mb-6">
              I search all uploaded documents using BGE embeddings and Gemma 4
              to synthesise accurate answers with citations.
            </p>
            <div className="flex flex-wrap justify-center gap-2 max-w-sm">
              {SUGGESTED.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => send(q)}
                  className="px-3 py-1.5 text-xs text-blue-700 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 transition-colors text-left"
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
              <div className="flex-shrink-0 w-7 h-7 bg-gray-200 rounded-full flex items-center justify-center">
                <User className="h-3.5 w-3.5 text-gray-600" />
              </div>
            </div>
          ) : (
            /* Assistant bubble */
            <div key={msgIdx} className="flex items-end gap-2">
              <div className="flex-shrink-0 w-7 h-7 bg-blue-600 rounded-full flex items-center justify-center mb-1">
                <Bot className="h-3.5 w-3.5 text-white" />
              </div>

              <div className="max-w-[75%] bg-gray-50 border border-gray-200 rounded-2xl rounded-bl-sm overflow-hidden">
                {/* Answer */}
                <div className="px-4 py-3">
                  <p
                    className={cn(
                      "text-sm leading-relaxed whitespace-pre-wrap",
                      msg.isError ? "text-red-600" : "text-gray-800"
                    )}
                  >
                    {msg.content}
                  </p>
                  {msg.notes && !msg.isError && (
                    <p className="mt-2 text-xs text-gray-400 italic">
                      {msg.notes}
                    </p>
                  )}
                </div>

                {/* Stats + citations toggle */}
                {!msg.isError && (
                  <div className="px-4 py-2 bg-white border-t border-gray-100 flex items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={cn(
                          "px-1.5 py-0.5 rounded-full font-medium",
                          msg.confidence >= 0.7
                            ? "bg-green-100 text-green-700"
                            : msg.confidence >= 0.4
                            ? "bg-yellow-100 text-yellow-700"
                            : "bg-gray-100 text-gray-500"
                        )}
                      >
                        {Math.round(msg.confidence * 100)}%
                      </span>
                      <span className="text-gray-400">{msg.processingTime}s</span>
                      {msg.storesSearched.map((s) => (
                        <span
                          key={s}
                          className={cn(
                            "px-1.5 py-0.5 rounded font-medium",
                            STORE_COLORS[s] ?? "bg-gray-100 text-gray-500"
                          )}
                        >
                          {s}
                        </span>
                      ))}
                    </div>

                    {msg.citations.length > 0 && (
                      <button
                        type="button"
                        onClick={() => togglePanel(msgIdx)}
                        className="flex items-center gap-1 text-gray-500 hover:text-gray-700 flex-shrink-0 transition-colors"
                      >
                        <FileText className="h-3 w-3" />
                        {msg.citations.length} source
                        {msg.citations.length !== 1 ? "s" : ""}
                        <ChevronDown
                          className={cn(
                            "h-3 w-3 transition-transform",
                            openPanels.has(msgIdx) && "rotate-180"
                          )}
                        />
                      </button>
                    )}
                  </div>
                )}

                {/* Citations panel */}
                {openPanels.has(msgIdx) && msg.citations.length > 0 && (
                  <div className="border-t border-gray-100 divide-y divide-gray-100">
                    {msg.citations.map((c, citIdx) => {
                      const key = `${msgIdx}-${citIdx}`;
                      const expanded = expandedCitations.has(key);
                      return (
                        <div key={citIdx} className="px-4 py-2.5">
                          <button
                            type="button"
                            className="w-full flex items-start gap-2 text-left"
                            onClick={() => toggleCitationText(msgIdx, citIdx)}
                          >
                            <span className="flex-shrink-0 w-5 h-5 bg-gray-100 text-gray-500 text-xs font-bold rounded-full flex items-center justify-center mt-0.5">
                              {citIdx + 1}
                            </span>
                            <div className="flex-1 min-w-0">
                              <div className="flex flex-wrap items-center gap-1 mb-0.5">
                                <span className="text-xs font-medium text-gray-700 truncate max-w-[140px]">
                                  {c.filename}
                                </span>
                                {c.page_number != null && (
                                  <span className="text-xs text-gray-400">
                                    p.{c.page_number}
                                  </span>
                                )}
                                <span
                                  className={cn(
                                    "text-xs px-1 py-0.5 rounded font-medium",
                                    STORE_COLORS[c.store_type] ??
                                      "bg-gray-100 text-gray-500"
                                  )}
                                >
                                  {c.store_type}
                                </span>
                                {c.clause_type && (
                                  <span className="text-xs px-1 py-0.5 rounded bg-purple-100 text-purple-700">
                                    {c.clause_type}
                                  </span>
                                )}
                                {c.risk_level && (
                                  <span
                                    className={cn(
                                      "text-xs px-1 py-0.5 rounded font-medium",
                                      RISK_COLORS[c.risk_level] ??
                                        "bg-gray-100 text-gray-500"
                                    )}
                                  >
                                    {c.risk_level} risk
                                  </span>
                                )}
                                <span className="ml-auto text-xs text-gray-400 flex-shrink-0">
                                  {Math.round(c.relevance_score * 100)}%
                                </span>
                              </div>
                              <p className="text-xs text-gray-600 leading-relaxed">
                                {expanded
                                  ? c.chunk_text
                                  : c.chunk_text.slice(0, 180) +
                                    (c.chunk_text.length > 180 ? "…" : "")}
                              </p>
                              {expanded && c.table_markdown && (
                                <pre className="mt-1.5 text-xs bg-white border border-gray-200 rounded p-2 overflow-x-auto whitespace-pre">
                                  {c.table_markdown}
                                </pre>
                              )}
                            </div>
                            <ChevronDown
                              className={cn(
                                "h-3.5 w-3.5 text-gray-400 flex-shrink-0 mt-0.5 transition-transform",
                                expanded && "rotate-180"
                              )}
                            />
                          </button>
                        </div>
                      );
                    })}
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
            <div className="bg-gray-50 border border-gray-200 rounded-2xl rounded-bl-sm px-4 py-3">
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
      <div className="flex-shrink-0 border-t border-gray-200 bg-white px-4 py-3">
        <form onSubmit={handleSubmit} className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about your documents… (Enter to send, Shift+Enter for new line)"
            rows={1}
            disabled={isPending}
            className="flex-1 resize-none text-sm border border-gray-300 rounded-xl px-4 py-2.5 focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none disabled:opacity-50 overflow-y-auto leading-relaxed"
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
        <p className="text-xs text-gray-400 mt-1.5 text-center">
          BGE similarity search · Re-Ranker · Gemma 4 synthesis
        </p>
      </div>
    </div>
  );
}
