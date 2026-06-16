"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { apiClient } from "@/lib/api-client";
import type { DocumentType } from "@/lib/types";

type StoreTab = "vector" | "table" | "clause" | "research";

interface Props {
  documentId: string;
  documentType: DocumentType | null;
  vectorChunks: number;
  tableCount: number;
  clauseCount: number;
  researchChunks: number;
}

export function ChunkViewer({
  documentId,
  documentType,
  vectorChunks,
  tableCount,
  clauseCount,
  researchChunks,
}: Props) {
  const tabs = [
    { id: "vector" as StoreTab, label: "Vector Chunks", count: vectorChunks },
    { id: "table" as StoreTab, label: "Tables", count: tableCount },
    { id: "clause" as StoreTab, label: "Clauses", count: clauseCount },
    { id: "research" as StoreTab, label: "Research", count: researchChunks },
  ].filter((t) => t.count > 0);

  const [activeTab, setActiveTab] = useState<StoreTab>(tabs[0]?.id ?? "vector");
  const [page, setPage] = useState(1);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());

  const { data, isLoading } = useQuery({
    queryKey: ["chunks", documentId, activeTab, page],
    queryFn: () =>
      fetch(
        `${process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}/api/v1/documents/${documentId}/chunks?store=${activeTab}&page=${page}&limit=20`
      ).then((r) => r.json()),
    enabled: tabs.length > 0,
  });

  if (tabs.length === 0) {
    return (
      <div className="text-sm text-gray-400 py-6 text-center">
        No chunks stored yet.
      </div>
    );
  }

  const toggleExpand = (idx: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      next.has(idx) ? next.delete(idx) : next.add(idx);
      return next;
    });
  };

  return (
    <div className="space-y-4">
      {/* Tabs */}
      <div className="flex gap-1 border-b border-gray-200">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            onClick={() => { setActiveTab(tab.id); setPage(1); setExpanded(new Set()); }}
            className={cn(
              "px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors",
              activeTab === tab.id
                ? "border-blue-500 text-blue-600"
                : "border-transparent text-gray-500 hover:text-gray-700"
            )}
          >
            {tab.label}
            <span className="ml-2 text-xs bg-gray-100 text-gray-500 px-1.5 py-0.5 rounded-full">
              {tab.count}
            </span>
          </button>
        ))}
      </div>

      {/* Chunk list */}
      {isLoading ? (
        <div className="flex justify-center py-8">
          <Loader2 className="h-5 w-5 animate-spin text-gray-400" />
        </div>
      ) : (
        <div className="space-y-2">
          {(data?.items ?? []).map((chunk: any, idx: number) => {
            const isOpen = expanded.has(idx);
            const text = chunk.chunk_text || chunk.clause_text || chunk.raw_text || "";
            const preview = text.slice(0, 160) + (text.length > 160 ? "…" : "");
            return (
              <div
                key={chunk.id}
                className="border border-gray-200 rounded-lg overflow-hidden"
              >
                <button
                  onClick={() => toggleExpand(idx)}
                  className="w-full flex items-start gap-3 px-4 py-3 text-left hover:bg-gray-50 transition-colors"
                >
                  {isOpen ? (
                    <ChevronDown className="h-4 w-4 text-gray-400 mt-0.5 flex-shrink-0" />
                  ) : (
                    <ChevronRight className="h-4 w-4 text-gray-400 mt-0.5 flex-shrink-0" />
                  )}
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-mono text-gray-400">
                        #{chunk.chunk_index ?? chunk.clause_index ?? chunk.table_index ?? idx}
                      </span>
                      {chunk.page_number && (
                        <span className="text-xs text-gray-400">p.{chunk.page_number}</span>
                      )}
                      {chunk.section_title && (
                        <span className="text-xs text-blue-600 truncate max-w-xs">
                          {chunk.section_title}
                        </span>
                      )}
                      {chunk.clause_type && (
                        <span className="text-xs bg-purple-100 text-purple-700 px-1.5 py-0.5 rounded">
                          {chunk.clause_type}
                        </span>
                      )}
                      {chunk.risk_level && (
                        <span className={cn(
                          "text-xs px-1.5 py-0.5 rounded",
                          chunk.risk_level === "high" ? "bg-red-100 text-red-700" :
                          chunk.risk_level === "medium" ? "bg-yellow-100 text-yellow-700" :
                          "bg-green-100 text-green-700"
                        )}>
                          {chunk.risk_level} risk
                        </span>
                      )}
                    </div>
                    <p className="text-sm text-gray-700">{isOpen ? text : preview}</p>
                  </div>
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
