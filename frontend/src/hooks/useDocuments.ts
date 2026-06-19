"use client";

import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/lib/api-client";

export function useDocuments(params?: {
  page?: number;
  limit?: number;
  status?: string;
  document_type?: string;
}) {
  return useQuery({
    queryKey: ["documents", params],
    queryFn: () => apiClient.listDocuments(params),
  });
}

export function usePipelines(params?: { page?: number; limit?: number }) {
  return useQuery({
    queryKey: ["pipelines", params],
    queryFn: () => apiClient.listPipelines(params),
  });
}

export function usePipeline(runId: string | null) {
  return useQuery({
    queryKey: ["pipeline", runId],
    queryFn: () => apiClient.getPipeline(runId!),
    enabled: !!runId,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "running" ? 3000 : false;
    },
  });
}

export function useDocument(id: string | null) {
  return useQuery({
    queryKey: ["document", id],
    queryFn: () => apiClient.getDocument(id!),
    enabled: !!id,
  });
}

export function usePageStats(id: string | null) {
  return useQuery({
    queryKey: ["page-stats", id],
    queryFn: () => apiClient.getPageStats(id!),
    enabled: !!id,
  });
}

export function useDeleteDocument() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => apiClient.deleteDocument(id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["documents"] });
    },
  });
}

export function useReprocessDocument(options?: {
  onSuccess?: (data: { document_id: string; job_id: string; pipeline_run_id: string; status: string }) => void;
}) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => apiClient.reprocessDocument(id),
    onSuccess: (data) => {
      qc.invalidateQueries({ queryKey: ["documents"] });
      options?.onSuccess?.(data);
    },
  });
}

export function useDeletePipeline() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (runId: string) => apiClient.deletePipeline(runId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["pipelines"] });
      qc.invalidateQueries({ queryKey: ["documents"] });
    },
  });
}

export function useRenamePipeline() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ runId, name }: { runId: string; name: string }) =>
      apiClient.renamePipeline(runId, name),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["pipelines"] });
    },
  });
}

export function useClearAllPipelines() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => apiClient.clearAllPipelines(),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["pipelines"] });
      qc.invalidateQueries({ queryKey: ["documents"] });
    },
  });
}
