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

export function useDocument(id: string | null) {
  return useQuery({
    queryKey: ["document", id],
    queryFn: () => apiClient.getDocument(id!),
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
