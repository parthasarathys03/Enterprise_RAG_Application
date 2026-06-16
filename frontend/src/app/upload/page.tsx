"use client";

import { useState, useCallback } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { FileDropzone } from "@/components/upload/FileDropzone";
import { UploadProgress } from "@/components/upload/UploadProgress";
import { apiClient } from "@/lib/api-client";

interface ActiveUpload {
  id: string;
  file: File;
  jobId: string | null;
  error: string | null;
}

export default function UploadPage() {
  const [uploads, setUploads] = useState<ActiveUpload[]>([]);
  const qc = useQueryClient();

  const handleFiles = useCallback(async (files: File[]) => {
    const newUploads: ActiveUpload[] = files.map((f) => ({
      id: crypto.randomUUID(),
      file: f,
      jobId: null,
      error: null,
    }));
    setUploads((prev) => [...newUploads, ...prev]);

    for (const upload of newUploads) {
      try {
        const response = await apiClient.uploadDocument(upload.file);
        setUploads((prev) =>
          prev.map((u) =>
            u.id === upload.id ? { ...u, jobId: response.job_id } : u
          )
        );
      } catch (err) {
        setUploads((prev) =>
          prev.map((u) =>
            u.id === upload.id
              ? { ...u, error: err instanceof Error ? err.message : "Upload failed" }
              : u
          )
        );
      }
    }
  }, []);

  const handleComplete = useCallback(() => {
    qc.invalidateQueries({ queryKey: ["documents"] });
  }, [qc]);

  return (
    <div className="max-w-2xl mx-auto space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-gray-900">Upload Documents</h1>
        <p className="text-sm text-gray-500 mt-1">
          Upload PDFs for ingestion. The AI router will classify each document and
          store it in the appropriate knowledge store.
        </p>
      </div>

      <FileDropzone onFiles={handleFiles} />

      {uploads.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-sm font-medium text-gray-700">
            Processing ({uploads.length} file{uploads.length !== 1 ? "s" : ""})
          </h2>
          {uploads.map((u) => (
            <div key={u.id}>
              {u.error ? (
                <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-sm text-red-600">
                  <span className="font-medium">{u.file.name}</span>: {u.error}
                </div>
              ) : u.jobId ? (
                <UploadProgress
                  jobId={u.jobId}
                  filename={u.file.name}
                  fileSize={u.file.size}
                  onComplete={handleComplete}
                />
              ) : (
                <div className="bg-gray-50 border border-gray-200 rounded-xl p-4 text-sm text-gray-500">
                  Uploading {u.file.name}…
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
