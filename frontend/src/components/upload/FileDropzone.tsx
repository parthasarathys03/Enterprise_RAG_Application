"use client";

import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { Upload } from "lucide-react";
import { cn } from "@/lib/utils";

interface Props {
  onFiles: (files: File[]) => void;
  disabled?: boolean;
  maxSizeMB?: number;
}

/**
 * Compact drag-and-drop target matching the "Manage RAG Pipelines" design.
 * Accepts all formats; the page stages files and uploads them on submit.
 */
export function FileDropzone({ onFiles, disabled, maxSizeMB = 100 }: Props) {
  const onDrop = useCallback(
    (accepted: File[]) => {
      if (accepted.length > 0) onFiles(accepted);
    },
    [onFiles]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    maxSize: maxSizeMB * 1024 * 1024,
    disabled,
    multiple: true,
  });

  return (
    <div
      {...getRootProps()}
      className={cn(
        "border-2 border-dashed rounded-xl px-6 py-10 text-center cursor-pointer transition-colors",
        isDragActive
          ? "border-blue-400 bg-blue-50 dark:bg-blue-950"
          : "border-gray-300 dark:border-gray-700 bg-gray-50 dark:bg-gray-800/50 hover:border-blue-400 hover:bg-gray-100 dark:hover:bg-gray-700",
        disabled && "opacity-50 cursor-not-allowed pointer-events-none"
      )}
    >
      <input {...getInputProps()} />
      <div className="flex flex-col items-center gap-2">
        <Upload className="h-7 w-7 text-gray-400 dark:text-gray-500" />
        <p className="text-base font-semibold text-gray-700 dark:text-gray-300">
          {isDragActive
            ? "Drop files here"
            : "Drag & drop files, or click to browse"}
        </p>
        <p className="text-sm text-gray-400 dark:text-gray-500">
          Multiple files supported — all formats accepted
        </p>
      </div>
    </div>
  );
}
