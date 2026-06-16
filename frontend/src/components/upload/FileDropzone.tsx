"use client";

import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { Upload, FileText, AlertCircle } from "lucide-react";
import { cn, formatBytes } from "@/lib/utils";

interface Props {
  onFiles: (files: File[]) => void;
  disabled?: boolean;
  maxSizeMB?: number;
}

export function FileDropzone({ onFiles, disabled, maxSizeMB = 100 }: Props) {
  const onDrop = useCallback(
    (accepted: File[]) => {
      if (accepted.length > 0) onFiles(accepted);
    },
    [onFiles]
  );

  const { getRootProps, getInputProps, isDragActive, fileRejections } = useDropzone({
    onDrop,
    accept: { "application/pdf": [".pdf"] },
    maxSize: maxSizeMB * 1024 * 1024,
    disabled,
    multiple: true,
  });

  return (
    <div className="space-y-2">
      <div
        {...getRootProps()}
        className={cn(
          "border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition-colors",
          isDragActive
            ? "border-blue-400 bg-blue-50"
            : "border-gray-300 hover:border-blue-400 hover:bg-gray-50",
          disabled && "opacity-50 cursor-not-allowed pointer-events-none"
        )}
      >
        <input {...getInputProps()} />
        <div className="flex flex-col items-center gap-3">
          {isDragActive ? (
            <FileText className="h-12 w-12 text-blue-500" />
          ) : (
            <Upload className="h-12 w-12 text-gray-400" />
          )}
          <div>
            <p className="text-base font-medium text-gray-700">
              {isDragActive ? "Drop files here" : "Drag & drop PDF files here"}
            </p>
            <p className="text-sm text-gray-500 mt-1">
              or <span className="text-blue-600 underline">browse</span> to select files
            </p>
          </div>
          <p className="text-xs text-gray-400">
            PDF only · Max {maxSizeMB}MB per file · Multiple files supported
          </p>
        </div>
      </div>

      {fileRejections.length > 0 && (
        <div className="flex items-start gap-2 text-sm text-red-600 bg-red-50 rounded-lg p-3">
          <AlertCircle className="h-4 w-4 mt-0.5 flex-shrink-0" />
          <div>
            {fileRejections.map(({ file, errors }) => (
              <p key={file.name}>
                <span className="font-medium">{file.name}</span>{" "}
                ({formatBytes(file.size)}): {errors.map((e) => e.message).join(", ")}
              </p>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
