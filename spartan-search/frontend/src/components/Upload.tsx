import { useId, useState } from "react";

import type { JobInfo } from "../api/client";
import { UploadIcon } from "./Icons";

export function UploadDropzone({
  onFile,
  disabled,
  maxMb = 1024,
  maxMinutes = 10,
}: {
  onFile: (file: File) => void;
  disabled?: boolean;
  maxMb?: number;
  maxMinutes?: number;
}) {
  const [over, setOver] = useState(false);
  const id = useId();
  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const file = e.dataTransfer.files?.[0];
        if (file && !disabled) onFile(file);
      }}
      className={`card-lg relative transition-colors duration-200 ease-out ${over ? "bg-accent-tint" : ""}`}
    >
      <div
        className={`m-[14px] flex flex-col items-center gap-3 rounded-[20px] border-2 border-dashed px-6 py-14 text-center transition-colors duration-200 ${
          over ? "border-accent" : "border-track"
        }`}
      >
        <span className="grid h-14 w-14 place-items-center rounded-full bg-accent-tint text-accent" aria-hidden>
          <UploadIcon size={26} />
        </span>
        <p className="text-[21px] font-semibold tracking-[-0.015em]">Drop a video here</p>
        <p className="meta">
          MP4, MOV or WebM · up to {maxMb >= 1024 ? `${maxMb / 1024} GB` : `${maxMb} MB`} · up to {maxMinutes} minutes
        </p>
        <input
          id={id}
          type="file"
          accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
          className="peer sr-only"
          disabled={disabled}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onFile(file);
            e.target.value = "";
          }}
        />
        <label
          htmlFor={id}
          className={`btn-primary mt-1 cursor-pointer peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent ${disabled ? "pointer-events-none opacity-50" : ""}`}
        >
          Choose a file
        </label>
      </div>
    </div>
  );
}

export function JobProgress({ job, title }: { job: JobInfo; title: string }) {
  const failed = job.status === "failed";
  const finished = job.status === "indexed";
  const label = failed ? "Could not process" : finished ? "Ready to search" : job.status === "queued" || job.status === "uploaded" ? "Waiting to process" : "Processing video";
  const pct = Math.round(Math.min(Math.max(job.progress, 0), 1) * 100);
  return (
    <div className="card p-4" role="status">
      <p className="truncate text-[15px] font-semibold" title={title}>{title}</p>
      <p className="meta mt-1">{label}{!failed && !finished ? ` · ${pct}%` : ""}</p>
      {!failed && !finished && (
        <div className="mt-3 h-1.5 w-full overflow-hidden rounded-pill bg-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label={`${title} processing progress`}>
          <div className="h-full rounded-pill bg-accent transition-[width] duration-300 ease-out" style={{ width: `${pct}%` }} />
        </div>
      )}
      {failed && <p className="mt-2 text-[13px] text-text-secondary">{job.error ?? "Please try another file."}</p>}
    </div>
  );
}
