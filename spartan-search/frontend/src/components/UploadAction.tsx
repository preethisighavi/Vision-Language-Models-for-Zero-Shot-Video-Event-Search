import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { api, ApiError } from "../api/client";

export interface TrackedUpload {
  jobId: string;
  videoId: string;
  title: string;
}

const STORAGE_KEY = "spartan.jobs.v2";

export function trackedUploads(): TrackedUpload[] {
  try {
    const value = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

export function clearTrackedUploads() {
  try {
    sessionStorage.removeItem(STORAGE_KEY);
    window.dispatchEvent(new Event("spartan:uploads"));
  } catch {}
}

export function removeTrackedUpload(jobId: string) {
  try {
    const current = trackedUploads();
    const filtered = current.filter((j) => j.jobId !== jobId);
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(filtered));
    window.dispatchEvent(new Event("spartan:uploads"));
  } catch {}
}

export function UploadAction({ stay = true, model }: { stay?: boolean; model?: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();
  const client = useQueryClient();

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setBusy(true);
    setError(null);
    let added = 0;
    const failures: string[] = [];
    for (const file of Array.from(files)) {
      try {
        const result = await api.upload(file, undefined, undefined, model);
        const next = [{ jobId: result.job_id, videoId: result.video_id, title: file.name }, ...trackedUploads()].slice(0, 50);
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        window.dispatchEvent(new Event("spartan:uploads"));
        added += 1;
      } catch (cause) {
        const message = cause instanceof ApiError ? cause.message : "Upload failed. Try again.";
        failures.push(`${file.name}: ${message}`);
      }
    }
    await Promise.all([
      client.invalidateQueries({ queryKey: ["videos"] }),
      client.invalidateQueries({ queryKey: ["collections"] }),
    ]);
    setBusy(false);
    if (failures.length) setError(failures.join(" "));
    if (added && !stay) navigate("/library");
  }

  return (
    <div className="inline-flex max-w-full flex-col items-start gap-1.5">
      <input
        ref={input}
        type="file"
        multiple
        accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
        hidden
        onChange={(event) => {
          void upload(event.target.files);
          event.target.value = "";
        }}
      />
      <button
        type="button"
        className="btn-secondary h-9 min-h-0 px-4 text-[13px]"
        onClick={() => input.current?.click()}
        disabled={busy}
      >
        {busy ? "Uploading…" : "Upload videos"}
      </button>
      {error && <p role="alert" className="max-w-sm text-[13px] text-text">{error}</p>}
    </div>
  );
}
