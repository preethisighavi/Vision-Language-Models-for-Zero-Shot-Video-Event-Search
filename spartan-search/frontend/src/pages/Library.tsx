import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { mediaUrl } from "../api/client";
import { JobProgress } from "../components/Upload";
import { clearTrackedUploads, removeTrackedUpload, trackedUploads, UploadAction } from "../components/UploadAction";
import { EmptyState, ErrorState } from "../components/States";
import { Thumb } from "../components/Thumb";
import { useJob, useVideos } from "../hooks/queries";
import { useUrlState } from "../hooks/useSearchState";
import { formatTime, plural } from "../lib/format";

const PAGE_SIZE = 24;

export function LibraryPage() {
  const { params, update } = useUrlState();
  const [jobs, setJobs] = useState(trackedUploads);
  const page = Math.max(1, Number(params.get("page") ?? 1));
  const videos = useVideos("uploads", page, PAGE_SIZE);
  const pages = videos.data ? Math.max(1, Math.ceil(videos.data.total / PAGE_SIZE)) : 1;

  useEffect(() => {
    document.title = "Library · Spartan Search";
    const refresh = () => setJobs(trackedUploads());
    window.addEventListener("spartan:uploads", refresh);
    return () => window.removeEventListener("spartan:uploads", refresh);
  }, []);

  return (
    <div className="wrap-app pb-16 pt-12 sm:pt-16">
      <div className="flex flex-wrap items-end justify-between gap-5">
        <div>
          <h1 className="h-page">Library</h1>
          <p className="lead mt-4">Your uploaded videos, ready when processing finishes.</p>
        </div>
        <div className="flex items-center gap-3">
          {jobs.length > 0 && (
            <button
              type="button"
              onClick={() => {
                clearTrackedUploads();
                setJobs([]);
              }}
              className="btn-secondary h-9 min-h-0 text-[13px]"
            >
              Clear upload history
            </button>
          )}
          <UploadAction stay />
        </div>
      </div>

      {jobs.length > 0 && (
        <section className="mt-8" aria-label="Recent uploads">
          <div className="grid gap-3 sm:grid-cols-2">
            {jobs.slice(0, 6).map((job) => (
              <UploadJob key={job.jobId} job={job} onStale={removeTrackedUpload} />
            ))}
          </div>
        </section>
      )}

      <div className="mt-8">
        {videos.error ? (
          <ErrorState error={videos.error} onRetry={() => videos.refetch()} />
        ) : videos.data && videos.data.items.length === 0 ? (
          <EmptyState title="No videos yet.">
            Upload an MP4, MOV or WebM file to start your library.
          </EmptyState>
        ) : (
          <>
            <p className="meta">{videos.data ? plural(videos.data.total, "video") : " "}</p>
            <ul className="mt-4 grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))" }}>
              {(videos.data?.items ?? Array.from({ length: 8 }, () => null)).map((v, i) =>
                v ? (
                  <li key={v.id}>
                    <Link to={`/video/${v.id}`} className="group block rounded-card">
                      <Thumb src={mediaUrl(v.thumbnail_url)} className="shadow-sm transition-shadow duration-200 ease-out group-hover:shadow-md">
                        <span className="absolute bottom-1.5 right-1.5 rounded-[8px] bg-black/70 px-1.5 py-0.5 text-[12px] font-medium tabular-nums text-white">
                          {formatTime(v.duration)}
                        </span>
                      </Thumb>
                      <p className="mt-2 line-clamp-2 text-[15px] font-semibold leading-snug">{v.title}</p>
                      <p className="meta mt-1">{v.status === "ready" ? "Ready to search" : v.status === "failed" ? "Could not process" : "Processing video"}</p>
                    </Link>
                  </li>
                ) : (
                  <li key={i} aria-hidden>
                    <div className="skeleton aspect-video rounded-thumb" />
                    <div className="skeleton mt-2 h-4 w-3/4 rounded" />
                  </li>
                ),
              )}
            </ul>
            {pages > 1 && (
              <nav aria-label="Pages" className="mt-8 flex items-center justify-center gap-3">
                <button type="button" className="btn-secondary" disabled={page <= 1} onClick={() => update({ page: String(page - 1) })}>
                  Previous
                </button>
                <span className="meta tabular-nums">
                  Page {page} of {pages}
                </span>
                <button type="button" className="btn-secondary" disabled={page >= pages} onClick={() => update({ page: String(page + 1) })}>
                  Next
                </button>
              </nav>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function UploadJob({
  job,
  onStale,
}: {
  job: ReturnType<typeof trackedUploads>[number];
  onStale?: (jobId: string) => void;
}) {
  const status = useJob(job.jobId);
  useEffect(() => {
    if (status.isError) {
      onStale?.(job.jobId);
    }
  }, [status.isError, job.jobId, onStale]);

  if (!status.data) return null;
  return <JobProgress job={status.data} title={job.title} />;
}
