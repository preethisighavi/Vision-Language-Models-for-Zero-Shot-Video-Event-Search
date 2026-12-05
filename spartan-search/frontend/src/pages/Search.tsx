import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { mediaUrl, streamUrl } from "../api/client";
import { ModelSwitch, SearchBar, VideoSelect } from "../components/Controls";
import { Player } from "../components/Player";
import { EmptyState, ErrorState, IndexBuildingBanner, isIndexNotReady, PlayerSkeleton } from "../components/States";
import { JobProgress } from "../components/Upload";
import { clearTrackedUploads, removeTrackedUpload, trackedUploads, UploadAction } from "../components/UploadAction";
import { useJob, useModels, usePreparedModel, useSearch, useSlashFocus, useVideo, useVideos } from "../hooks/queries";
import { useUrlState } from "../hooks/useSearchState";
import { formatTime } from "../lib/format";
import { EXAMPLES } from "./Home";

export function SearchPage() {
  const { params, update } = useUrlState();
  const models = useModels();
  const uploaded = useVideos("uploads", 1, 100);
  const [jobs, setJobs] = useState(trackedUploads);
  const inputRef = useRef<HTMLInputElement>(null);
  useSlashFocus(inputRef);

  useEffect(() => {
    const refresh = () => setJobs(trackedUploads());
    window.addEventListener("spartan:uploads", refresh);
    return () => window.removeEventListener("spartan:uploads", refresh);
  }, []);

  const q = params.get("q") ?? "";
  const videoOptions = uploaded.data?.items ?? [];
  const readyVideos = videoOptions.filter((video) => video.status === "ready");
  const requestedVideo = params.get("video");
  const videoSelection = readyVideos.some((video) => video.id === requestedVideo)
    ? requestedVideo!
    : readyVideos[0]?.id ?? "";
  const videoFilter = videoSelection || undefined;
  const scoped = useVideo(videoFilter);
  const model = models.data?.find((m) => m.id === params.get("model"))?.id ?? models.data?.find((m) => m.default)?.id ?? models.data?.[0]?.id ?? "";
  const collection = "uploads";
  const modelInfo = models.data?.find((m) => m.id === model);
  const rerank = params.get("rerank") !== "false";
  const preparation = usePreparedModel(videoFilter, model);
  const preparationJob = useJob(preparation.data?.job_id);
  const modelReady = preparationJob.data?.status === "indexed";

  const search = useSearch(q && model && videoFilter && modelReady ? { query: q, model, collection, rerank, topK: 1, videoId: videoFilter } : null);
  const selected = search.data?.results[0];

  useEffect(() => {
    document.title = q ? `“${q}” · Spartan Search` : "Search · Spartan Search";
  }, [q]);

  return (
    <div className="wrap-app pb-16 pt-8 sm:pt-10">
      <div className="flex flex-col gap-3">
        <SearchBar ref={inputRef} initial={q} onSubmit={(v) => update({ q: v, selected: null, model, video: videoSelection, collection: null })} />
        <div className="flex flex-wrap items-center gap-3">
          {models.data && <ModelSwitch models={models.data} value={model} onChange={(v) => update({ model: v, selected: null })} />}
          <VideoSelect videos={videoOptions} value={videoSelection} onChange={(video) => update({ video, selected: null })} />
          <UploadAction stay model={model} />
        </div>
        {models.error && <ErrorState error={models.error} onRetry={() => void models.refetch()} />}
        {jobs.length > 0 && (
          <div className="mt-2 text-left">
            <div className="flex items-center justify-between px-1">
              <p className="text-[13px] font-semibold text-text-secondary">Processing</p>
              <button
                type="button"
                onClick={() => {
                  clearTrackedUploads();
                  setJobs([]);
                }}
                className="text-[12px] text-text-secondary transition-colors hover:text-text"
              >
                Dismiss
              </button>
            </div>
            <div className="mt-2 grid gap-3 sm:grid-cols-2">
              {jobs.slice(0, 4).map((j) => (
                <SearchUploadJob
                  key={j.jobId}
                  job={j}
                  onStale={removeTrackedUpload}
                  onFinished={() => void uploaded.refetch()}
                />
              ))}
            </div>
          </div>
        )}
      </div>

      {!q ? (
        <div className="mt-12">
          <EmptyState
            title={videoFilter ? `Search inside ${scoped.data?.title ?? "this video"}.` : "What are you looking for?"}
            action={
              <ul className="mt-2 flex flex-wrap justify-center gap-2">
                {((scoped.data?.suggested_queries && scoped.data.suggested_queries.length > 0)
                  ? scoped.data.suggested_queries
                  : EXAMPLES
                ).map((ex) => (
                  <li key={ex}>
                    <button
                      type="button"
                      className="btn-secondary h-9 min-h-0 text-[14px]"
                      onClick={() => update({ q: ex, model, video: videoSelection, collection: null })}
                    >
                      {ex}
                    </button>
                  </li>
                ))}
              </ul>
            }
          >
            {videoFilter
              ? "Describe a moment. Search will look inside the selected video."
              : "Upload videos, then describe a moment in a sentence."}
          </EmptyState>
        </div>
      ) : !videoFilter ? (
        <div className="mt-10">
          <EmptyState title="Upload a video to start searching.">
            Your uploaded videos will appear in the Library once they are ready.
          </EmptyState>
        </div>
      ) : preparation.error || preparationJob.data?.status === "failed" ? (
        <div className="mt-10">
          <ErrorState error={preparation.error ?? new Error(preparationJob.data?.error ?? "Could not prepare this model.")}
            onRetry={() => void preparation.refetch()} />
        </div>
      ) : !modelReady ? (
        <div className="mt-10">
          <IndexBuildingBanner message={`${modelInfo?.name ?? "The selected model"} is preparing ${scoped.data?.title ?? "this video"}. Search will start when it is ready.`} />
        </div>
      ) : (
        <>
          <header className="mt-10" aria-live="polite">
            <h1 className="h-results">Matching situation</h1>
            <p className="mt-1.5 text-[15px] text-text-secondary">“{q}” in {scoped.data?.title ?? "your video"}</p>
          </header>

          {search.error ? (
            <div className="mt-6">
              {isIndexNotReady(search.error) ? (
                <IndexBuildingBanner message={search.error.message} />
              ) : (
                <ErrorState error={search.error} onRetry={() => search.refetch()} />
              )}
            </div>
          ) : (
            <div className="mt-6 max-w-[860px]">
              {search.isPending ? (
                <PlayerSkeleton />
              ) : selected ? (
                <>
                  <Player
                    videoId={selected.video_id}
                    title={selected.title}
                    streamUrl={streamUrl(selected.video_id)}
                    duration={selected.duration}
                    meta={`${modelInfo?.name ?? model} · ${formatTime(selected.duration)}`}
                    spans={selected.spans}
                    saliency={selected.saliency}
                    modelName={modelInfo?.name}
                    queryId={search.data?.query_id}
                    posterUrl={mediaUrl(selected.thumbnail_url)}
                  />
                  <p className="mt-3 px-2 text-[13px]">
                    <Link className="link" to={`/video/${selected.video_id}?${new URLSearchParams({ q, model })}`}>
                      Open video details
                    </Link>
                  </p>
                </>
              ) : (
                <EmptyState title="No matching moment found.">Try describing the action in a different way.</EmptyState>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function SearchUploadJob({
  job,
  onStale,
  onFinished,
}: {
  job: ReturnType<typeof trackedUploads>[number];
  onStale?: (jobId: string) => void;
  onFinished?: () => void;
}) {
  const status = useJob(job.jobId);
  useEffect(() => {
    if (status.isError) {
      onStale?.(job.jobId);
    } else if (status.data?.status === "indexed") {
      onFinished?.();
    }
  }, [status.isError, status.data?.status, job.jobId, onStale, onFinished]);

  if (!status.data) return null;
  return <JobProgress job={status.data} title={job.title} />;
}
