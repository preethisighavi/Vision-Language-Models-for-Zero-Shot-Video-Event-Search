import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { mediaUrl, streamUrl, thumbUrl } from "../api/client";
import { ModelSwitch, SearchBar, VideoSelect } from "../components/Controls";
import { Player } from "../components/Player";
import { EmptyState, ErrorState, IndexBuildingBanner, isIndexNotReady, PlayerSkeleton } from "../components/States";
import { Thumb } from "../components/Thumb";
import { JobProgress } from "../components/Upload";
import { clearTrackedUploads, removeTrackedUpload, trackedUploads, UploadAction } from "../components/UploadAction";
import { useJob, useModels, usePreparedModel, useSearch, useSlashFocus, useVideo, useVideos } from "../hooks/queries";
import { useUrlState } from "../hooks/useSearchState";
import { formatTime, plural } from "../lib/format";

export const EXAMPLES = [
  "a man is cooking pasta",
  "a cartoon character is dancing",
  "people playing basketball",
  "a woman applies makeup",
  "a car drives on a highway",
];

export function HomePage() {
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
  const model =
    models.data?.find((m) => m.id === params.get("model"))?.id ??
    models.data?.find((m) => m.default)?.id ??
    models.data?.[0]?.id ??
    "";
  const modelInfo = models.data?.find((m) => m.id === model);

  const videoOptions = uploaded.data?.items ?? [];
  const readyVideos = videoOptions.filter((v) => v.status === "ready");

  const requestedVideo = params.get("video");
  const activeVideoId = readyVideos.some((v) => v.id === requestedVideo)
    ? requestedVideo!
    : readyVideos[0]?.id ?? "";
  const videoFilter = activeVideoId || undefined;

  const scoped = useVideo(videoFilter);
  const currentVideo = scoped.data ?? readyVideos.find((v) => v.id === activeVideoId);

  const examplePrompts =
    currentVideo?.suggested_queries && currentVideo.suggested_queries.length > 0
      ? currentVideo.suggested_queries
      : EXAMPLES;

  const collection = "uploads";
  const rerank = params.get("rerank") !== "false";
  const preparation = usePreparedModel(videoFilter, model);
  const preparationJob = useJob(preparation.data?.job_id);
  const prepProgress = preparationJob.data?.progress ?? 0;
  const modelReady = preparationJob.data?.status === "indexed" || prepProgress >= 1.0;

  const prepPercent = Math.round(prepProgress * 100);
  const remainingFraction = Math.max(0, 1 - prepProgress);
  const totalEstSecs = currentVideo ? Math.max(30, currentVideo.duration * 0.4) : 120;
  const remainingSecs = Math.round(remainingFraction * totalEstSecs);
  const estTimeStr =
    remainingSecs <= 10
      ? "a few seconds remaining"
      : remainingSecs < 60
      ? `~${remainingSecs}s remaining`
      : `~${Math.ceil(remainingSecs / 60)} min remaining`;

  const search = useSearch(
    q && model && videoFilter && modelReady
      ? { query: q, model, collection, rerank, topK: 1, videoId: videoFilter }
      : null,
  );
  const selected = search.data?.results[0];

  useEffect(() => {
    document.title = q
      ? `“${q}” · Spartan Search`
      : "Spartan Search — Zero-Shot Video Search";
  }, [q]);

  const handleSearchSubmit = (value: string) => {
    update({ q: value, model, video: activeVideoId, selected: null });
  };

  const handleVideoSelect = (videoId: string) => {
    update({ video: videoId, selected: null });
  };

  return (
    <>
      <section className="wrap-marketing pb-16 pt-16 text-center sm:pb-24 sm:pt-20">
        <h1 className="h-hero">Find the moment.</h1>
        <p className="lead mx-auto mt-5 max-w-[640px]">
          Upload videos, describe what happens, and find the closest moments.
        </p>

        <div className="mx-auto mt-10 max-w-[800px]">
          <SearchBar
            ref={inputRef}
            initial={q}
            size="lg"
            onSubmit={handleSearchSubmit}
          />

          <div className="mt-4 flex flex-wrap items-center justify-center gap-3">
            {models.data && models.data.length > 0 && (
              <ModelSwitch
                models={models.data}
                value={model}
                onChange={(v) => update({ model: v, selected: null })}
              />
            )}
            {videoOptions.length > 0 && (
              <VideoSelect
                videos={videoOptions}
                value={activeVideoId}
                onChange={handleVideoSelect}
              />
            )}
            <UploadAction stay model={model} />
          </div>
          {models.error && (
            <div className="mt-6 text-left">
              <ErrorState error={models.error} onRetry={() => void models.refetch()} />
            </div>
          )}

          {/* In-place Upload & Processing Indicator */}
          {jobs.length > 0 && (
            <div className="mt-6 text-left">
              <div className="flex items-center justify-between px-1">
                <p className="text-[13px] font-semibold text-text-secondary">
                  Processing Uploaded Video
                </p>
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
                  <HomeUploadJob
                    key={j.jobId}
                    job={j}
                    onStale={removeTrackedUpload}
                    onFinished={() => {
                      void uploaded.refetch();
                      if (j.videoId) {
                        update({ video: j.videoId });
                      }
                    }}
                  />
                ))}
              </div>
            </div>
          )}

          {/* Model Preparation Notice if needed */}
          {q && videoFilter && (preparation.error || preparationJob.data?.status === "failed") && (
            <div className="mt-8 text-left">
              <ErrorState
                error={
                  preparation.error ??
                  new Error(preparationJob.data?.error ?? "Could not prepare this model.")
                }
                onRetry={() => void preparation.refetch()}
              />
            </div>
          )}

          {q && videoFilter && !modelReady && !preparation.error && (
            <div className="mt-8 text-left">
              <IndexBuildingBanner
                message={`${modelInfo?.name ?? "The selected model"} is scanning ${
                  currentVideo?.title ?? "this video"
                }. Search will start automatically as soon as scanning finishes.`}
                progress={prepProgress}
                estTime={estTimeStr}
              />
            </div>
          )}

          {!q && videoFilter && !modelReady && !preparation.error && preparationJob.data && (
            <div className="mt-6 text-left">
              <IndexBuildingBanner
                message={`${modelInfo?.name ?? "The selected model"} is scanning ${
                  currentVideo?.title ?? "this video"
                } for the first time. You can type any action to search — it will run as soon as scanning finishes.`}
                progress={prepProgress}
                estTime={estTimeStr}
              />
            </div>
          )}

          {/* Search Result Video Player (When query is active) */}
          {q && videoFilter && modelReady && (
            <div className="mt-10 text-left">
              <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-hairline pb-4">
                <div>
                  <h2 className="h-results">Matching situation</h2>
                  <p className="mt-1 text-[15px] text-text-secondary">
                    “{q}” in{" "}
                    <span className="font-semibold text-text">
                      {currentVideo?.title ?? "your video"}
                    </span>
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => update({ q: null })}
                  className="btn-secondary h-8 min-h-0 px-3 text-[12px]"
                >
                  Clear search
                </button>
              </div>

              {search.error ? (
                <div className="mt-6">
                  {isIndexNotReady(search.error) ? (
                    <IndexBuildingBanner message={search.error.message} />
                  ) : (
                    <ErrorState error={search.error} onRetry={() => search.refetch()} />
                  )}
                </div>
              ) : search.isPending ? (
                <div className="mt-6">
                  <PlayerSkeleton />
                </div>
              ) : selected ? (
                <div className="mt-6">
                  <Player
                    videoId={selected.video_id}
                    title={selected.title}
                    streamUrl={streamUrl(selected.video_id)}
                    duration={selected.duration}
                    score={selected.score}
                    meta={`${modelInfo?.name ?? model} · ${formatTime(selected.duration)}`}
                    spans={selected.spans}
                    saliency={selected.saliency}
                    modelName={modelInfo?.name}
                    queryId={search.data?.query_id}
                    posterUrl={mediaUrl(selected.thumbnail_url)}
                  />
                  <p className="mt-3 px-2 text-[13px]">
                    <Link
                      className="link"
                      to={`/video/${selected.video_id}?${new URLSearchParams({ q, model })}`}
                    >
                      Open video details
                    </Link>
                  </p>
                </div>
              ) : (
                <div className="mt-6">
                  <EmptyState title="No matching moment found.">
                    Try describing the action in a different way.
                  </EmptyState>
                </div>
              )}
            </div>
          )}

          {/* Selected Video Player Preview & Dynamic Prompts (When no query or to preview active video) */}
          {!q && currentVideo && (
            <div className="card-lg mt-8 overflow-hidden border border-hairline bg-surface p-4 text-left shadow-md sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3">
                <div className="flex items-center gap-2.5">
                  <span
                    className={`h-2.5 w-2.5 rounded-full ${
                      modelReady ? "bg-switch-on" : "bg-amber-500 animate-pulse"
                    }`}
                    aria-hidden
                  />
                  <span className="text-[14px] font-semibold text-text">
                    Active Video: {currentVideo.title}
                  </span>
                  <span className="rounded-pill bg-fill px-2.5 py-0.5 text-[12px] font-medium text-text-secondary">
                    {formatTime(currentVideo.duration)}
                  </span>
                </div>
                <div>
                  {modelReady ? (
                    <span className="inline-flex items-center gap-1.5 text-[13px] font-medium text-switch-on">
                      <span className="h-2 w-2 rounded-full bg-switch-on" />
                      Ready to search with {modelInfo?.name ?? model}
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 text-[13px] font-medium text-amber-500">
                      <span className="h-2 w-2 rounded-full bg-amber-500 animate-ping" />
                      Scanning with {modelInfo?.name ?? model} ({prepPercent}% · {estTimeStr})
                    </span>
                  )}
                </div>
              </div>

              {/* Video Player */}
              <div className="relative overflow-hidden rounded-video bg-video">
                <video
                  key={streamUrl(currentVideo.id)}
                  src={streamUrl(currentVideo.id)}
                  poster={thumbUrl(currentVideo.id, 0)}
                  controls
                  muted
                  playsInline
                  preload="metadata"
                  className="aspect-video w-full rounded-video bg-video"
                  aria-label={`Video: ${currentVideo.title}`}
                />
              </div>

              {/* Suggested Prompts for this Video */}
              <div className="mt-5 border-t border-hairline pt-4">
                <p className="meta font-medium">
                  Suggested moments in{" "}
                  <span className="font-semibold text-text">{currentVideo.title}</span>
                </p>
                <ul className="mt-3 flex flex-wrap gap-2">
                  {examplePrompts.map((prompt) => (
                    <li key={prompt}>
                      <button
                        type="button"
                        onClick={() => handleSearchSubmit(prompt)}
                        className="rounded-pill bg-fill px-4 py-2 text-[14px] font-medium text-text shadow-sm transition-all duration-200 hover:bg-track hover:shadow-md"
                      >
                        {prompt}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          {/* If no video is uploaded/ready yet */}
          {!currentVideo && (
            <div className="mt-8">
              <p className="meta">Try an example</p>
              <ul className="mt-3 flex flex-wrap justify-center gap-2">
                {EXAMPLES.map((prompt) => (
                  <li key={prompt}>
                    <button
                      type="button"
                      onClick={() => handleSearchSubmit(prompt)}
                      className="rounded-pill bg-surface px-4 py-2 text-[15px] shadow-sm ring-1 ring-hairline-soft transition-shadow duration-200 ease-out hover:shadow-md"
                    >
                      {prompt}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </section>

      {/* Feature Explanation Section */}
      <section className="wrap-marketing pb-28 sm:pb-32" aria-labelledby="how">
        <h2 id="how" className="h-section max-w-[720px]">
          Search that understands what happens.
        </h2>
        <div
          className="mt-12 grid gap-5"
          style={{ gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))" }}
        >
          <FeatureCard
            n="01"
            title="Describe it"
            body="Type a plain sentence. No tags, no keywords, no filters."
          >
            <div className="flex items-center gap-2 rounded-pill bg-surface px-4 py-3 text-[15px] text-text-secondary shadow-sm">
              <span className="h-2 w-2 rounded-full bg-accent" aria-hidden />a dog catches a
              frisbee
            </div>
          </FeatureCard>
          <FeatureCard
            n="02"
            title="Ranked by similarity"
            body="Each video section is compared with your sentence and sorted by how closely it matches."
          >
            <div className="flex flex-col gap-2">
              {[91, 74, 58].map((v, i) => (
                <div key={v} className="flex items-center gap-3 text-[13px]">
                  <span className="w-4 text-text-secondary">{i + 1}</span>
                  <div className="h-2 flex-1 rounded-pill bg-fill">
                    <div
                      className="h-2 rounded-pill bg-accent"
                      style={{ width: `${v}%`, opacity: 1 - i * 0.25 }}
                    />
                  </div>
                  <span className="w-10 text-right font-semibold text-accent-text">{v}%</span>
                </div>
              ))}
            </div>
          </FeatureCard>
          <FeatureCard
            n="03"
            title="Jump to the moment"
            body="The player opens at the seconds that match and loops them."
          >
            <div>
              <div className="relative h-2 rounded-pill bg-fill">
                <div className="absolute inset-y-0 left-[38%] w-[22%] rounded-pill bg-accent" />
              </div>
              <div className="mt-2 flex justify-between text-[12px] text-text-secondary">
                <span>0:00</span>
                <span className="font-semibold text-accent-text">0:05 – 0:08</span>
                <span>0:14</span>
              </div>
            </div>
          </FeatureCard>
        </div>
      </section>

      {/* Your Video Library Section (Styled with consistent Dark/Gray Cards) */}
      <section id="library" className="wrap-marketing pb-28 sm:pb-32" aria-labelledby="libraries">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 id="libraries" className="h-section">
              Your video library.
            </h2>
            <p className="lead mt-2 text-[16px]">
              Select any video below to preview and search inside its moments.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-[14px] text-text-secondary">
              {plural(videoOptions.length, "video")} in library
            </span>
            <UploadAction stay model={model} />
          </div>
        </div>

        {videoOptions.length === 0 ? (
          <div className="mt-8">
            <EmptyState title="No videos uploaded yet.">
              Upload an MP4, MOV or WebM file to start searching.
            </EmptyState>
          </div>
        ) : (
          <div
            className="mt-8 grid gap-5"
            style={{ gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))" }}
          >
            {videoOptions.map((v) => {
              const isSelected = v.id === activeVideoId;
              return (
                <div
                  key={v.id}
                  onClick={() => {
                    handleVideoSelect(v.id);
                    window.scrollTo({ top: 120, behavior: "smooth" });
                  }}
                  className={`card-lg group flex cursor-pointer flex-col border border-hairline bg-surface p-4 transition-all duration-200 hover:shadow-lg ${
                    isSelected ? "ring-2 ring-accent" : "hover:ring-1 hover:ring-hairline"
                  }`}
                >
                  <Thumb src={mediaUrl(v.thumbnail_url)} className="shadow-sm">
                    <span className="absolute bottom-1.5 right-1.5 rounded-[8px] bg-black/75 px-1.5 py-0.5 text-[12px] font-medium tabular-nums text-white">
                      {formatTime(v.duration)}
                    </span>
                    {isSelected && (
                      <span className="absolute left-1.5 top-1.5 rounded-[8px] bg-accent px-2 py-0.5 text-[11px] font-semibold text-white">
                        Active Video
                      </span>
                    )}
                  </Thumb>
                  <p className="mt-3 line-clamp-2 text-[15px] font-semibold leading-snug text-text">
                    {v.title}
                  </p>
                  <div className="mt-3 flex items-center justify-between text-[12px] text-text-secondary">
                    <span className="flex items-center gap-1.5">
                      <span
                        className={`h-2 w-2 rounded-full ${
                          isSelected && !modelReady
                            ? "bg-amber-500 animate-pulse"
                            : v.status === "ready"
                            ? "bg-switch-on"
                            : "bg-accent animate-pulse"
                        }`}
                      />
                      {isSelected && !modelReady
                        ? `Scanning (${prepPercent}%)`
                        : v.status === "ready"
                        ? "Ready"
                        : v.status}
                    </span>
                    <span className="font-medium text-accent-text group-hover:underline">
                      {isSelected ? "Currently Active" : "Select video →"}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </>
  );
}

function HomeUploadJob({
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

function FeatureCard({
  n,
  title,
  body,
  children,
}: {
  n: string;
  title: string;
  body: string;
  children: React.ReactNode;
}) {
  return (
    <div className="card-lg flex flex-col gap-5 border border-hairline bg-surface p-7">
      <p className="text-[15px] font-semibold text-text-secondary">{n}</p>
      <div>
        <h3 className="h-card">{title}</h3>
        <p className="mt-2 text-text-secondary">{body}</p>
      </div>
      <div className="mt-auto rounded-[18px] bg-bg p-4">{children}</div>
    </div>
  );
}
