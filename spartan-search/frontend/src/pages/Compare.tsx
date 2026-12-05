import { useEffect, useMemo, useRef } from "react";

import type { ModelInfo } from "../api/client";
import { CompareColumn } from "../components/Compare";
import { ModelSwitch, SearchBar, VideoSelect } from "../components/Controls";
import { EmptyState, ErrorState, IndexBuildingBanner, isIndexNotReady } from "../components/States";
import { UploadAction } from "../components/UploadAction";
import { useCompare, useJob, useModels, usePreparedModel, useSlashFocus, useVideos } from "../hooks/queries";
import { useUrlState } from "../hooks/useSearchState";

const PREFERRED_A = ["spartan-vlm"];
const PREFERRED_B = ["internvl"];

function pickPair(models: ModelInfo[], a: string | null, b: string | null): [string, string] {
  const ids = models.map((m) => m.id);
  const first = (a && ids.includes(a) ? a : PREFERRED_A.find((x) => ids.includes(x))) ?? ids.find((x) => x !== b) ?? "";
  const second = (b && ids.includes(b) && b !== first ? b : PREFERRED_B.find((x) => ids.includes(x) && x !== first)) ?? ids.find((x) => x !== first) ?? "";
  return [first, second];
}

export function ComparePage() {
  const { params, update } = useUrlState();
  const models = useModels();
  const uploaded = useVideos("uploads", 1, 100);
  const inputRef = useRef<HTMLInputElement>(null);
  useSlashFocus(inputRef);

  const q = params.get("q") ?? "";
  const collection = "uploads";
  const videoOptions = uploaded.data?.items ?? [];
  const readyVideos = videoOptions.filter((video) => video.status === "ready");
  const requestedVideo = params.get("video");
  const videoId = readyVideos.find((video) => video.id === requestedVideo)?.id ?? readyVideos[0]?.id ?? "";
  const [a, b] = models.data ? pickPair(models.data, params.get("a"), params.get("b")) : ["", ""];
  const firstPreparation = usePreparedModel(videoId || undefined, a);
  const secondPreparation = usePreparedModel(videoId || undefined, b);
  const firstJob = useJob(firstPreparation.data?.job_id);
  const secondJob = useJob(secondPreparation.data?.job_id);
  const bothReady = firstJob.data?.status === "indexed" && secondJob.data?.status === "indexed";
  const preparationError = firstPreparation.error ?? secondPreparation.error ??
    (firstJob.data?.status === "failed" ? new Error(firstJob.data.error ?? "Could not prepare the first model.") : null) ??
    (secondJob.data?.status === "failed" ? new Error(secondJob.data.error ?? "Could not prepare the second model.") : null);
  const req = useMemo(() => (q && a && b && videoId && bothReady
    ? { query: q, models: [a, b], collection, top_k: 5, video_id: videoId }
    : null), [q, a, b, videoId, bothReady]);
  const compare = useCompare(req);
  const info = (id: string) => models.data?.find((m) => m.id === id);

  useEffect(() => {
    document.title = "Compare · Spartan Search";
  }, []);

  return (
    <div className="wrap-app pb-16 pt-12 sm:pt-16">
      <h1 className="h-page">Same question. Two models.</h1>
      <p className="lead mt-4 max-w-[640px]">Run one sentence through two models and see where they agree, and where the ranking moves.</p>

      <div className="mt-8 flex flex-col gap-3">
        <SearchBar ref={inputRef} initial={q} onSubmit={(v) => update({ q: v, a, b, video: videoId, collection: null })} />
        <div className="flex flex-wrap items-center gap-3">
          {models.data && models.data.length >= 2 && (
            <>
              <span className="meta">First</span>
              <ModelSwitch label="First model" models={models.data} value={a} onChange={(v) => update({ a: v, b: v === b ? a : b })} />
              <span className="meta">Second</span>
              <ModelSwitch label="Second model" models={models.data} value={b} onChange={(v) => update({ b: v, a: v === a ? b : a })} />
            </>
          )}
          {videoOptions.length > 0 && (
            <VideoSelect videos={videoOptions} value={videoId} onChange={(video) => update({ video })} />
          )}
          <UploadAction />
        </div>
      </div>

      <div className="mt-10">
        {models.error ? (
          <ErrorState error={models.error} onRetry={() => void models.refetch()} />
        ) : models.data && models.data.length < 2 ? (
          <EmptyState title="Compare needs two models.">Choose from the available retrieval models after the API connects.</EmptyState>
        ) : !videoId ? (
          <EmptyState title="Upload videos to compare models.">
            Once a video is ready, both models can search its moments.
          </EmptyState>
        ) : !q ? (
          <EmptyState title="Ask the same question twice.">Type a sentence above. Each model returns its top five moments, side by side.</EmptyState>
        ) : preparationError ? (
          <ErrorState error={preparationError} onRetry={() => { void firstPreparation.refetch(); void secondPreparation.refetch(); }} />
        ) : !bothReady ? (
          <IndexBuildingBanner message="Preparing this video for both selected models. Comparison will start when both are ready." />
        ) : compare.error ? (
          isIndexNotReady(compare.error) ? <IndexBuildingBanner message={compare.error.message} /> : <ErrorState error={compare.error} onRetry={() => compare.refetch()} />
        ) : (
          <>
            <div className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))" }} aria-busy={compare.isFetching}>
              {(compare.data?.runs ?? []).map((run, i) => (
                <CompareColumn
                  key={run.model}
                  name={info(run.model)?.name ?? run.model}
                  description={info(run.model)?.description ?? ""}
                  results={run.results}
                  baseline={i > 0 ? compare.data!.runs[0].results : undefined}
                  latencyMs={run.latency_ms}
                  compareMoments
                />
              ))}
              {compare.isPending &&
                [0, 1].map((i) => <div key={i} className="card-lg skeleton h-[420px]" aria-hidden />)}
            </div>
            <p className="meta mt-6 max-w-[760px]">Arrows show how matching moments moved compared with the first model.</p>
          </>
        )}
      </div>
    </div>
  );
}
