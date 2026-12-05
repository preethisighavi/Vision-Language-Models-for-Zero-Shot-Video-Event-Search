import { useEffect, useId, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { ApiError, mediaUrl, type GeneratedVideo } from "../api/client";
import { DownloadIcon, SparklesIcon } from "../components/Icons";
import { EmptyState, ErrorState } from "../components/States";
import { Thumb } from "../components/Thumb";
import {
  useDeleteGeneratedVideo,
  useGeneratedVideos,
  useGenerateVideo,
  useJob,
  useSaveGeneratedToLibrary,
} from "../hooks/queries";
import { formatTime, plural } from "../lib/format";

const STARTER_PROMPTS = [
  "A silver car driving along a misty road inside a green pine forest",
  "Ocean waves rolling onto a quiet sandy beach at sunset",
  "A dog leaping to catch a frisbee in a sunny park",
  "Snow falling softly over a quiet mountain cabin at dusk",
];

export function GeneratePage() {
  const promptId = useId();
  const negId = useId();
  const seedId = useId();

  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [seedInput, setSeedInput] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const generated = useGeneratedVideos();
  const startGen = useGenerateVideo();
  const saveToLibrary = useSaveGeneratedToLibrary();
  const deleteGen = useDeleteGeneratedVideo();
  const trackedJob = useJob(activeJobId ?? undefined);

  useEffect(() => {
    document.title = "Generate · Spartan Search";
  }, []);

  const items = generated.data ?? [];
  const activeRun = useMemo(
    () => items.find((item) => item.status === "queued" || item.status === "generating") ?? null,
    [items],
  );
  const readyItems = useMemo(() => items.filter((item) => item.status === "ready"), [items]);
  const selected = useMemo(
    () =>
      readyItems.find((item) => item.id === selectedId) ??
      items.find((item) => item.id === selectedId) ??
      readyItems[0] ??
      null,
    [items, readyItems, selectedId],
  );

  useEffect(() => {
    if (trackedJob.data?.status === "indexed" || trackedJob.data?.status === "failed") {
      void generated.refetch();
      if (trackedJob.data.status === "indexed") {
        setActiveJobId(null);
      }
    }
  }, [trackedJob.data?.status, generated]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const clean = prompt.trim();
    if (clean.length < 3) {
      setFormError("Describe the scene with at least 3 characters.");
      return;
    }

    let parsedSeed: number | null = null;
    if (seedInput.trim()) {
      const n = Number(seedInput.trim());
      if (!Number.isInteger(n) || n < 0 || n > 2_147_483_647) {
        setFormError("Seed must be a whole number between 0 and 2147483647.");
        return;
      }
      parsedSeed = n;
    }

    setFormError(null);
    try {
      const accepted = await startGen.mutateAsync({
        prompt: clean,
        negative_prompt: negativePrompt.trim() || null,
        seed: parsedSeed,
      });
      setActiveJobId(accepted.job_id);
      setSelectedId(accepted.gen_id);
    } catch (err) {
      setFormError(err instanceof ApiError || err instanceof Error ? err.message : "Could not start generation.");
    }
  }

  async function handleSaveToLibrary(item: GeneratedVideo) {
    try {
      await saveToLibrary.mutateAsync(item.id);
    } catch (err) {
      setFormError(err instanceof ApiError || err instanceof Error ? err.message : "Could not save video to library.");
    }
  }

  async function handleDelete(item: GeneratedVideo) {
    try {
      await deleteGen.mutateAsync(item.id);
      if (selectedId === item.id) setSelectedId(null);
    } catch (err) {
      setFormError(err instanceof ApiError || err instanceof Error ? err.message : "Could not delete clip.");
    }
  }

  const isRunning =
    activeRun !== null ||
    (!!activeJobId && trackedJob.data?.status !== "indexed" && trackedJob.data?.status !== "failed");
  const liveProgress = trackedJob.data?.progress ?? activeRun?.progress ?? 0;
  const liveDetail = trackedJob.data?.step_detail || activeRun?.step_detail || "Starting Wan 2.1";
  const pct = Math.round(Math.min(Math.max(liveProgress, 0), 1) * 100);
  const failedError =
    selected?.status === "failed"
      ? selected.error || "Generation failed."
      : trackedJob.data?.status === "failed"
        ? trackedJob.data.error || "Generation failed."
        : null;

  return (
    <div className="wrap-app pb-16 pt-12 sm:pt-16">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="h-page">Generate Video</h1>
          <p className="lead mt-4 max-w-[680px]">
            Describe any scene in plain English and create a clip locally using Wan 2.1.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2" aria-label="Generation model and quality">
          <span className="inline-flex items-center gap-1.5 rounded-pill bg-accent-tint px-3.5 py-1.5 text-[13px] font-semibold text-accent-text">
            <SparklesIcon size={15} />
            Wan 2.1 (T2V-1.3B)
          </span>
          <span className="rounded-pill bg-fill px-3.5 py-1.5 text-[13px] font-medium text-text-secondary">
            Standard quality · 480p · 17 frames
          </span>
        </div>
      </div>

      <section className="card-lg mt-8 p-6 sm:p-7" aria-label="Video prompt">
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor={promptId} className="text-[15px] font-semibold">
              Scene description
            </label>
            <span className="meta tabular-nums">{prompt.length}/500</span>
          </div>

          <textarea
            id={promptId}
            rows={3}
            maxLength={500}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Describe what happens in the clip (subject, motion, setting, lighting)..."
            className="w-full resize-y rounded-[16px] border border-track bg-bg px-4 py-3 text-[16px] leading-relaxed text-text placeholder:text-text-secondary/75 focus:border-accent focus:outline-none"
          />

          <div className="flex flex-wrap items-center gap-2">
            <span className="meta mr-1">Try:</span>
            {STARTER_PROMPTS.map((example) => (
              <button
                key={example}
                type="button"
                onClick={() => {
                  setPrompt(example);
                  setFormError(null);
                }}
                className="rounded-pill bg-fill px-3 py-1 text-left text-[12px] font-medium text-text-secondary transition-colors hover:bg-track hover:text-text"
              >
                {example}
              </button>
            ))}
          </div>

          <div>
            <button
              type="button"
              aria-expanded={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
              className="text-[13px] font-medium text-accent-text hover:underline"
            >
              {showAdvanced ? "Hide advanced options" : "Advanced options (negative prompt & seed)"}
            </button>

            {showAdvanced && (
              <div className="mt-4 grid gap-4 rounded-[16px] bg-bg p-4 sm:grid-cols-[1fr_180px]">
                <div className="flex flex-col gap-1.5">
                  <label htmlFor={negId} className="text-[13px] font-medium text-text-secondary">
                    Negative prompt (optional)
                  </label>
                  <input
                    id={negId}
                    type="text"
                    maxLength={1000}
                    value={negativePrompt}
                    onChange={(e) => setNegativePrompt(e.target.value)}
                    placeholder="Things to avoid (leave blank for Wan 2.1 standard defaults)"
                    className="rounded-[12px] border border-track bg-surface px-3 py-2 text-[14px] text-text placeholder:text-text-secondary/70 focus:border-accent focus:outline-none"
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <label htmlFor={seedId} className="text-[13px] font-medium text-text-secondary">
                    Seed (optional)
                  </label>
                  <input
                    id={seedId}
                    type="number"
                    min={0}
                    max={2147483647}
                    value={seedInput}
                    onChange={(e) => setSeedInput(e.target.value)}
                    placeholder="Random"
                    className="rounded-[12px] border border-track bg-surface px-3 py-2 text-[14px] tabular-nums text-text placeholder:text-text-secondary/70 focus:border-accent focus:outline-none"
                  />
                </div>
              </div>
            )}
          </div>

          {formError && (
            <p role="alert" className="text-[14px] font-medium text-red-600 dark:text-red-400">
              {formError}
            </p>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <p className="meta">
              Runs locally on your machine with Wan 2.1 (832×480, 17 frames @ 8 fps · ~3–4 min on Apple Silicon).
            </p>
            <button
              type="submit"
              disabled={startGen.isPending}
              className="btn-primary min-w-[164px]"
            >
              <SparklesIcon size={17} />
              {startGen.isPending ? "Starting…" : "Generate video"}
            </button>
          </div>
        </form>
      </section>

      {isRunning && (
        <section className="mt-6" aria-label="Active generation">
          <div className="card border border-accent/25 p-5" role="status">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5 min-w-0">
                <span className="relative flex h-2.5 w-2.5 shrink-0">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-accent opacity-75" />
                  <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-accent" />
                </span>
                <p className="truncate text-[15px] font-semibold">
                  {activeRun?.prompt ?? prompt}
                </p>
              </div>
              <span className="meta font-semibold tabular-nums">{pct}%</span>
            </div>
            <p className="meta mt-1.5">{liveDetail}</p>
            <div
              className="mt-3 h-2 w-full overflow-hidden rounded-pill bg-track"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={pct}
              aria-label="Wan 2.1 generation progress"
            >
              <div
                className="h-full rounded-pill bg-accent transition-[width] duration-300 ease-out"
                style={{ width: `${Math.max(5, pct)}%` }}
              />
            </div>
          </div>
        </section>
      )}

      {!isRunning && failedError && (
        <div role="alert" className="card mt-6 border border-red-500/30 p-5 text-[14px] text-red-600 dark:text-red-400">
          Wan 2.1 generation failed: {failedError}
        </div>
      )}

      {selected && selected.status === "ready" && selected.video_url && (
        <section className="card-lg mt-8 overflow-hidden p-5 sm:p-6" aria-label="Generated video preview">
          <div className="overflow-hidden rounded-video bg-video">
            <video
              key={selected.id}
              controls
              playsInline
              loop
              poster={selected.thumbnail_url ? mediaUrl(selected.thumbnail_url) : undefined}
              src={mediaUrl(selected.video_url)}
              aria-label={`Generated video: ${selected.prompt}`}
              className="aspect-video w-full object-contain"
            />
          </div>

          <div className="mt-5 flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 flex-1">
              <p className="text-[18px] font-semibold leading-snug">{selected.prompt}</p>
              <p className="meta mt-1.5 tabular-nums">
                {selected.model_label} · {selected.width}×{selected.height} · {selected.num_frames} frames ({formatTime(selected.duration)}) · Seed {selected.seed}
                {typeof selected.generation_time_sec === "number" ? ` · Generated in ${selected.generation_time_sec}s` : ""}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              {selected.download_url && (
                <a
                  href={mediaUrl(selected.download_url)}
                  download={`${selected.id}_wan21.mp4`}
                  className="btn-primary"
                >
                  <DownloadIcon size={16} />
                  Download MP4
                </a>
              )}
              {selected.library_video_id ? (
                <Link to={`/video/${selected.library_video_id}`} className="btn-secondary">
                  Open in Search Library
                </Link>
              ) : (
                <button
                  type="button"
                  disabled={saveToLibrary.isPending}
                  onClick={() => handleSaveToLibrary(selected)}
                  className="btn-secondary"
                >
                  {saveToLibrary.isPending ? "Saving…" : "Add to Search Library"}
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setPrompt(selected.prompt);
                  setSeedInput(String(selected.seed));
                  setShowAdvanced(true);
                }}
                className="btn-secondary"
              >
                Reuse prompt
              </button>
            </div>
          </div>
        </section>
      )}

      <section className="mt-10" aria-label="Generated clips">
        <div className="flex items-center justify-between gap-4">
          <h2 className="h-card">Recent generations</h2>
          <span className="meta">{plural(items.length, "clip")}</span>
        </div>

        <div className="mt-4">
          {generated.error ? (
            <ErrorState error={generated.error} onRetry={() => generated.refetch()} />
          ) : items.length === 0 && !generated.isLoading ? (
            <EmptyState title="No generated videos yet.">
              Enter a description above and click Generate video to create your first clip with Wan 2.1.
            </EmptyState>
          ) : (
            <ul className="grid gap-5" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))" }}>
              {items.map((item) => {
                const isSelected = selected?.id === item.id;
                const badge =
                  item.status === "ready"
                    ? formatTime(item.duration)
                    : item.status === "failed"
                      ? "Failed"
                      : `${Math.round(item.progress * 100)}%`;

                return (
                  <li key={item.id} className={`card flex flex-col overflow-hidden p-3 ${isSelected ? "ring-2 ring-accent" : ""}`}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(item.id)}
                      className="group text-left"
                    >
                      <Thumb
                        key={`${item.id}-${item.thumbnail_url ?? "pending"}`}
                        src={item.thumbnail_url ? mediaUrl(item.thumbnail_url) : ""}
                        showPlay={item.status === "ready"}
                        className="bg-fill"
                      >
                        <span className="absolute bottom-1.5 right-1.5 rounded-[8px] bg-black/75 px-1.5 py-0.5 text-[12px] font-medium tabular-nums text-white">
                          {badge}
                        </span>
                      </Thumb>
                      <p className="mt-2.5 line-clamp-2 text-[14px] font-semibold leading-snug">{item.prompt}</p>
                    </button>

                    <div className="mt-auto flex items-center justify-between gap-2 pt-3">
                      <span className="meta text-[12px] tabular-nums">
                        {item.status === "ready"
                          ? `Seed ${item.seed}`
                          : item.status === "failed"
                            ? item.error ?? "Generation failed"
                            : item.step_detail || "Generating…"}
                      </span>
                      {(item.status === "ready" || item.status === "failed") && (
                        <button
                          type="button"
                          onClick={() => handleDelete(item)}
                          disabled={deleteGen.isPending}
                          className="text-[12px] font-medium text-text-secondary hover:text-text"
                        >
                          Remove
                        </button>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </section>
    </div>
  );
}
