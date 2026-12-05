import { mediaUrl, type SearchResult } from "../api/client";
import { formatMatch, formatSpan } from "../lib/format";
import { Thumb } from "./Thumb";

export function RankChange({ change }: { change: number | "new" | null }) {
  if (change === null) return <span className="w-10 text-right text-[13px] text-text-secondary">–</span>;
  if (change === "new") return <span className="w-10 text-right text-[13px] text-text-secondary">new</span>;
  if (change === 0) return <span className="w-10 text-right text-[13px] text-text-secondary" aria-label="Same rank">–</span>;
  return change > 0 ? (
    <span className="w-10 text-right text-[13px] font-semibold text-accent-text" aria-label={`Up ${change}`}>
      ↑ {change}
    </span>
  ) : (
    <span className="w-10 text-right text-[13px] text-text-secondary" aria-label={`Down ${-change}`}>
      ↓ {-change}
    </span>
  );
}

export function CompareColumn({
  name,
  description,
  results,
  baseline,
  latencyMs,
  compareMoments = false,
}: {
  name: string;
  description: string;
  results: SearchResult[];
  baseline?: SearchResult[];
  latencyMs?: number;
  compareMoments?: boolean;
}) {
  const baseRank = new Map((baseline ?? []).map((r) => [r.video_id, r.rank]));
  return (
    <section className="card-lg flex flex-col p-5 sm:p-6" aria-label={name}>
      <header className="flex items-start justify-between gap-4 border-b border-hairline-soft pb-4">
        <div className="min-w-0">
          <h2 className="h-card">{name}</h2>
          <p className="meta mt-1">{description}</p>
        </div>
        {latencyMs !== undefined && <p className="meta shrink-0 tabular-nums">{latencyMs} ms</p>}
      </header>
      <ol className="mt-2 flex flex-col">
        {results.map((r) => {
          const prev = compareMoments
            ? baseline?.find((other) => {
                const current = r.spans[0];
                const earlier = other.spans[0];
                if (other.video_id !== r.video_id || !current || !earlier) return false;
                const overlap = Math.max(0, Math.min(current.end, earlier.end) - Math.max(current.start, earlier.start));
                const union = Math.max(current.end, earlier.end) - Math.min(current.start, earlier.start);
                return union > 0 && overlap / union >= 0.3;
              })?.rank
            : baseRank.get(r.video_id);
          const change = !baseline ? null : prev === undefined ? ("new" as const) : prev - r.rank;
          return (
            <li key={r.video_id} className="flex items-center gap-3 border-b border-hairline-soft py-3 last:border-0">
              <span className="w-5 text-[15px] font-semibold tabular-nums text-text-secondary">{r.rank}</span>
              <Thumb src={mediaUrl(r.thumbnail_url)} className="w-[88px] shrink-0" rounded="rounded-thumb-sm" showPlay={false} />
              <div className="min-w-0 flex-1">
                <p className="truncate text-[15px] font-semibold">{r.title}</p>
                <p className="text-[13px] text-text-secondary">
                  <span className="tabular-nums">{r.spans[0] ? formatSpan(r.spans[0]) : "whole clip"}</span> ·{" "}
                  <span className="text-accent-text">{formatMatch(r.score)}</span>
                </p>
              </div>
              <RankChange change={change} />
            </li>
          );
        })}
      </ol>
    </section>
  );
}

export function MetricTile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="card p-5">
      <p className="meta">{label}</p>
      <p className="mt-1 text-[32px] font-semibold tracking-[-0.025em]">{value}</p>
      {hint && <p className="mt-1 text-[13px] text-text-secondary">{hint}</p>}
    </div>
  );
}
