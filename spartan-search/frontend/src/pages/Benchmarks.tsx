import { useEffect, useMemo, useState } from "react";

import type { BenchmarkRow } from "../api/client";
import { RecallProfiles } from "../components/BenchmarkCharts";
import { EmptyState, ErrorState } from "../components/States";
import { useBenchmarks } from "../hooks/queries";
import { formatMetric } from "../lib/format";

const RETRIEVAL = ["R@1", "R@5", "R@10", "MRR", "MedR", "MeanR", "latency_ms"] as const;
const LOWER_IS_BETTER = new Set(["MedR", "MeanR"]);
const HEADERS: Record<string, string> = { MedR: "Median rank", MeanR: "Mean rank", latency_ms: "Latency" };
const COHORT_ORDER = ["Full test · all captions", "Full test · first caption", "1k-A test · all captions", "1k-A test · one caption", "1,000-video test · first caption"];
const DISPLAY_MODELS: Record<string, string> = {
  "CLIP (zero-shot)": "CLIP baseline",
  "CLIP (fine-tuned)": "CLIP fine-tuned",
  "BLIP (zero-shot)": "BLIP baseline",
  "BLIP (fine-tuned)": "BLIP fine-tuned",
  "Flamingo (inspired)": "Flamingo-inspired",
  "SpartanVLM (trained)": "Spartan VLM",
  "InternVL (baseline)": "InternVL baseline",
  "InternVL (fine-tuned)": "InternVL fine-tuned",
};

function showModel(result: BenchmarkRow): boolean {
  return Boolean(DISPLAY_MODELS[result.model]);
}

interface Row {
  model: string;
  dataset: string;
  cohort: string;
  protocol: string;
  notes: string;
  values: Record<string, number>;
}

function pivot(rows: BenchmarkRow[]): Row[] {
  const map = new Map<string, Row>();
  for (const result of rows) {
    if (!showModel(result)) continue;
    // Older running APIs may omit the new cohort field until they restart.
    const cohort = result.cohort || (result.protocol.includes("MSVD subset") ? "Smoke test · 8 videos"
      : result.protocol.includes("1k-A") ? "1k-A test · one caption"
      : result.protocol.includes("1,000 first-caption") ? "1,000-video test · first caption"
      : result.protocol.includes("first-caption") ? "Full test · first caption"
      : result.protocol.includes("27,763") ? "Full test · all captions"
      : "Other evaluations");
    const model = DISPLAY_MODELS[result.model];
    const key = `${model}|${result.dataset}|${cohort}`;
    const row = map.get(key) ?? { model, dataset: result.dataset, cohort, protocol: result.protocol, notes: result.notes, values: {} };
    row.values[result.metric] = result.value;
    map.set(key, row);
  }
  return [...map.values()];
}

function best(rows: Row[], metric: string): number | undefined {
  const values = rows.map((row) => row.values[metric]).filter((value): value is number => value !== undefined);
  if (!values.length) return undefined;
  return LOWER_IS_BETTER.has(metric) ? Math.min(...values) : Math.max(...values);
}

function displayMetric(metric: string, value: number): string {
  return metric === "MRR" ? value.toFixed(4) : formatMetric(metric, value);
}

function CohortSection({ cohort, rows, index }: { cohort: string; rows: Row[]; index: number }) {
  const id = `cohort-${index}`;
  return (
    <section className="card-lg mt-6 p-5 sm:p-7" aria-labelledby={id}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 id={id} className="h-card">{cohort}</h2>
        <span className="text-[13px] tabular-nums text-text-secondary">{rows.length} {rows.length === 1 ? "evaluation" : "evaluations"}</span>
      </div>
      <p className="meta mt-2">{rows[0].protocol}</p>
      {rows.length === 1 && <p className="mt-3 text-[13px] text-text-secondary">One recorded run for this protocol; no within-group leader is marked.</p>}
      <RecallProfiles rows={rows} />
      <div className="mt-7 hidden overflow-x-auto border-t border-hairline-soft pt-5 md:block">
        <table className="w-full min-w-[820px] border-collapse text-left text-[14px]">
          <caption className="sr-only">Complete results for {cohort} on {rows[0].dataset}</caption>
          <thead><tr className="text-[12px] text-text-secondary"><th scope="col" className="w-[35%] px-3 py-2 font-semibold">Model</th>{RETRIEVAL.map((metric) => <th key={metric} scope="col" className="px-2 py-2 text-right font-semibold">{HEADERS[metric] ?? metric}</th>)}</tr></thead>
          <tbody>{rows.map((row) => <tr key={row.model} className="border-t border-hairline-soft align-top"><th scope="row" className="px-3 py-3 font-semibold">{row.model}{row.notes && <span className="mt-1 block max-w-[340px] text-[12px] font-normal leading-relaxed text-text-secondary">{row.notes}</span>}</th>{RETRIEVAL.map((metric) => { const value = row.values[metric]; const leading = rows.length > 1 && metric !== "latency_ms" && value !== undefined && value === best(rows, metric); return <td key={metric} className={`px-2 py-3 text-right tabular-nums ${leading ? "font-semibold text-accent-text" : ""}`}>{value === undefined ? <span className="text-text-secondary">—</span> : displayMetric(metric, value)}{leading && <span className="sr-only"> (best in group)</span>}</td>; })}</tr>)}</tbody>
        </table>
      </div>
    </section>
  );
}

export function BenchmarksPage() {
  const benchmarks = useBenchmarks();
  const rows = useMemo(() => pivot(benchmarks.data ?? []), [benchmarks.data]);
  const datasets = useMemo(() => [...new Set(rows.map((row) => row.dataset))], [rows]);
  const [dataset, setDataset] = useState<string | null>(null);
  const active = dataset && datasets.includes(dataset) ? dataset : datasets[0];
  const visible = rows.filter((row) => row.dataset === active);
  const cohorts = [...new Set(visible.map((row) => row.cohort))].sort((a, b) => COHORT_ORDER.indexOf(a) - COHORT_ORDER.indexOf(b));

  useEffect(() => { document.title = "Benchmarks · Spartan Search"; }, []);

  return (
    <div className="wrap-app pb-16 pt-12 sm:pt-16">
      <h1 className="h-page">Benchmarks</h1>
      <p className="lead mt-4 max-w-[760px]">Video retrieval results for CLIP, BLIP, Flamingo-inspired, Spartan VLM and InternVL from Workbook 2.</p>
      <p className="mt-3 max-w-[760px] text-[14px] leading-relaxed text-text-secondary">Results are grouped by test split and caption evaluation protocol so comparisons keep their exact context.</p>

      {benchmarks.error ? <div className="mt-10"><ErrorState error={benchmarks.error} onRetry={() => benchmarks.refetch()} /></div> : benchmarks.isPending ? <div className="card-lg skeleton mt-10 h-72" aria-label="Loading benchmarks" /> : rows.length === 0 ? (
        <div className="mt-10"><EmptyState title="No results yet.">Rows appear here once results/model_results.csv has entries.</EmptyState></div>
      ) : (
        <>
          <div role="tablist" aria-label="Dataset" className="mt-8 inline-flex rounded-pill bg-fill p-[3px]">
            {datasets.map((name) => <button key={name} role="tab" type="button" aria-selected={name === active} onClick={() => setDataset(name)} className={`rounded-pill px-4 py-1.5 text-[13px] font-medium transition-all duration-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent ${name === active ? "bg-surface shadow-segment" : "text-text-nav hover:text-text"}`}>{name}</button>)}
          </div>
          <p className="meta mt-4">{visible.length} recorded {visible.length === 1 ? "evaluation" : "evaluations"} · {cohorts.length} {cohorts.length === 1 ? "protocol" : "protocols"} · Recall curves use a fixed 0–100% vertical scale</p>
          {cohorts.map((cohort, index) => <CohortSection key={cohort} cohort={cohort} rows={visible.filter((row) => row.cohort === cohort)} index={index} />)}
          <p className="meta mt-5">Latency is shown only where recorded. Measurement methods vary, so latency is not ranked across runs.</p>

        </>
      )}
    </div>
  );
}
