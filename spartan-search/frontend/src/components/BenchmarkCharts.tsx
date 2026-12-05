import { formatMetric } from "../lib/format";

export interface BenchmarkChartData {
  model: string;
  values: Record<string, number>;
}

const METRICS = ["R@1", "R@5", "R@10"] as const;
const DETAILS = [["MRR", "MRR"], ["MedR", "Median rank"], ["MeanR", "Mean rank"], ["latency_ms", "Latency"]] as const;
const X = [14, 150, 286] as const;
const Y = (value: number) => 8 + (1 - Math.max(0, Math.min(1, value))) * 64;

/** Each model gets a recall curve on the same 0–100% vertical scale. */
export function RecallProfiles({ rows }: { rows: BenchmarkChartData[] }) {
  return (
    <div className="mt-6 grid gap-x-8 gap-y-7 md:grid-cols-2" aria-label="Recall curves by model">
      {rows.map((row) => {
        const values = METRICS.map((metric) => row.values[metric]);
        if (values.some((value) => value === undefined)) return null;
        const points = values.map((value, index) => `${X[index]},${Y(value)}`).join(" ");
        const area = `M ${X[0]} 72 L ${points.replaceAll(" ", " L ")} L ${X[2]} 72 Z`;
        return (
          <div key={row.model} className="border-t border-hairline-soft pt-4">
            <h3 className="text-[14px] font-semibold">{row.model}</h3>
            <svg className="mt-3 w-full max-w-[440px]" viewBox="0 0 300 80" role="img" aria-label={`${row.model}: R at 1 ${formatMetric("R@1", values[0])}, R at 5 ${formatMetric("R@5", values[1])}, R at 10 ${formatMetric("R@10", values[2])}`}>
              {[8, 40, 72].map((y) => <line key={y} x1="0" y1={y} x2="300" y2={y} stroke="var(--hairline-soft)" strokeWidth="1" strokeDasharray={y === 72 ? undefined : "3 5"} />)}
              <path d={area} fill="var(--accent-tint)" />
              <polyline points={points} fill="none" stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
              {values.map((value, index) => <circle key={METRICS[index]} cx={X[index]} cy={Y(value)} r="3.5" fill="var(--surface)" stroke="var(--accent)" strokeWidth="2.5" vectorEffect="non-scaling-stroke" />)}
            </svg>
            <div className="mt-2 grid grid-cols-3 gap-2 text-[12px] tabular-nums">
              {METRICS.map((metric, index) => <div key={metric} className={index === 1 ? "text-center" : index === 2 ? "text-right" : ""}><span className="block font-semibold text-text">{formatMetric(metric, values[index])}</span><span className="text-text-secondary">{metric}</span></div>)}
            </div>
            <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 border-t border-hairline-soft pt-3 text-[12px] md:hidden">
              {DETAILS.map(([metric, label]) => <div key={metric} className="flex items-baseline justify-between gap-2"><dt className="text-text-secondary">{label}</dt><dd className="font-medium tabular-nums">{row.values[metric] === undefined ? "—" : metric === "MRR" ? row.values[metric].toFixed(4) : formatMetric(metric, row.values[metric])}</dd></div>)}
            </dl>
          </div>
        );
      })}
    </div>
  );
}
