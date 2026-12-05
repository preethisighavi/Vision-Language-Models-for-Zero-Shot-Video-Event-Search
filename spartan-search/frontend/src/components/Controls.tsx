import { forwardRef, useEffect, useId, useState } from "react";

import type { ModelInfo, VideoSummary } from "../api/client";
import { SearchIcon } from "./Icons";

interface SearchBarProps {
  initial?: string;
  size?: "lg" | "md";
  onSubmit: (query: string) => void;
  label?: string;
  placeholder?: string;
  buttonLabel?: string;
}

export const SearchBar = forwardRef<HTMLInputElement, SearchBarProps>(function SearchBar(
  { initial = "", size = "md", onSubmit, label = "Describe what happens", placeholder = "Describe a moment, e.g. a man is cooking pasta", buttonLabel = "Search" },
  ref,
) {
  const [value, setValue] = useState(initial);
  const id = useId();
  useEffect(() => setValue(initial), [initial]);
  const lg = size === "lg";
  return (
    <form
      role="search"
      onSubmit={(e) => {
        e.preventDefault();
        const q = value.trim();
        if (q) onSubmit(q.slice(0, 200));
      }}
      className={`flex w-full items-center gap-2 rounded-pill bg-surface pl-5 pr-2 shadow-lg ring-1 ring-hairline-soft transition-shadow duration-200 ease-out focus-within:ring-2 focus-within:ring-accent ${lg ? "h-16" : "h-[52px]"}`}
    >
      <SearchIcon className="shrink-0 text-text-secondary" size={lg ? 22 : 20} />
      <label htmlFor={id} className="sr-only">
        {label}
      </label>
      <input
        ref={ref}
        id={id}
        type="search"
        value={value}
        maxLength={200}
        onChange={(e) => setValue(e.target.value)}
        placeholder={placeholder}
        autoComplete="off"
        enterKeyHint="search"
        className={`min-w-0 flex-1 bg-transparent placeholder:text-text-secondary focus:outline-none ${lg ? "text-[19px]" : "text-[17px]"}`}
        style={{ outline: "none" }}
      />
      <kbd className="hidden select-none rounded-md border border-hairline px-1.5 text-[12px] text-text-secondary md:inline" aria-hidden>
        /
      </kbd>
      <button type="submit" className={`btn-primary shrink-0 ${lg ? "h-12 px-6 text-[16px]" : "h-10"}`}>
        {buttonLabel}
      </button>
    </form>
  );
});

export function ModelSwitch({
  models,
  value,
  onChange,
  label = "Model",
}: {
  models: ModelInfo[];
  value: string;
  onChange: (id: string) => void;
  label?: string;
}) {
  const id = useId();
  return (
    <div className="relative inline-flex max-w-full items-center">
      <label htmlFor={id} className="sr-only">{label}</label>
      <select
        id={id}
        aria-label={label}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="h-9 max-w-full cursor-pointer appearance-none rounded-pill bg-fill py-1.5 pl-4 pr-9 text-[13px] font-semibold text-text transition-colors hover:bg-track focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
      </select>
      <svg className="pointer-events-none absolute right-3 text-text-nav" width="12" height="8" viewBox="0 0 12 8" aria-hidden>
        <path d="m1 1 5 5 5-5" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </div>
  );
}

export function VideoSelect({
  videos,
  value,
  onChange,
}: {
  videos: VideoSummary[];
  value: string;
  onChange: (id: string) => void;
}) {
  const id = useId();
  const uploadedAt = (value: string) => {
    const utc = /(?:Z|[+-]\d\d:\d\d)$/.test(value) ? value : `${value}Z`;
    return new Date(utc).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  };
  return (
    <div className="inline-flex max-w-full items-center gap-2">
      <label htmlFor={id} className="shrink-0 text-[13px] font-medium text-text-nav">Search in</label>
      <div className="relative min-w-0">
        <select
          id={id}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          className="h-9 max-w-[220px] cursor-pointer appearance-none rounded-pill bg-fill py-1.5 pl-4 pr-9 text-[13px] font-semibold text-text transition-colors hover:bg-track focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:max-w-[320px]"
        >
          <option value="" disabled>Choose a video</option>
          {videos.map((video) => (
            <option key={video.id} value={video.id} disabled={video.status !== "ready"}>
              {video.title}{video.status === "ready" ? "" : video.status === "failed" ? " · Could not process" : " · Processing"}
              {` · ${uploadedAt(video.created_at)}`}
            </option>
          ))}
        </select>
        <svg className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-text-nav" width="12" height="8" viewBox="0 0 12 8" aria-hidden>
          <path d="m1 1 5 5 5-5" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
    </div>
  );
}

export function RerankSwitch({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  const id = useId();
  return (
    <div className="inline-flex items-center gap-2">
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative h-[26px] w-[44px] shrink-0 rounded-pill transition-colors duration-200 ease-out ${checked ? "bg-switch-on" : "bg-track"}`}
      >
        <span
          className={`absolute left-0 top-[2px] h-[22px] w-[22px] rounded-full bg-white shadow-segment transition-transform duration-200 ease-out ${checked ? "translate-x-[20px]" : "translate-x-[2px]"}`}
          aria-hidden
        />
      </button>
      <label htmlFor={id} className="cursor-pointer text-[13px] font-medium text-text-nav">
        Re-rank
      </label>
    </div>
  );
}
