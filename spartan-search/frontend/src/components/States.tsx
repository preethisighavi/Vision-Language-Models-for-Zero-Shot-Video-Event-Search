import type { ReactNode } from "react";

import { ApiError } from "../api/client";
import { AlertIcon } from "./Icons";

export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="card flex flex-col items-center gap-3 px-6 py-14 text-center">
      <h2 className="text-[21px] font-semibold tracking-[-0.015em]">{title}</h2>
      {children && <div className="max-w-md text-text-secondary">{children}</div>}
      {action}
    </div>
  );
}

export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const message = error instanceof ApiError || error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div role="alert" className="card flex flex-col items-center gap-3 px-6 py-12 text-center">
      <AlertIcon className="text-text-secondary" size={28} />
      <h2 className="text-[21px] font-semibold tracking-[-0.015em]">That didn't work.</h2>
      <p className="max-w-md text-text-secondary">{message}</p>
      {onRetry && (
        <button type="button" className="btn-secondary" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function IndexBuildingBanner({ message, progress, estTime }: { message: string; progress?: number; estTime?: string }) {
  return (
    <div role="status" className="rounded-card border border-amber-500/30 bg-surface px-5 py-4 shadow-sm text-left">
      <div className="flex items-center gap-3">
        <span className="relative flex h-3 w-3 shrink-0">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-amber-400 opacity-75" />
          <span className="relative inline-flex h-3 w-3 rounded-full bg-amber-500" />
        </span>
        <div className="flex-1 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="font-semibold text-[15px] text-text">Scanning video with AI model...</p>
            {typeof progress === "number" && (
              <span className="rounded-pill bg-amber-500/10 px-2.5 py-0.5 text-[12px] font-semibold text-amber-500">
                {Math.round(progress * 100)}% complete
              </span>
            )}
          </div>
          <p className="text-[14px] text-text-secondary mt-1">{message}</p>
          {typeof progress === "number" && (
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-fill">
              <div
                className="h-full bg-amber-500 transition-all duration-300 ease-out"
                style={{ width: `${Math.max(5, Math.min(100, Math.round(progress * 100)))}%` }}
              />
            </div>
          )}
          {estTime && (
            <p className="text-[12px] text-text-secondary mt-2">
              Estimated time: <strong className="font-medium text-text">{estTime}</strong> · Search will run automatically when complete.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

export function isIndexNotReady(error: unknown): error is ApiError {
  return error instanceof ApiError && error.status === 409;
}

export function ResultSkeleton() {
  return (
    <li className="card flex gap-4 p-[14px]" aria-hidden>
      <div className="skeleton aspect-video w-[132px] shrink-0 rounded-thumb sm:w-[184px]" />
      <div className="flex flex-1 flex-col gap-2 py-1">
        <div className="skeleton h-3 w-24 rounded" />
        <div className="skeleton h-4 w-3/4 rounded" />
        <div className="skeleton h-3 w-1/2 rounded" />
        <div className="skeleton mt-auto h-1 w-full rounded" />
      </div>
    </li>
  );
}

export function PlayerSkeleton() {
  return (
    <div className="card-lg p-4" aria-hidden>
      <div className="skeleton aspect-video w-full rounded-video" />
      <div className="skeleton mt-4 h-5 w-2/3 rounded" />
      <div className="skeleton mt-3 h-2 w-full rounded" />
    </div>
  );
}
