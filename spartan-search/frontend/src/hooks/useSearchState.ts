import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";

export function useUrlState() {
  const [params, setParams] = useSearchParams();
  return useMemo(() => {
    const update = (patch: Record<string, string | null | undefined>, replace = false) => {
      const next = new URLSearchParams(params);
      for (const [k, v] of Object.entries(patch)) {
        if (v === null || v === undefined || v === "") next.delete(k);
        else next.set(k, v);
      }
      setParams(next, { replace });
    };
    return { params, update };
  }, [params, setParams]);
}
