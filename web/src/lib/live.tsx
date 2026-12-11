"use client";

// One shop, many screens. The API bumps `version` whenever anything is
// bought, listed or reset; every page watches it and refetches, so a piece
// bought on a phone disappears from the laptop within a few seconds.

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api, type Stats } from "./api";

const POLL_MS = 2500;

type Live = { stats: Stats | null; changes: number; offline: boolean; refresh: () => void };

const LiveContext = createContext<Live>({ stats: null, changes: 0, offline: false, refresh: () => {} });

export function LiveProvider({ children }: { children: React.ReactNode }) {
  const [stats, setStats] = useState<Stats | null>(null);
  const [offline, setOffline] = useState(false);
  // Counts stock changes seen since this tab opened. Starts at 0 and does not
  // tick on the first poll, so pages fetch once on load, not twice.
  const [changes, setChanges] = useState(0);
  const lastVersion = useRef<number | null>(null);

  const refresh = useCallback(() => {
    api
      .stats()
      .then((s) => {
        if (lastVersion.current !== null && lastVersion.current !== s.version) setChanges((c) => c + 1);
        lastVersion.current = s.version;
        setStats((prev) => (prev && prev.version === s.version && prev.n_shown === s.n_shown ? prev : s));
        setOffline(false);
      })
      .catch(() => setOffline(true));
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, POLL_MS);
    return () => clearInterval(t);
  }, [refresh]);

  return <LiveContext.Provider value={{ stats, changes, offline, refresh }}>{children}</LiveContext.Provider>;
}

export function useLive(): Live {
  return useContext(LiveContext);
}

/** Ticks whenever anything is bought, listed or reset, on any screen. Use it
 *  as an effect dependency to refetch. */
export function useStockChanges(): number {
  return useLive().changes;
}
