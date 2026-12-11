"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useLive } from "@/lib/live";

export function Footer() {
  const { refresh } = useLive();
  const [armed, setArmed] = useState(false);
  const [done, setDone] = useState(false);

  async function reset() {
    if (!armed) {
      setArmed(true);
      setTimeout(() => setArmed(false), 4000);
      return;
    }
    await api.reset();
    setArmed(false);
    setDone(true);
    refresh();
    setTimeout(() => setDone(false), 3000);
  }

  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-5 py-6 text-sm text-mute">
        <p className="max-w-xl">
          LastPiece runs entirely on this computer: FashionCLIP and the search index load from disk, and nothing is
          sent anywhere.
        </p>
        <button
          onClick={reset}
          className={`rounded-full border px-3 py-1.5 ${armed ? "border-stamp text-stamp" : "border-line hover:text-ink"}`}
        >
          {done ? "Every piece is back on sale" : armed ? "Click again to put every piece back on sale" : "Reset the demo"}
        </button>
      </div>
    </footer>
  );
}
