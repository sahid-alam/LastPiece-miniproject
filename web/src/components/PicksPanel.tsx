"use client";

// What Stage C did for this one request, from the API's own trace. Every
// number here is measured; nothing is illustrative.

import { useId } from "react";
import { ms, type Trace } from "@/lib/api";

type Props = {
  trace: Trace;
  mode: "item" | "text" | "photo";
  totalItems?: number;
  lambda?: number;
  onLambda?: (l: number) => void;
};

export function PicksPanel({ trace: t, mode, totalItems, lambda, onLambda }: Props) {
  const sliderId = useId();
  const narrowed = totalItems !== undefined && t.scope_size < totalItems;

  const steps: { title: string; detail: string; time?: number }[] = [];
  if (mode !== "item") {
    steps.push({
      title: mode === "text" ? "Read your words" : "Looked at your photo",
      detail: "FashionCLIP turned it into a point in the same space as every listing.",
      time: t.encode_ms,
    });
  }
  steps.push({
    title: `Fetched the ${t.n_retrieved} closest pieces`,
    detail: narrowed
      ? `Only among the ${t.scope_size.toLocaleString()} pieces that match your filters.`
      : mode === "item"
        ? "Using this piece's stored vector, so nothing had to be encoded."
        : `Out of ${t.scope_size.toLocaleString()} listings.`,
    time: t.retrieve_ms,
  });
  steps.push({
    title: t.n_dropped_sold === 0 ? "None of them had sold" : `Removed ${t.n_dropped_sold} already sold`,
    detail: "Sold pieces never return, so they are never shown.",
  });
  steps.push({
    title:
      t.n_widening_rounds === 0
        ? "No need to look further"
        : `Looked further ${t.n_widening_rounds} ${t.n_widening_rounds === 1 ? "time" : "times"}, to ${t.final_depth}`,
    detail:
      t.n_widening_rounds === 0
        ? `Enough of the first ${t.final_depth} were still for sale.`
        : "Too few were left, so the search widened instead of showing a short list.",
  });
  steps.push({
    title: t.diversity_swaps === 0 ? "Kept the closest matches" : `Swapped in ${t.diversity_swaps} for variety`,
    detail:
      t.diversity_swaps === 0
        ? "Variety is off at this setting, or the closest were already varied."
        : "Near-copies of each other were replaced so the list shows real choices.",
    time: t.rerank_ms,
  });

  return (
    <details className="group rounded-xl border border-line bg-card/70 open:bg-card">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-4 px-5 py-3.5 text-sm">
        <span className="font-medium">How these were picked</span>
        <span className="text-mute tabular-nums">
          {ms(t.total_ms)}
          <span className="ml-3 inline-block transition-transform group-open:rotate-180" aria-hidden>
            ▾
          </span>
        </span>
      </summary>
      <div className="border-t border-line px-5 pb-5 pt-4">
        <ol className="space-y-3">
          {steps.map((s, i) => (
            <li key={s.title} className="grid grid-cols-[1.75rem_1fr_auto] items-baseline gap-x-3">
              <span className="text-sm font-semibold text-thread tabular-nums">{i + 1}</span>
              <div>
                <p className="text-sm font-medium">{s.title}</p>
                <p className="text-sm text-mute">{s.detail}</p>
              </div>
              <span className="text-xs text-mute tabular-nums">{s.time !== undefined ? ms(s.time) : ""}</span>
            </li>
          ))}
        </ol>
        {onLambda && lambda !== undefined && (
          <div className="mt-5 border-t border-line pt-4">
            <label htmlFor={sliderId} className="text-sm font-medium">
              Closest matches or more variety
            </label>
            <div className="mt-2 flex items-center gap-3 text-xs text-mute">
              <span>More variety</span>
              <input
                id={sliderId}
                type="range"
                min={0.3}
                max={1}
                step={0.1}
                value={lambda}
                onChange={(e) => onLambda(Number(e.target.value))}
                className="flex-1 accent-[var(--color-thread)]"
              />
              <span>Closest only</span>
            </div>
            <p className="mt-1.5 text-xs text-mute">
              λ = {lambda.toFixed(1)}. The shop runs at 0.7; at 1.0 variety is switched off.
            </p>
          </div>
        )}
      </div>
    </details>
  );
}
