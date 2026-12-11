"use client";

import { useLive } from "@/lib/live";

export function Insights() {
  const { stats } = useLive();
  if (!stats) return null;
  const rows: [string, string, string][] = [
    ["For sale", stats.n_available.toLocaleString(), `of ${stats.n_items.toLocaleString()} listings`],
    ["Sold", stats.n_sold.toLocaleString(), "each one gone for good"],
    ["Listed here", stats.n_listed_here.toLocaleString(), "searchable the moment they were listed"],
    [
      "Seen at least once",
      `${(100 * stats.coverage).toFixed(stats.coverage < 0.01 ? 2 : 1)}%`,
      `${stats.n_shown.toLocaleString()} pieces have appeared on someone's screen`,
    ],
    ["Still unseen", stats.never_shown_available.toLocaleString(), "for sale, never shown to anyone yet"],
  ];
  return (
    <dl className="mt-10 grid max-w-4xl gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-2 lg:grid-cols-3">
      {rows.map(([label, value, note]) => (
        <div key={label} className="bg-card px-6 py-5">
          <dt className="text-sm text-mute">{label}</dt>
          <dd className="mt-1 text-3xl font-semibold tabular-nums tracking-tight">{value}</dd>
          <dd className="mt-1 text-sm text-mute">{note}</dd>
        </div>
      ))}
    </dl>
  );
}
