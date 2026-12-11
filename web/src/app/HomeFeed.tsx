"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { GridSkeleton, ItemGrid } from "@/components/ItemCard";
import { Notice } from "@/components/Notice";
import { api, ApiError, type Feed } from "@/lib/api";

export function HomeFeed() {
  const [feed, setFeed] = useState<Feed | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const fetchFeed = useCallback(
    () =>
      api
        .feed()
        .then((f) => {
          setFeed(f);
          setError(null);
        })
        .catch((e: ApiError) => setError(e.message))
        .finally(() => setLoading(false)),
    [],
  );

  useEffect(() => void fetchFeed(), [fetchFeed]);

  function load() {
    setLoading(true);
    fetchFeed();
  }

  if (error) return <Notice tone="error">{error}</Notice>;

  return (
    <div className="space-y-14">
      {feed && feed.categories.length > 0 && (
        <nav aria-label="Categories" className="-mx-1 flex flex-wrap gap-2">
          {feed.categories.map((c) => (
            <Link
              key={c.name}
              href={`/search?q=${encodeURIComponent(c.name)}`}
              className="rounded-full border border-line bg-card px-3.5 py-1.5 text-sm hover:border-ink/40"
            >
              {c.name} <span className="text-mute tabular-nums">{c.available.toLocaleString()}</span>
            </Link>
          ))}
        </nav>
      )}

      {feed && feed.just_listed.length > 0 && (
        <section>
          <h2 className="text-2xl font-semibold tracking-tight">Just listed here</h2>
          <p className="mt-1 text-mute">Pieces sold on this site in the last few minutes. They had no history, and they are already searchable.</p>
          <div className="mt-6">
            <ItemGrid items={feed.just_listed} />
          </div>
        </section>
      )}

      <section>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-semibold tracking-tight">Nobody has seen these yet</h2>
            <p className="mt-1 max-w-xl text-mute">
              A piece that is never shown is never sold, so the shop puts unseen pieces first, a few from each
              category.
            </p>
          </div>
          <button
            onClick={load}
            disabled={loading}
            className="rounded-full border border-ink/25 px-4 py-2 text-sm hover:border-ink disabled:opacity-50"
          >
            {loading ? "Finding more…" : "Show me others"}
          </button>
        </div>
        <div className="mt-6">{feed ? <ItemGrid items={feed.discover} /> : <GridSkeleton n={12} />}</div>
      </section>
    </div>
  );
}
