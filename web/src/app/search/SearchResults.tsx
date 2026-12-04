"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { GridSkeleton, ItemGrid } from "@/components/ItemCard";
import { Notice } from "@/components/Notice";
import { PicksPanel } from "@/components/PicksPanel";
import { api, ApiError, FIELD_LABEL, type Filter, type Recs } from "@/lib/api";
import { useLive, useStockChanges } from "@/lib/live";
import { getSearchPhoto } from "@/lib/photo";

export function SearchResults() {
  const params = useSearchParams();
  const router = useRouter();
  const version = useStockChanges();
  const { stats } = useLive();
  const q = params.get("q") ?? "";
  const photoKey = params.get("photo");
  const exact = params.get("exact") === "1";
  const drop = useMemo(() => params.getAll("drop"), [params]);
  const dropKey = drop.join(",");

  const [recs, setRecs] = useState<Recs | null>(null);
  const [error, setError] = useState<string | null>(null);
  const photo = photoKey ? getSearchPhoto() : null;

  useEffect(() => {
    let live = true;
    const run = photoKey
      ? photo
        ? api.searchImage(photo.file)
        : Promise.reject(new ApiError(400, "Choose the photo again to search with it."))
      : q
        ? api.search(q, drop, exact)
        : Promise.reject(new ApiError(400, "Type what you're looking for, or search with a photo."));
    run
      .then((r) => live && (setRecs(r), setError(null)))
      .catch((e: ApiError) => live && (setRecs(null), setError(e.message)));
    return () => {
      live = false;
    };
    // Refetch when the shop changes: sold pieces drop out, substitutes move in.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, photoKey, dropKey, exact, version]);

  function href(next: { drop?: string[]; exact?: boolean; q?: string }) {
    const p = new URLSearchParams({ q: next.q ?? q });
    (next.drop ?? drop).forEach((d) => p.append("drop", d));
    if (next.exact ?? exact) p.set("exact", "1");
    return `/search?${p}`;
  }

  return (
    <div className="pt-8">
      <div className="mb-6 flex flex-wrap items-center gap-x-4 gap-y-2">
        {photo ? (
          <div className="flex items-center gap-4">
            {/* eslint-disable-next-line @next/next/no-img-element -- local object URL */}
            <img src={photo.url} alt="Your photo" className="h-20 w-16 rounded-md border border-line bg-card object-cover" />
            <h1 className="text-2xl font-semibold tracking-tight">Pieces that look like your photo</h1>
          </div>
        ) : (
          <h1 className="text-2xl font-semibold tracking-tight">
            {recs?.query ? <>Results for “{recs.query.searched}”</> : q ? <>Results for “{q}”</> : "Search"}
          </h1>
        )}
      </div>

      {recs?.query && recs.query.corrections.length > 0 && (
        <p className="mb-4 text-sm text-mute">
          You typed “{recs.query.original}”. Fixed{" "}
          {recs.query.corrections.map((c, i) => (
            <span key={c.typed}>
              {i > 0 && ", "}
              <s>{c.typed}</s> to <span className="text-ink">{c.used}</span>
            </span>
          ))}
          .{" "}
          <Link href={href({ exact: true })} className="text-thread underline underline-offset-2">
            Search for “{recs.query.original}” exactly
          </Link>
        </p>
      )}

      {recs?.query && (recs.query.filters.length > 0 || drop.length > 0) && (
        <FilterBar
          filters={recs.query.filters}
          dropped={drop}
          onRemove={(f) => router.push(href({ drop: [...drop, f] }))}
          onRestore={(f) => router.push(href({ drop: drop.filter((d) => d !== f) }))}
        />
      )}

      {error ? (
        <Notice tone="error">{error}</Notice>
      ) : !recs ? (
        <GridSkeleton n={12} />
      ) : recs.results.length === 0 ? (
        <Notice>Nothing matching is still for sale. Try fewer words, or remove a filter.</Notice>
      ) : (
        <div className="space-y-8">
          <ItemGrid items={recs.results} />
          <div className="max-w-2xl">
            <PicksPanel trace={recs.trace} mode={photo ? "photo" : "text"} totalItems={stats?.n_items} />
          </div>
        </div>
      )}
    </div>
  );
}

function FilterBar({
  filters,
  dropped,
  onRemove,
  onRestore,
}: {
  filters: Filter[];
  dropped: string[];
  onRemove: (field: string) => void;
  onRestore: (field: string) => void;
}) {
  const relaxed = filters.filter((f) => f.relaxed);
  return (
    <div className="mb-8 space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm text-mute">Filtered by</span>
        {filters.map((f) => (
          <span
            key={f.field}
            className={`inline-flex items-center gap-1 rounded-full border py-1 pl-3 pr-1 text-sm ${
              f.relaxed ? "border-dashed border-line text-mute line-through" : "border-ink/25 bg-card"
            }`}
          >
            <span className="text-mute">{FIELD_LABEL[f.field] ?? f.field}:</span> {chipValue(f)}
            {!f.relaxed && (
              <button
                onClick={() => onRemove(f.field)}
                className="ml-1 flex h-6 w-6 items-center justify-center rounded-full text-mute hover:bg-paper hover:text-ink"
                aria-label={`Remove the ${FIELD_LABEL[f.field] ?? f.field} filter`}
              >
                ×
              </button>
            )}
          </span>
        ))}
        {dropped.map((d) => (
          <button
            key={d}
            onClick={() => onRestore(d)}
            className="rounded-full border border-dashed border-line px-3 py-1 text-sm text-mute hover:text-ink"
          >
            Add back {(FIELD_LABEL[d] ?? d).toLowerCase()}
          </button>
        ))}
      </div>
      {relaxed.length > 0 && (
        <p className="text-sm text-mute">
          Too few pieces matched every filter, so the {relaxed.map((f) => (FIELD_LABEL[f.field] ?? f.field).toLowerCase()).join(" and ")}{" "}
          {relaxed.length === 1 ? "filter was" : "filters were"} set aside.
        </p>
      )}
    </div>
  );
}

function chipValue(f: Filter): string {
  if (f.field === "gender") return f.values.filter((v) => v !== "Unisex").join(", ") || "Unisex";
  if (f.values.length <= 2) return f.values.join(", ");
  return `${f.phrase.replace(/\b\w/g, (c) => c.toUpperCase())} (${f.values.length} kinds)`;
}
