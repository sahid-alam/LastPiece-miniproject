import Link from "next/link";
import type { Item } from "@/lib/api";
import { SoldStamp } from "./Stamp";

export function ItemCard({ item, note }: { item: Item; note?: string }) {
  const sold = !item.available;
  return (
    <Link
      href={`/item/${encodeURIComponent(item.item_id)}`}
      className="group flex flex-col gap-2 rounded-lg p-1.5 -m-1.5 hover:bg-card/60"
    >
      <div className="relative aspect-[3/4] overflow-hidden rounded-md border border-line bg-card">
        {/* eslint-disable-next-line @next/next/no-img-element -- 60x80 source photos; next/image adds nothing */}
        <img
          src={item.image}
          alt=""
          loading="lazy"
          className={`photo h-full w-full p-3 ${sold ? "opacity-40 grayscale" : ""}`}
        />
        {sold && <SoldStamp small />}
        {item.listed_here && !sold && (
          <span className="absolute left-2 top-2 rounded-full bg-tag px-2 py-0.5 text-xs font-medium text-ink">
            Just listed
          </span>
        )}
      </div>
      <div className="px-0.5">
        <p className={`line-clamp-2 text-sm leading-snug ${sold ? "text-mute line-through decoration-stamp/60" : ""}`}>
          {item.title}
        </p>
        <p className="mt-0.5 text-xs text-mute">{note ?? [item.colour, item.category].filter(Boolean).join(" ")}</p>
      </div>
    </Link>
  );
}

export function ItemGrid({ items, dense = false }: { items: Item[]; dense?: boolean }) {
  return (
    <ul
      className={`grid gap-x-5 gap-y-7 ${
        dense ? "grid-cols-2 sm:grid-cols-3 lg:grid-cols-5" : "grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6"
      }`}
    >
      {items.map((it) => (
        <li key={it.item_id}>
          <ItemCard item={it} />
        </li>
      ))}
    </ul>
  );
}

export function GridSkeleton({ n = 6, dense = false }: { n?: number; dense?: boolean }) {
  return (
    <ul
      className={`grid gap-x-5 gap-y-7 ${dense ? "grid-cols-2 sm:grid-cols-3 lg:grid-cols-5" : "grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6"}`}
      aria-hidden
    >
      {Array.from({ length: n }, (_, i) => (
        <li key={i} className="flex flex-col gap-2">
          <div className="aspect-[3/4] animate-pulse rounded-md bg-line/50" />
          <div className="h-3 w-4/5 rounded bg-line/50" />
        </li>
      ))}
    </ul>
  );
}
