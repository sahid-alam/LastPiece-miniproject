"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { GridSkeleton, ItemCard, ItemGrid } from "@/components/ItemCard";
import { Notice } from "@/components/Notice";
import { PicksPanel } from "@/components/PicksPanel";
import { SoldStamp } from "@/components/Stamp";
import { SwingTag } from "@/components/SwingTag";
import { api, ApiError, type Item, type Recs } from "@/lib/api";
import { useLive, useStockChanges } from "@/lib/live";

type BuyState = "idle" | "buying" | "mine" | "lost";

/** Keyed by item ID so moving to another piece starts from a clean state. */
export function ItemRoute() {
  const { id } = useParams<{ id: string }>();
  const itemId = decodeURIComponent(id);
  return <ItemView key={itemId} itemId={itemId} />;
}

function ItemView({ itemId }: { itemId: string }) {
  const version = useStockChanges();
  const { refresh, stats } = useLive();

  const [item, setItem] = useState<Item | null>(null);
  const [recs, setRecs] = useState<Recs | null>(null);
  const [lambda, setLambda] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [buy, setBuy] = useState<BuyState>("idle");
  const [compare, setCompare] = useState(false);

  useEffect(() => {
    let live = true;
    Promise.all([api.item(itemId), api.similar(itemId, lambda ?? undefined)])
      .then(([it, r]) => {
        if (!live) return;
        setItem(it);
        setRecs(r);
        setError(null);
      })
      .catch((e: ApiError) => live && setError(e.status === 404 ? "This piece doesn't exist." : e.message));
    return () => {
      live = false;
    };
  }, [itemId, lambda, version]);

  async function purchase() {
    setBuy("buying");
    try {
      setItem(await api.buy(itemId));
      setBuy("mine");
    } catch (e) {
      setBuy(e instanceof ApiError && e.status === 409 ? "lost" : "idle");
      if (!(e instanceof ApiError && e.status === 409)) setError((e as Error).message);
    }
    refresh();
  }

  if (error) return <div className="pt-10"><Notice tone="error">{error} <Link href="/" className="underline">Back to the shop</Link></Notice></div>;
  if (!item) return <div className="pt-10"><GridSkeleton n={5} dense /></div>;

  const sold = !item.available;
  const facts: [string, string][] = (
    [
      ["Type", item.category],
      ["Colour", item.colour],
      ["For", item.gender],
      ["Occasion", item.usage],
      ["Brand", item.brand],
    ] as [string, string][]
  ).filter(([, v]) => v);

  return (
    <div className="pt-8">
      <div className="grid gap-10 md:grid-cols-[minmax(0,26rem)_1fr] md:gap-14">
        <div className="flex items-start gap-6">
          <div className="relative w-full max-w-[18rem] rounded-xl border border-line bg-card p-8">
            {/* eslint-disable-next-line @next/next/no-img-element -- 60x80 source photo */}
            <img
              src={item.image}
              alt={item.title}
              className={`photo mx-auto aspect-[3/4] w-full ${sold ? "opacity-45 grayscale" : ""}`}
            />
            {sold && <SoldStamp animate={buy === "mine"} />}
          </div>
        </div>

        <div className="flex flex-col gap-6">
          <div>
            {item.brand && <p className="text-mute">{item.brand}</p>}
            <h1 className="mt-1 text-3xl font-semibold leading-tight tracking-tight">{item.title}</h1>
          </div>

          <dl className="grid max-w-md grid-cols-[6rem_1fr] gap-y-1.5 text-sm">
            {facts.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="text-mute">{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>

          <SwingTag sold={sold} lines={[item.colour.toLowerCase(), item.category.toLowerCase()]} />

          {buy === "mine" ? (
            <Notice>
              <p className="font-medium">It&apos;s yours.</p>
              <p className="text-mute">
                It has already disappeared from every other shopper&apos;s results. No index was rebuilt: the shop
                flipped one entry in its stock list.
              </p>
            </Notice>
          ) : sold ? (
            <Notice tone="sold">
              <p className="font-medium">{buy === "lost" ? "Someone bought this a moment before you." : "This piece has been sold."}</p>
              <p className="text-mute">There was only one. The closest pieces still for sale are below.</p>
            </Notice>
          ) : (
            <div className="flex flex-wrap items-center gap-4">
              <button
                onClick={purchase}
                disabled={buy === "buying"}
                className="rounded-full bg-thread px-7 py-3 text-lg font-medium text-white hover:bg-thread-dark disabled:opacity-60"
              >
                {buy === "buying" ? "Buying…" : "Buy this piece"}
              </button>
              <p className="text-sm text-mute">There is only one. Once it sells, it&apos;s gone.</p>
            </div>
          )}
        </div>
      </div>

      <section className="mt-16">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <h2 className="text-2xl font-semibold tracking-tight">
            {sold ? "The closest pieces still for sale" : "Similar pieces still for sale"}
          </h2>
          <button
            onClick={() => setCompare((c) => !c)}
            className="rounded-full border border-ink/25 px-4 py-2 text-sm hover:border-ink"
            aria-pressed={compare}
          >
            {compare ? "Hide the comparison" : "Compare with plain similarity"}
          </button>
        </div>

        <div className="mt-6">
          {compare ? (
            <Comparison itemId={itemId} version={version} />
          ) : recs ? (
            recs.results.length ? (
              <ItemGrid items={recs.results} dense />
            ) : (
              <Notice>Nothing similar is left for sale.</Notice>
            )
          ) : (
            <GridSkeleton n={5} dense />
          )}
        </div>

        {recs && !compare && (
          <div className="mt-8 max-w-2xl">
            <PicksPanel
              trace={recs.trace}
              mode="item"
              totalItems={stats?.n_items}
              lambda={lambda ?? recs.trace.lambda}
              onLambda={setLambda}
            />
          </div>
        )}
      </section>
    </div>
  );
}

/** Plain nearest neighbours (what a content-only recommender shows) next to
 *  LastPiece for the same piece. The plain list ignores stock by design. */
function Comparison({ itemId, version }: { itemId: string; version: number }) {
  const [data, setData] = useState<{ plain: Item[]; lastpiece: Recs } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.compare(itemId).then(setData, (e: ApiError) => setError(e.message));
  }, [itemId, version]);

  if (error) return <Notice tone="error">{error}</Notice>;
  if (!data) return <GridSkeleton n={5} dense />;
  const soldShown = data.plain.filter((i) => !i.available).length;

  return (
    <div className="grid gap-10 lg:grid-cols-2">
      <div>
        <h3 className="font-semibold">Plain similarity</h3>
        <p className="mb-4 text-sm text-mute">
          The five nearest pieces, sold or not.{" "}
          {soldShown > 0 ? `${soldShown} of them can't be bought.` : "Buy a few of them and watch this list go stale."}
        </p>
        <ul className="grid grid-cols-3 gap-4 sm:grid-cols-5 lg:grid-cols-3 xl:grid-cols-5">
          {data.plain.map((it) => (
            <li key={it.item_id}><ItemCard item={it} /></li>
          ))}
        </ul>
      </div>
      <div>
        <h3 className="font-semibold">LastPiece</h3>
        <p className="mb-4 text-sm text-mute">Only pieces still for sale, with near-copies swapped for variety.</p>
        <ul className="grid grid-cols-3 gap-4 sm:grid-cols-5 lg:grid-cols-3 xl:grid-cols-5">
          {data.lastpiece.results.map((it) => (
            <li key={it.item_id}><ItemCard item={it} /></li>
          ))}
        </ul>
      </div>
    </div>
  );
}
