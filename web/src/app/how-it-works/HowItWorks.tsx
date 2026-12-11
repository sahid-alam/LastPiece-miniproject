"use client";

// One query walked through Stage A/B/C, from /api/explain. The API runs the
// real pipeline on a sandbox copy of the stock; this page only draws it.

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useId, useState } from "react";
import { Notice } from "@/components/Notice";
import { api, ApiError, ms, type Candidate, type Explain, type Item } from "@/lib/api";

const SOLD_LEVELS = [
  { value: 0, label: "None" },
  { value: 0.5, label: "Half" },
  { value: 0.9, label: "Nine in ten" },
];

type Source = { item?: string; q?: string };

export function HowItWorks() {
  const params = useSearchParams();
  const lambdaId = useId();
  const [src, setSrc] = useState<Source>(() =>
    params.get("item") ? { item: params.get("item")! } : { q: params.get("q") ?? "blue denim jacket" },
  );
  const [text, setText] = useState(src.q ?? "");
  const [sold, setSold] = useState(0.9);
  const [lambda, setLambda] = useState(0.7);
  const [got, setGot] = useState<{ key: string; data?: Explain; error?: string } | null>(null);
  const [step, setStep] = useState(() => Math.min(Math.max(Number(params.get("step")) || 1, 1), 6));
  const key = JSON.stringify([src, sold, lambda]);
  const busy = got?.key !== key;
  const data = got?.data ?? null;
  const error = got?.error ?? null;

  useEffect(() => {
    let live = true;
    api
      .explain(src, sold, lambda)
      .then((d) => live && setGot({ key, data: d }))
      .catch((e: ApiError) => live && setGot({ key, error: e.message }));
    return () => {
      live = false;
    };
  }, [key, src, sold, lambda]);

  const start = (s: Source) => (setSrc(s), setStep(1));

  const next = () => {
    const n = step + 1;
    setStep(n);
    requestAnimationFrame(() => {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      document.getElementById(`stage-${n}`)?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    });
  };

  const randomPiece = async () => {
    try {
      const feed = await api.feed();
      const pool = feed.discover.length ? feed.discover : feed.just_listed;
      if (pool.length) start({ item: pool[Math.floor(Math.random() * pool.length)].item_id });
    } catch (e) {
      setGot({ key, error: (e as ApiError).message });
    }
  };

  return (
    <div className="mt-8">
      <form
        className="grid gap-5 rounded-xl border border-line bg-card p-5 md:grid-cols-[1.4fr_1fr_1fr]"
        onSubmit={(e) => {
          e.preventDefault();
          if (text.trim()) start({ q: text.trim() });
        }}
      >
        <div>
          <label htmlFor="how-q" className="text-sm font-medium">
            Search for
          </label>
          <div className="mt-2 flex gap-2">
            <input
              id="how-q"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="e.g. black leather handbag"
              className="min-w-0 flex-1 rounded-lg border border-line bg-paper px-3 py-2 text-sm"
            />
            <button className="rounded-lg bg-thread px-4 py-2 text-sm font-medium text-paper hover:bg-thread-dark">
              Search
            </button>
          </div>
          <button type="button" onClick={randomPiece} className="mt-2 text-sm text-thread underline-offset-2 hover:underline">
            Or start from a random piece in the shop
          </button>
        </div>
        <fieldset>
          <legend className="text-sm font-medium">Already sold nearby</legend>
          <div className="mt-2 flex rounded-lg border border-line p-0.5 text-sm">
            {SOLD_LEVELS.map((l) => (
              <button
                key={l.value}
                type="button"
                aria-pressed={sold === l.value}
                onClick={() => setSold(l.value)}
                className={`flex-1 rounded-md px-2 py-1.5 ${sold === l.value ? "bg-ink text-paper" : "text-mute hover:text-ink"}`}
              >
                {l.label}
              </button>
            ))}
          </div>
          <p className="mt-1.5 text-xs text-mute">Marks pieces near this query as sold, in a private copy only.</p>
        </fieldset>
        <div>
          <label htmlFor={lambdaId} className="text-sm font-medium">
            Closest matches or more variety
          </label>
          <input
            id={lambdaId}
            type="range"
            min={0.3}
            max={1}
            step={0.1}
            value={lambda}
            onChange={(e) => setLambda(Number(e.target.value))}
            className="mt-3 w-full accent-[var(--color-thread)]"
          />
          <p className="mt-1 text-xs text-mute">
            λ = {lambda.toFixed(1)}. The shop runs at 0.7; 1.0 switches variety off.
          </p>
        </div>
      </form>

      {error && (
        <div className="mt-6">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      {busy && !data && <p className="mt-8 text-mute">Running the pipeline…</p>}

      {data && (
        <div className={`mt-10 space-y-12 ${busy ? "opacity-60" : ""}`} aria-busy={busy}>
          {STAGES.slice(0, step).map((S, i) => (
            <section key={i} id={`stage-${i + 1}`} className="scroll-mt-24 grid gap-x-6 md:grid-cols-[3rem_1fr]">
              <span className="font-hand text-4xl leading-none text-thread" aria-hidden>
                {i + 1}
              </span>
              <div>
                <S d={data} />
              </div>
            </section>
          ))}
          <div className="flex gap-3 md:pl-[4.5rem]">
            {step < STAGES.length ? (
              <>
                <button
                  onClick={next}
                  className="rounded-lg bg-thread px-5 py-2.5 text-sm font-medium text-paper hover:bg-thread-dark"
                >
                  Next stage: {TITLES[step]}
                </button>
                <button onClick={() => setStep(STAGES.length)} className="px-3 text-sm text-mute hover:text-ink">
                  Show all stages
                </button>
              </>
            ) : (
              <button onClick={() => (setStep(1), window.scrollTo({ top: 0 }))} className="text-sm text-thread hover:underline">
                Start again from stage 1
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- stages

const TITLES = ["Turn the query into numbers", "Find the nearest pieces", "Remove what has sold", "Look further if too few are left", "Pick for variety", "The result"];

function Heading({ n, children }: { n: number; children: React.ReactNode }) {
  return (
    <>
      <h2 className="text-xl font-semibold tracking-tight">{TITLES[n]}</h2>
      <p className="mt-1.5 max-w-2xl text-mute">{children}</p>
    </>
  );
}

function Encode({ d }: { d: Explain }) {
  return (
    <>
      <Heading n={0}>
        {d.query.kind === "text" ? (
          <>
            FashionCLIP read <q className="text-ink">{d.query.text}</q> and placed it as a point in a 512-dimensional
            space. Every listing&apos;s photo and description already sits in that same space, so &ldquo;similar&rdquo; just
            means &ldquo;close&rdquo;. This took {ms(d.timing.encode_ms)}, on the CPU.
          </>
        ) : (
          <>
            You started from a piece in the shop. Its photo and description were encoded once, when the catalogue was
            indexed, so its 512 numbers are simply looked up. No model runs at all.
          </>
        )}
      </Heading>
      <div className="mt-5 flex items-center gap-5">
        {d.query.kind === "item" && <Thumb item={d.query.item} size="lg" />}
        <Barcode v={d.vector} />
      </div>
      <p className="mt-2 text-xs text-mute">
        The 512 numbers, one bar each. Up is positive, down is negative.{" "}
        {d.query.kind === "text"
          ? "A typed query uses the text encoder alone; each listing averages its photo and text vectors (α = 0.5)."
          : "This piece's photo and text vectors were averaged (α = 0.5) and scaled to length 1."}
      </p>
    </>
  );
}

function Retrieve({ d }: { d: Explain }) {
  const first = d.rounds[0];
  return (
    <>
      <Heading n={1}>
        FAISS compared that point with all {d.settings.catalogue_size.toLocaleString()} listings and returned the{" "}
        {first.depth} closest, best first. We only need {d.settings.k}, but asking for {first.depth} is deliberate:
        some of them will turn out to be sold.
      </Heading>
      <CandidateWall d={d} cands={first.candidates} stamped={false} />
    </>
  );
}

function Filter({ d }: { d: Explain }) {
  const first = d.rounds[0].candidates;
  const sold = first.filter((c) => c.sold).length;
  const left = first.filter((c) => !c.sold && !c.excluded).length;
  return (
    <>
      <Heading n={2}>
        Every listing here is the only one of its kind. Once sold it never comes back, so a sold piece is never shown.
        Stock is a separate list of IDs, so checking it is a lookup, not a search. {sold} of the {first.length} have
        sold; {left} are still for sale.
      </Heading>
      <CandidateWall d={d} cands={first} stamped />
    </>
  );
}

function Widen({ d }: { d: Explain }) {
  const k = d.settings.k;
  const last = d.rounds[d.rounds.length - 1].candidates;
  const survivors = last.filter((c) => !c.sold && !c.excluded);
  return (
    <>
      <Heading n={3}>
        {d.rounds.length === 1
          ? `${survivors.length} survived, which is enough for ${k}. No need to look further.`
          : `Fewer than ${k} were left, so instead of showing a short list the search doubled its depth and tried again.`}
        {d.short_result && " Even the deepest search could not fill the list, so a shorter list is shown."}
      </Heading>
      <ol className="mt-5 space-y-2.5">
        {d.rounds.map((r) => {
          const ok = r.candidates.filter((c) => !c.sold && !c.excluded).length;
          return (
            <li key={r.depth} className="grid grid-cols-[7rem_1fr_9rem] items-center gap-4 text-sm">
              <span className="tabular-nums">Asked for {r.depth}</span>
              <span className="relative h-3 overflow-hidden rounded-full bg-line/60">
                <span
                  className={`absolute inset-y-0 left-0 rounded-full ${ok >= k ? "bg-thread" : "bg-tag"}`}
                  style={{ width: `${Math.min(100, (ok / k) * 100)}%` }}
                />
              </span>
              <span className="tabular-nums text-mute">
                {ok} for sale {ok >= k ? "✓" : `(need ${k})`}
              </span>
            </li>
          );
        })}
      </ol>
      <p className="mt-5 text-sm font-medium">Still for sale, closest first</p>
      <ul className="mt-2 flex flex-wrap gap-2">
        {survivors.slice(0, 20).map((c) => (
          <li key={c.item_id}>
            <Thumb item={d.items[c.item_id]} score={c.score} />
          </li>
        ))}
        {survivors.length > 20 && <li className="self-center text-sm text-mute">and {survivors.length - 20} more</li>}
      </ul>
    </>
  );
}

function Diversify({ d }: { d: Explain }) {
  const lam = d.settings.lambda;
  const picked = new Set(d.picks.map((p) => p.item_id));
  const plainSet = new Set(d.plain);
  return (
    <>
      <Heading n={4}>
        Nearest-first lists are often five near-copies of one thing. Maximal Marginal Relevance picks one piece at a
        time: score = λ × closeness to the query − (1 − λ) × closeness to what is already picked. At λ = {lam.toFixed(1)}{" "}
        {lam === 1 ? "the penalty is off, so it keeps the closest matches." : "a piece too similar to an earlier pick loses its place."}
      </Heading>
      <ol className="mt-5 space-y-3">
        {d.picks.map((p, i) => (
          <li key={p.item_id} className="grid grid-cols-[1.5rem_auto_1fr] items-center gap-4">
            <span className="text-sm font-semibold tabular-nums text-thread">{i + 1}</span>
            <Thumb item={d.items[p.item_id]} note={plainSet.has(p.item_id) ? undefined : "Swapped in"} />
            <div className="max-w-md space-y-1 text-xs text-mute">
              <Bar label="Close to query" value={p.relevance} tone="bg-thread" />
              <Bar label="Like earlier picks" value={p.redundancy} tone="bg-stamp/70" />
              <p className="tabular-nums">
                score {lam.toFixed(1)} × {p.relevance.toFixed(3)} − {(1 - lam).toFixed(1)} × {p.redundancy.toFixed(3)} ={" "}
                <span className="font-semibold text-ink">{p.mmr.toFixed(3)}</span>
              </p>
            </div>
          </li>
        ))}
      </ol>
      <div className="mt-7 grid gap-6 sm:grid-cols-2">
        <Row title="Closest only (λ = 1)" ids={d.plain} d={d} dim={(id) => !picked.has(id)} />
        <Row title={`With variety (λ = ${lam.toFixed(1)})`} ids={d.picks.map((p) => p.item_id)} d={d} />
      </div>
    </>
  );
}

function Result({ d }: { d: Explain }) {
  const swapped = d.picks.filter((p) => !d.plain.includes(p.item_id)).length;
  return (
    <>
      <Heading n={5}>
        {d.picks.length} pieces, every one still for sale and none a near-copy of another. Stages B and C took{" "}
        {ms(d.timing.stage_ms)}
        {d.query.kind === "text" ? `, plus ${ms(d.timing.encode_ms)} to read the query` : ""}. {swapped > 0
          ? `Variety swapped in ${swapped} piece${swapped === 1 ? "" : "s"} that nearest-first would never have shown. `
          : ""}
        A piece that is never shown can never sell, so spreading attention across the catalogue is the point.
      </Heading>
      <ul className="mt-5 grid grid-cols-2 gap-5 sm:grid-cols-3 lg:grid-cols-5">
        {d.picks.map((p) => {
          const it = d.items[p.item_id];
          return (
            <li key={p.item_id}>
              <Link href={`/item/${encodeURIComponent(it.item_id)}`} className="group block">
                <div className="aspect-[3/4] overflow-hidden rounded-md border border-line bg-card">
                  {/* eslint-disable-next-line @next/next/no-img-element -- 60x80 source photos */}
                  <img src={it.image} alt="" className="photo h-full w-full p-3" />
                </div>
                <p className="mt-2 line-clamp-2 text-sm leading-snug group-hover:underline">{it.title}</p>
              </Link>
            </li>
          );
        })}
      </ul>
    </>
  );
}

const STAGES = [Encode, Retrieve, Filter, Widen, Diversify, Result];

// ---------------------------------------------------------------- parts

function Barcode({ v }: { v: number[] }) {
  // Scale to the 95th percentile so a few large dimensions don't flatten the rest.
  const sorted = v.map(Math.abs).sort((a, b) => a - b);
  const max = Math.max(sorted[Math.floor(sorted.length * 0.95)] ?? 0, 1e-6);
  return (
    <svg viewBox={`0 0 ${v.length} 64`} preserveAspectRatio="none" className="h-16 w-full max-w-2xl" role="img"
      aria-label={`The query as ${v.length} numbers`}>
      <line x1="0" x2={v.length} y1="32" y2="32" stroke="var(--color-line)" strokeWidth="0.5" />
      {v.map((x, i) => {
        const h = Math.min(Math.abs(x) / max, 1) * 30;
        return <rect key={i} x={i} width="1" y={x > 0 ? 32 - h : 32} height={h}
          fill={x > 0 ? "var(--color-ink)" : "var(--color-tag)"} />;
      })}
    </svg>
  );
}

function CandidateWall({ d, cands, stamped }: { d: Explain; cands: Candidate[]; stamped: boolean }) {
  return (
    <ul className="mt-5 grid grid-cols-5 gap-2 sm:grid-cols-8 lg:grid-cols-10">
      {cands.map((c, i) => {
        const it = d.items[c.item_id];
        const gone = stamped && c.sold;
        return (
          <li key={c.item_id} className="relative">
            <div className={`aspect-[3/4] overflow-hidden rounded border bg-card ${c.excluded ? "border-thread border-2" : "border-line"}`}>
              {it && (
                // eslint-disable-next-line @next/next/no-img-element -- 60x80 source photos
                <img src={it.image} alt={it.title} loading="lazy"
                  className={`photo h-full w-full p-1 transition-opacity duration-500 ${gone ? "opacity-25 grayscale" : ""}`} />
              )}
            </div>
            {gone && (
              <span className="pointer-events-none absolute inset-0 flex items-center justify-center" aria-hidden>
                <span className="stamp stamp-animate rounded border-2 border-stamp px-1 text-[10px] font-black tracking-wider text-stamp"
                  style={{ animationDelay: `${i * 25}ms` }}>
                  SOLD
                </span>
              </span>
            )}
            <span className="mt-0.5 block text-center text-[10px] tabular-nums text-mute">
              {c.excluded ? "you are here" : c.score.toFixed(2)}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

function Thumb({ item, score, note, size = "sm" }: { item?: Item; score?: number; note?: string; size?: "sm" | "lg" }) {
  if (!item) return null;
  return (
    <div className={size === "lg" ? "w-24 shrink-0" : "w-14"}>
      <div className="aspect-[3/4] overflow-hidden rounded border border-line bg-card">
        {/* eslint-disable-next-line @next/next/no-img-element -- 60x80 source photos */}
        <img src={item.image} alt={item.title} className="photo h-full w-full p-1" />
      </div>
      {score !== undefined && <span className="block text-center text-[10px] tabular-nums text-mute">{score.toFixed(2)}</span>}
      {note && <span className="mt-0.5 block text-center font-hand text-base leading-none text-thread">{note}</span>}
    </div>
  );
}

function Bar({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <div className="grid grid-cols-[7.5rem_1fr_3rem] items-center gap-2">
      <span>{label}</span>
      <span className="h-2 overflow-hidden rounded-full bg-line/60">
        <span className={`block h-full rounded-full ${tone}`} style={{ width: `${Math.max(0, value) * 100}%` }} />
      </span>
      <span className="text-right tabular-nums">{value.toFixed(3)}</span>
    </div>
  );
}

function Row({ title, ids, d, dim }: { title: string; ids: string[]; d: Explain; dim?: (id: string) => boolean }) {
  return (
    <div>
      <p className="text-sm font-medium">{title}</p>
      <ul className="mt-2 flex gap-2">
        {ids.map((id) => (
          <li key={id} className={dim?.(id) ? "opacity-40" : ""} title={dim?.(id) ? "Dropped for variety" : undefined}>
            <Thumb item={d.items[id]} />
          </li>
        ))}
      </ul>
    </div>
  );
}
