// Types and calls for the LastPiece API (api/server.py). Every call goes to
// /api on this origin; next.config.ts proxies it to Python.

export type Item = {
  item_id: string;
  title: string;
  category: string;
  colour: string;
  usage: string;
  brand: string;
  gender: string;
  listed_here: boolean;
  available: boolean;
  image: string;
};

export type Trace = {
  encode_ms: number;
  retrieve_ms: number;
  rerank_ms: number;
  total_ms: number;
  scope_size: number;
  n_retrieved: number;
  n_dropped_sold: number;
  n_widening_rounds: number;
  final_depth: number;
  diversity_swaps: number;
  short_result: boolean;
  k: number;
  lambda: number;
};

export type Filter = { field: string; values: string[]; phrase: string; relaxed: boolean };

export type QueryInfo = {
  original: string;
  searched: string;
  corrections: { typed: string; used: string }[];
  filters: Filter[];
  dropped: string[];
};

export type Recs = { results: Item[]; trace: Trace; query?: QueryInfo };

export type Stats = {
  version: number;
  n_items: number;
  n_available: number;
  n_sold: number;
  n_listed_here: number;
  n_shown: number;
  coverage: number;
  never_shown_available: number;
  search_ready: boolean;
  settings: { k: number; lambda: number; alpha: number };
};

export type Feed = {
  just_listed: Item[];
  discover: Item[];
  categories: { name: string; available: number }[];
  version: number;
};

export type Options = Record<"category" | "colour" | "usage" | "gender", string[]>;

export type Candidate = { item_id: string; score: number; sold: boolean; excluded: boolean };

export type Explain = {
  query: { kind: "item"; item: Item } | { kind: "text"; text: string };
  vector: number[];
  settings: { k: number; n_candidates: number; max_candidates: number; lambda: number; catalogue_size: number };
  sandbox_sold: number;
  rounds: { depth: number; candidates: Candidate[] }[];
  items: Record<string, Item>;
  picks: { item_id: string; relevance: number; redundancy: number; mmr: number }[];
  plain: string[];
  short_result: boolean;
  timing: { encode_ms: number; stage_ms: number };
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { cache: "no-store", ...init });
  } catch {
    throw new ApiError(0, "The shop server isn't running. Start it with ./run_demo.sh.");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {}
    if (res.status >= 500 && !detail) detail = "The shop server isn't responding.";
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  stats: () => call<Stats>("/api/stats"),
  feed: () => call<Feed>("/api/feed"),
  options: () => call<Options>("/api/options"),
  item: (id: string) => call<Item>(`/api/items/${encodeURIComponent(id)}`),
  similar: (id: string, lambda?: number) =>
    call<Recs>(`/api/items/${encodeURIComponent(id)}/similar${lambda === undefined ? "" : `?lambda=${lambda}`}`),
  compare: (id: string) =>
    call<{ plain: Item[]; lastpiece: Recs }>(`/api/items/${encodeURIComponent(id)}/compare`),
  buy: (id: string) => call<Item>(`/api/items/${encodeURIComponent(id)}/buy`, { method: "POST" }),
  search: (q: string, drop: string[] = [], exact = false) => {
    const p = new URLSearchParams({ q });
    if (exact) p.set("exact", "true");
    drop.forEach((d) => p.append("drop", d));
    return call<Recs>(`/api/search?${p}`);
  },
  searchImage: (file: Blob) => {
    const form = new FormData();
    form.append("file", file);
    return call<Recs>("/api/search/image", { method: "POST", body: form });
  },
  sell: (form: FormData) =>
    call<{ item: Item; encode_ms: number; index_add_ms: number }>("/api/sell", { method: "POST", body: form }),
  explain: (src: { item?: string; q?: string }, sold: number, lambda: number) => {
    const p = new URLSearchParams({ sold: String(sold), lambda: String(lambda) });
    if (src.item) p.set("item", src.item);
    if (src.q) p.set("q", src.q);
    return call<Explain>(`/api/explain?${p}`);
  },
  reset: () => call<{ version: number }>("/api/reset", { method: "POST" }),
};

export const FIELD_LABEL: Record<string, string> = {
  category: "Type",
  colour: "Colour",
  gender: "For",
  usage: "Occasion",
  brand: "Brand",
};

export function ms(x: number): string {
  return x < 1 ? `${x.toFixed(2)} ms` : x < 100 ? `${x.toFixed(1)} ms` : `${Math.round(x)} ms`;
}
