"""The demo shop's state and operations: one catalogue, one stock, many shoppers.

Owner: Track D (demo). This is a thin layer over the evaluated pipeline:
every result list comes from rerank_with_availability, unchanged. What is new
here is shop behaviour: query filters, the home feed, selling, and listing new
items. These are demo-only (DECISIONS D19) and are not measured in
docs/EXPERIMENTS.md.

One process holds one Stock, so every browser tab sees the same inventory:
buy a piece on a phone and it disappears from the laptop on the next refresh.
That is the single-unit claim made visible, and the reason the API must run
as a single worker.

Thread safety: FastAPI runs sync handlers on a thread pool, so every public
method takes one lock. Encoding a query (~30-60 ms on CPU) under the lock
serialises shoppers, which is fine for a demo and keeps FAISS/torch
single-threaded (see _import_faiss in src/index/faiss_index.py).
"""

from __future__ import annotations

import io
import random
import threading
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np

from src.encoders.fusion import fuse
from src.index.faiss_index import VectorIndex
from src.index.stock import Stock
from src.rerank.availability import RerankResult, rerank_with_availability

from .query import FIELDS, ParsedQuery, QueryVocabulary, split_title, tokenize

__all__ = ["Item", "Settings", "Catalogue", "SoldOut", "NotFound", "BadRequest"]


class SoldOut(Exception):
    """Someone else bought it first. Single-unit inventory: no second copy."""


class NotFound(Exception):
    pass


class BadRequest(Exception):
    pass


class Encoder(Protocol):
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_images(self, images: Sequence) -> np.ndarray: ...


@dataclass(frozen=True)
class Settings:
    k: int
    n_candidates: int
    max_candidates: int
    alpha: float
    lambda_: float
    seed: int
    typo_cutoff: float
    typo_min_length: int
    brand_min_items: int
    feed_size: int
    results_k: int
    uploads_dir: Path

    @classmethod
    def from_config(cls, cfg: dict, root: Path) -> "Settings":
        d = cfg["demo"]
        return cls(
            k=cfg["retrieval"]["k"],
            n_candidates=cfg["retrieval"]["n_candidates"],
            max_candidates=cfg["retrieval"]["max_candidates"],
            alpha=cfg["fusion"]["alpha"],
            lambda_=cfg["rerank"]["lambda_"],
            seed=cfg["project"]["random_seed"],
            typo_cutoff=d["typo_cutoff"],
            typo_min_length=d["typo_min_length"],
            brand_min_items=d["brand_min_items"],
            feed_size=d["feed_size"],
            results_k=d["results_k"],
            uploads_dir=root / d["uploads_dir"],
        )


@dataclass
class Item:
    item_id: str
    title: str
    category: str
    colour: str
    usage: str = ""
    brand: str = ""
    gender: str = ""
    image_path: Path | None = None  # None: served from the thumbnail callback
    listed_here: bool = False       # created on the Sell page this session
    listed_at: float = 0.0

    def attrs(self) -> dict[str, str]:
        return {"title": self.title, "category": self.category, "colour": self.colour,
                "usage": self.usage, "brand": self.brand, "gender": self.gender}


class Catalogue:
    def __init__(
        self,
        index: VectorIndex,
        items: Iterable[Item],
        settings: Settings,
        encoder: Encoder | None = None,
        thumbnail: Callable[[str], bytes] | None = None,
    ):
        self.index = index
        self.items: dict[str, Item] = {it.item_id: it for it in items}
        self.s = settings
        self.encoder = encoder
        self.thumbnail = thumbnail
        self._lock = threading.RLock()
        self._original_ids = list(self.items)
        self.stock = Stock(self._original_ids)
        self.shown: Counter[str] = Counter()
        self.version = 0
        self._feed_calls = 0
        self.vocab = QueryVocabulary((it.attrs() for it in self.items.values()), settings.brand_min_items)
        self._by_value: dict[str, dict[str, set[str]]] = {f: defaultdict(set) for f in FIELDS}
        for it in self.items.values():
            self._index_attrs(it)

    def warm_up(self) -> None:
        """Run one text encode, one image encode and one search at startup.
        The first call into torch and FAISS pays one-off setup (about 2.5 s on
        an M1); without this, the first shopper's search would show it."""
        from PIL import Image

        with self._lock:
            q = self.index.get_vector(next(iter(self.items)))
            self.index.search(q, self.s.n_candidates)
            if self.encoder is not None:
                self.encoder.encode_texts(["warm up"])
                self.encoder.encode_images([Image.new("RGB", (60, 80), "white")])

    # ------------------------------------------------------------------ reads

    def public(self, item_id: str) -> dict:
        it = self.items[item_id]
        d = {k: v for k, v in asdict(it).items() if k not in ("image_path", "listed_at")}
        d["available"] = self.stock.is_available(item_id)
        d["image"] = f"/api/images/{item_id}"
        return d

    def item(self, item_id: str) -> dict:
        with self._lock:
            self._require(item_id)
            return self.public(item_id)

    def image(self, item_id: str) -> tuple[Path | bytes, str]:
        """(file path or PNG bytes, media type). Looked up by ID only, so a
        client can never name a path on disk."""
        self._require(item_id)
        it = self.items[item_id]
        if it.image_path is not None:
            if not it.image_path.is_file():
                raise NotFound(item_id)
            return it.image_path, "image/jpeg"
        if self.thumbnail is None:
            raise NotFound(item_id)
        return self.thumbnail(item_id), "image/png"

    def options(self) -> dict[str, list[str]]:
        with self._lock:
            return {f: sorted(v for v, ids in self._by_value[f].items() if v and ids)
                    for f in ("category", "colour", "usage", "gender")}

    def stats(self) -> dict:
        with self._lock:
            n = len(self.items)
            ever_shown = sum(1 for i in self.items if self.shown[i] > 0)
            available = self.stock.available_ids()
            return {
                "version": self.version,
                "n_items": n,
                "n_available": len(available),
                "n_sold": n - len(available),
                "n_listed_here": sum(it.listed_here for it in self.items.values()),
                "n_shown": ever_shown,
                "coverage": ever_shown / n if n else 0.0,
                "never_shown_available": sum(1 for i in available if self.shown[i] == 0),
                "search_ready": self.encoder is not None,
                "settings": {"k": self.s.k, "lambda": self.s.lambda_, "alpha": self.s.alpha},
            }

    def feed(self) -> dict:
        """Home page. "Discover" favours pieces nobody has been shown yet,
        spread across categories: the coverage goal applied to browsing.
        Demo-only (D19): a heuristic, not an evaluated ranking."""
        with self._lock:
            self._feed_calls += 1
            available = self.stock.available_ids()
            fresh = sorted(
                (it for it in self.items.values() if it.listed_here and it.item_id in available),
                key=lambda it: -it.listed_at,
            )[: self.s.feed_size]

            rng = random.Random(self.s.seed * 1_000_003 + self._feed_calls)
            unseen = [i for i in available if self.shown[i] == 0]
            pool = unseen if len(unseen) >= self.s.feed_size else list(available)
            pool.sort()  # set order is not reproducible across runs
            sample = rng.sample(pool, min(len(pool), self.s.feed_size * 20))
            by_cat: dict[str, list[str]] = defaultdict(list)
            for i in sample:
                by_cat[self.items[i].category].append(i)
            discover: list[str] = []
            queues = list(by_cat.values())
            rng.shuffle(queues)
            while len(discover) < self.s.feed_size and any(queues):
                for q in queues:
                    if q and len(discover) < self.s.feed_size:
                        discover.append(q.pop())
            self.shown.update(discover)

            cats = Counter(self.items[i].category for i in available)
            return {
                "just_listed": [self.public(it.item_id) for it in fresh],
                "discover": [self.public(i) for i in discover],
                "categories": [{"name": c, "available": n} for c, n in cats.most_common(14)],
                "version": self.version,
            }

    def browse(self, category: str, page: int) -> dict:
        with self._lock:
            ids = sorted(i for i in self._by_value["category"].get(category, ())
                         if self.stock.is_available(i))
            size = self.s.feed_size
            chunk = ids[page * size:(page + 1) * size]
            self.shown.update(chunk)
            return {"category": category, "page": page, "total": len(ids),
                    "items": [self.public(i) for i in chunk]}

    # ----------------------------------------------------------- recommending

    def similar(self, item_id: str, lambda_: float | None = None) -> dict:
        """Item-to-item: the evaluated path. Works on a sold item too, which
        is the "this one's gone, here are the closest" page."""
        with self._lock:
            self._require(item_id)
            return self._recommend(self.index.get_vector(item_id), exclude=[item_id],
                                   scope=None, lambda_=lambda_, encode_ms=0.0)

    def explain(self, item_id: str | None = None, text: str | None = None, sold: float = 0.0,
                lambda_: float | None = None) -> dict:
        """One query through every stage, recorded, for the "How it works" page.

        Runs the real rerank_with_availability; nothing here re-implements a
        stage. `sold` marks that fraction of the query's nearest
        max_candidates as sold in a throwaway copy of the stock (seeded), so
        the page can show filtering and widening on demand without touching
        the shop's real stock or its coverage counters.
        """
        if not 0.0 <= sold < 1.0:
            raise BadRequest("sold must be in [0, 1)")
        lam = self.s.lambda_ if lambda_ is None else float(lambda_)
        if not 0.0 <= lam <= 1.0:
            raise BadRequest("lambda must be between 0 and 1")
        with self._lock:
            if item_id:
                self._require(item_id)
                t0 = time.perf_counter()
                q = self.index.get_vector(item_id)
                query = {"kind": "item", "item": self.public(item_id)}
                exclude = [item_id]
            elif text and text.strip():
                if self.encoder is None:
                    raise BadRequest("text search needs FashionCLIP; start the API with real data")
                t0 = time.perf_counter()
                q = self.encoder.encode_texts([text.strip()])[0]
                query = {"kind": "text", "text": text.strip()}
                exclude = []
            else:
                raise BadRequest("give an item or some text")
            encode_ms = (time.perf_counter() - t0) * 1000

            stock = Stock(self.stock.available_ids())
            near, _, _ = self.index.search(q, self.s.max_candidates)
            near = [i for i in near if i not in exclude]
            hit = np.random.default_rng(self.s.seed).random(len(near)) < sold
            for iid in np.asarray(near, dtype=object)[hit]:
                stock.mark_sold(iid)

            rounds: list[dict] = []

            def recorded(qv: np.ndarray, depth: int):
                out = self.index.search(qv, depth)
                rounds.append({"depth": depth, "ids": out[0], "scores": out[2]})
                return out

            def run(l: float, retrieve) -> RerankResult:
                return rerank_with_availability(
                    query_vec=q, retrieve_fn=retrieve, stock=stock, k=self.s.k,
                    n_candidates=self.s.n_candidates, max_candidates=self.s.max_candidates,
                    lambda_=l, exclude_ids=exclude)

            t1 = time.perf_counter()
            result = run(lam, recorded)
            stage_ms = (time.perf_counter() - t1) * 1000
            plain = run(1.0, self.index.search)

            # Annotate MMR's picks in the order it made them. The selection
            # itself happened in mmr_select; this only reports the two terms
            # it traded off for each pick.
            picks, chosen = [], []
            for iid in result.item_ids:
                v = self.index.get_vector(iid)
                rel = float(q @ v)
                red = max((float(v @ c) for c in chosen), default=0.0)
                picks.append({"item_id": iid, "relevance": rel, "redundancy": red,
                              "mmr": lam * rel - (1 - lam) * red})
                chosen.append(v)

            last = rounds[-1]["ids"] if rounds else []
            return {
                "query": query,
                "vector": [round(float(x), 4) for x in q],
                "settings": {"k": self.s.k, "n_candidates": self.s.n_candidates,
                             "max_candidates": self.s.max_candidates, "lambda": lam,
                             "catalogue_size": len(self.items)},
                "sandbox_sold": int(hit.sum()),
                "rounds": [{
                    "depth": r["depth"],
                    "candidates": [{"item_id": i, "score": float(s), "excluded": i in exclude,
                                    "sold": not stock.is_available(i)}
                                   for i, s in zip(r["ids"], r["scores"])],
                } for r in rounds],
                "items": {i: self.public(i) for i in last},
                "picks": picks,
                "plain": plain.item_ids,
                "short_result": result.short_result,
                "timing": {"encode_ms": encode_ms, "stage_ms": stage_ms},
            }

    def search_text(self, query: str, drop: Sequence[str] = (), lambda_: float | None = None,
                    exact: bool = False) -> dict:
        """exact=True searches the words as typed: the shopper's override when
        a typo correction guessed wrong."""
        with self._lock:
            if not query.strip():
                raise BadRequest("empty query")
            parsed = self.vocab.parse(query, self.s.typo_cutoff, self.s.typo_min_length, fix_typos=not exact)
            if not tokenize(parsed.corrected):
                raise BadRequest("query has no words to search for")
            filters = {f: v for f, v in parsed.filters.items() if f not in set(drop)}
            scope, relaxed = self._scope(filters, self.s.results_k)
            if self.encoder is None:
                raise BadRequest("text search needs FashionCLIP; start the API with real data")
            t0 = time.perf_counter()
            vec = self.encoder.encode_texts([parsed.corrected])[0]
            encode_ms = (time.perf_counter() - t0) * 1000
            out = self._recommend(vec, exclude=[], scope=scope, lambda_=lambda_, encode_ms=encode_ms,
                                  k=self.s.results_k)
            out["query"] = _parsed_json(parsed, filters, relaxed, drop)
            return out

    def search_image(self, data: bytes, lambda_: float | None = None) -> dict:
        with self._lock:
            if self.encoder is None:
                raise BadRequest("photo search needs FashionCLIP; start the API with real data")
            image = _load_image(data)
            t0 = time.perf_counter()
            vec = self.encoder.encode_images([image])[0]
            encode_ms = (time.perf_counter() - t0) * 1000
            if not np.any(vec):
                raise BadRequest("could not read that image")
            return self._recommend(vec, exclude=[], scope=None, lambda_=lambda_, encode_ms=encode_ms,
                                   k=self.s.results_k)

    def compare(self, item_id: str) -> dict:
        """Plain nearest neighbours next to Stage C, for the same item. The
        plain list ignores stock on purpose, like the content-only baseline."""
        with self._lock:
            self._require(item_id)
            q = self.index.get_vector(item_id)
            ids, _, _ = self.index.search(q, self.s.k + 1)
            plain = [i for i in ids if i != item_id][: self.s.k]
            ours = self._recommend(q, exclude=[item_id], scope=None, lambda_=None, encode_ms=0.0)
            return {"plain": [self.public(i) for i in plain], "lastpiece": ours}

    # ----------------------------------------------------------------- writes

    def buy(self, item_id: str) -> dict:
        with self._lock:
            self._require(item_id)
            if not self.stock.is_available(item_id):
                raise SoldOut(item_id)
            self.stock.mark_sold(item_id)
            self.version += 1
            return self.public(item_id)

    def sell(self, data: bytes, *, category: str, colour: str, title: str = "",
             brand: str = "", gender: str = "", usage: str = "") -> dict:
        """List a new piece: encode once, append to the index, put on sale.
        Recommendable on the very next query: no interaction history needed."""
        with self._lock:
            if self.encoder is None:
                raise BadRequest("selling needs FashionCLIP to encode the photo; start the API with real data")
            category, colour = category.strip(), colour.strip()
            if not category or not colour:
                raise BadRequest("category and colour are required")
            image = _load_image(data)
            title = " ".join(title.split()) or " ".join(
                p for p in (brand, gender, colour, category) if p)
            item_id = f"new-{uuid.uuid4().hex[:10]}"

            self.s.uploads_dir.mkdir(parents=True, exist_ok=True)
            path = self.s.uploads_dir / f"{item_id}.jpg"
            image.save(path, "JPEG", quality=90)  # re-encoded: never store the raw upload

            t0 = time.perf_counter()
            v_img = self.encoder.encode_images([image])[0]
            v_txt = self.encoder.encode_texts([title])[0]
            vec = fuse(v_img, v_txt, self.s.alpha)
            encode_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            self.index.add(vec[None, :], [item_id])
            self.stock.list_item(item_id)
            add_ms = (time.perf_counter() - t1) * 1000

            it = Item(item_id, title, category, colour, usage.strip(), brand.strip(),
                      gender.strip(), path, listed_here=True, listed_at=time.time())
            self.items[item_id] = it
            self._index_attrs(it)
            self.vocab.word_freq.update(tokenize(title))
            self.version += 1
            return {"item": self.public(item_id), "encode_ms": encode_ms, "index_add_ms": add_ms}

    def reset(self) -> dict:
        """Everything back on sale and exposure cleared. Demo convenience only:
        real single-unit stock never comes back. New listings stay listed."""
        with self._lock:
            self.stock = Stock(self.items)
            self.shown.clear()
            self.version += 1
            return {"version": self.version}

    # ---------------------------------------------------------------- helpers

    def _require(self, item_id: str) -> None:
        if item_id not in self.items:
            raise NotFound(item_id)

    def _index_attrs(self, it: Item) -> None:
        for f in FIELDS:
            v = getattr(it, f)
            if v:
                self._by_value[f][v].add(it.item_id)

    def _scope(self, filters: dict[str, tuple[str, ...]], need: int) -> tuple[list[str] | None, list[str]]:
        """Items the filters allow, relaxing the weakest filter until at least
        k of them are still for sale. Returns (scope or None for everything,
        fields dropped). A filter that empties the shop is worse than none.
        `need` is the page size, so a filter never leaves a half-empty page."""
        active = dict(filters)
        relaxed: list[str] = []
        while active:
            sets = [set().union(*(self._by_value[f].get(v, set()) for v in vals))
                    for f, vals in active.items()]
            scope = set.intersection(*sets)
            if sum(1 for i in scope if self.stock.is_available(i)) >= need:
                return sorted(scope), relaxed
            weakest = max(active, key=FIELDS.index)
            relaxed.append(weakest)
            del active[weakest]
        return None, relaxed

    def _recommend(self, query_vec: np.ndarray, exclude: list[str], scope: list[str] | None,
                   lambda_: float | None, encode_ms: float, k: int | None = None) -> dict:
        """Stage C, unchanged. k defaults to the evaluated retrieval.k (product
        pages); search pages pass demo.results_k so a shop page is not five items."""
        k = self.s.k if k is None else k
        lam = self.s.lambda_ if lambda_ is None else float(lambda_)
        if not 0.0 <= lam <= 1.0:
            raise BadRequest("lambda must be between 0 and 1")
        base = self.index.search if scope is None else (
            lambda q, d: self.index.search_within(q, d, scope))
        spent = [0.0]

        def timed(q: np.ndarray, depth: int):
            t = time.perf_counter()
            out = base(q, depth)
            spent[0] += (time.perf_counter() - t) * 1000
            return out

        def run(l: float, retrieve) -> RerankResult:
            return rerank_with_availability(
                query_vec=query_vec, retrieve_fn=retrieve, stock=self.stock, k=k,
                n_candidates=self.s.n_candidates, max_candidates=self.s.max_candidates,
                lambda_=l, exclude_ids=exclude)

        t0 = time.perf_counter()
        result = run(lam, timed)
        stage_ms = (time.perf_counter() - t0) * 1000
        # Same survivors ranked by similarity alone: how many picks MMR changed.
        plain = run(1.0, base) if lam < 1.0 else result
        swaps = len(set(result.item_ids) - set(plain.item_ids))

        self.shown.update(result.item_ids)
        return {
            "results": [self.public(i) for i in result.item_ids],
            "trace": {
                "encode_ms": encode_ms,
                "retrieve_ms": spent[0],
                "rerank_ms": max(stage_ms - spent[0], 0.0),
                "total_ms": encode_ms + stage_ms,
                "scope_size": len(scope) if scope is not None else len(self.items),
                "n_retrieved": result.n_retrieved,
                "n_dropped_sold": result.n_dropped_sold,
                "n_widening_rounds": result.n_widening_rounds,
                "final_depth": result.final_candidate_depth,
                "diversity_swaps": swaps,
                "short_result": result.short_result,
                "k": k,
                "lambda": lam,
            },
        }


def _parsed_json(p: ParsedQuery, applied: dict, relaxed: list[str], dropped: Sequence[str]) -> dict:
    return {
        "original": p.original,
        "searched": p.corrected,
        "corrections": [{"typed": a, "used": b} for a, b in p.corrections],
        "filters": [{"field": f, "values": list(v), "phrase": p.matched.get(f, ""),
                     "relaxed": f in relaxed} for f, v in applied.items()],
        "dropped": list(dropped),
    }


def _load_image(data: bytes):
    """Decode and sanity-check an upload. Re-opened after verify() because
    PIL's verify leaves the image unusable."""
    from PIL import Image, UnidentifiedImageError

    if not data:
        raise BadRequest("no image uploaded")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image.thumbnail((1024, 1024))
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise BadRequest(f"not a readable image ({e.__class__.__name__})") from e


def items_from_manifest(manifest, raw_dir: Path) -> list[Item]:
    items = []
    for r in manifest.itertuples(index=False):
        title = r.description or f"{r.colour} {r.category}".strip()
        brand, gender = split_title(r.description or "")
        items.append(Item(str(r.item_id), title, r.category, r.colour, r.usage or "",
                          brand, gender, raw_dir / r.image_path))
    return items
