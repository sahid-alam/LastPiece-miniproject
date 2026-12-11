"""Measure per-query latency on this machine (issue #15, decides D18).

Usage:
    python scripts/measure_latency.py --config config.yaml
    python scripts/measure_latency.py --n-queries 100 --warmup 10 --repeats 3 --image-queries

Prints markdown rows for the two tables under "## Latency" in
docs/EXPERIMENTS.md. It never writes to that file; paste the rows yourself.

What is timed (time.perf_counter, warm-up queries discarded):
    encode    text query through ClipEncoder on the configured device (CPU)
    search    VectorIndex.search at depth n_candidates and max_candidates
    Stage C   rerank_with_availability over a FIXED precomputed pool, so only
              C1 filter + C3 MMR is measured (full stock, no widening)
    depleted  the real loop (retrieve_fn = index.search) against a stock with
              deplete_fraction sold, so widening rounds actually happen
    total     encode + search(n_candidates) + Stage C(pool n_candidates)
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS torch/faiss OpenMP clash

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402  must initialise OpenMP before faiss

from src.data.dataset import load_manifest  # noqa: E402
from src.encoders.clip_encoder import ClipEncoder  # noqa: E402
from src.eval.timing import Summary, drop_warmup, summarise  # noqa: E402
from src.index.faiss_index import VectorIndex  # noqa: E402
from src.index.stock import Stock  # noqa: E402
from src.rerank.availability import rerank_with_availability  # noqa: E402

MS_PER_S = 1000.0
BYTES_PER_GB = 2**30


def timed_ms(fn: Callable[[], object]) -> tuple[float, object]:
    """Run fn once, return (elapsed ms, its result)."""
    t0 = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t0) * MS_PER_S, out


def sysctl(name: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def machine_description() -> str:
    mem = sysctl("hw.memsize")
    mem_gb = int(mem) / BYTES_PER_GB if mem.isdigit() else 0
    return (f"{sysctl('machdep.cpu.brand_string')}, {mem_gb:.0f} GB, "
            f"{platform.platform()}, Python {platform.python_version()}, torch {torch.__version__}")


def fixed_pool(index: VectorIndex, q: np.ndarray, depth: int) -> Callable:
    """retrieve_fn that ignores the requested depth and returns a precomputed
    pool, so Stage C timing excludes FAISS."""
    pool = index.search(q, depth)
    return lambda _q, _d: pool


def fmt(s: Summary) -> str:
    return f"{s.median:.2f} (mean {s.mean:.2f}, p95 {s.p95:.2f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n-queries", type=int, default=100, help="measured queries after warm-up")
    ap.add_argument("--warmup", type=int, default=10, help="leading queries discarded")
    ap.add_argument("--repeats", type=int, default=3, help="times each query is repeated")
    ap.add_argument("--image-queries", action="store_true", help="also time an image-query encode")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    paths = {k: ROOT / v for k, v in cfg["paths"].items()}
    alpha, seed = cfg["fusion"]["alpha"], cfg["project"]["random_seed"]
    k, n_cand, max_cand = (cfg["retrieval"][x] for x in ("k", "n_candidates", "max_candidates"))
    lam, deplete = cfg["rerank"]["lambda_"], cfg["simulation"]["deplete_fraction"]

    index = VectorIndex.from_embeddings(
        paths["image_embeddings"], paths["text_embeddings"], paths["item_ids"], alpha)
    manifest = load_manifest(paths["manifest"])
    desc = dict(zip(manifest["item_id"], manifest["description"]))
    img_path = dict(zip(manifest["item_id"], manifest["image_path"]))
    all_ids = index.all_item_ids()

    enc = ClipEncoder(cfg["encoder"]["model_name"], device=cfg["encoder"]["device"])
    enc.load()

    rng = np.random.default_rng(seed)
    n_total = args.warmup + args.n_queries
    qids = [i for i in rng.permutation(all_ids) if desc.get(i, "").strip()][:n_total]
    sold = rng.choice(len(all_ids), size=int(deplete * len(all_ids)), replace=False)
    depleted = Stock(all_ids)
    for j in sold:
        depleted.mark_sold(all_ids[j])
    full = Stock(all_ids)

    cols: dict[str, list[float]] = {
        n: [] for n in ("encode", "encode_img", "s50", "s500", "c50", "c500", "dep", "total")}
    rounds: list[int] = []
    short = 0
    kw = dict(k=k, lambda_=lam)

    for qid in qids:
        text = desc[qid]
        for _ in range(args.repeats):
            # Text-only query (alpha=1.0 inside encode_query returns the text
            # vector); the index is still the config-alpha fused one.
            t_enc, q = timed_ms(lambda: enc.encode_query(text=text, alpha=1.0))
            t_s50, _p = timed_ms(lambda: index.search(q, n_cand))
            t_s500, _p = timed_ms(lambda: index.search(q, max_cand))
            r50, r500 = fixed_pool(index, q, n_cand), fixed_pool(index, q, max_cand)
            t_c50, _r = timed_ms(lambda: rerank_with_availability(
                q, r50, full, n_candidates=n_cand, max_candidates=n_cand, **kw))
            t_c500, _r = timed_ms(lambda: rerank_with_availability(
                q, r500, full, n_candidates=max_cand, max_candidates=max_cand, **kw))
            t_dep, res = timed_ms(lambda: rerank_with_availability(
                q, index.search, depleted, n_candidates=n_cand, max_candidates=max_cand, **kw))
            cols["encode"].append(t_enc)
            cols["s50"].append(t_s50)
            cols["s500"].append(t_s500)
            cols["c50"].append(t_c50)
            cols["c500"].append(t_c500)
            cols["dep"].append(t_dep)
            cols["total"].append(t_enc + t_s50 + t_c50)
            rounds.append(res.n_widening_rounds)
            short += res.short_result
            if args.image_queries:
                cols["encode_img"].append(timed_ms(
                    lambda: enc.encode_query(image_path=paths["raw_dir"] / img_path[qid]))[0])

    skip = args.warmup * args.repeats
    S = {n: summarise(drop_warmup(v, skip)) for n, v in cols.items() if v}
    mean_rounds = float(np.mean(drop_warmup(rounds, skip)))
    cpu = sysctl("machdep.cpu.brand_string")

    print(f"Machine: {machine_description()}")
    print(f"Settings: alpha={alpha} k={k} n_candidates={n_cand} max_candidates={max_cand} "
          f"lambda={lam} deplete_fraction={deplete} seed={seed} device={cfg['encoder']['device']} "
          f"faiss threads=1; n_queries={args.n_queries} warmup={args.warmup} repeats={args.repeats} "
          f"(samples/component={S['s50'].n}); catalogue={len(index)}\n")
    print("| Machine | Catalogue size | Encode query (ms) | FAISS search (ms) | Stage C (ms) | Total (ms) |")
    print("|---|---|---|---|---|---|")
    print(f"| {cpu} | {len(index)} | {fmt(S['encode'])} | {fmt(S['s50'])} | "
          f"{fmt(S['c50'])} | {fmt(S['total'])} |\n")
    print("| Machine | depth 50 (ms) | depth 500 (ms) | Stage C, pool 50 (ms) | Stage C, pool 500 (ms) |")
    print("|---|---|---|---|---|")
    print(f"| {cpu} | {fmt(S['s50'])} | {fmt(S['s500'])} | {fmt(S['c50'])} | {fmt(S['c500'])} |\n")
    print(f"Depleted ({deplete:.0%} sold), real widening loop incl. search: {fmt(S['dep'])} ms; "
          f"mean widening rounds {mean_rounds:.2f}; short lists {short}")
    if "encode_img" in S:
        print(f"Image query encode: {fmt(S['encode_img'])} ms")


if __name__ == "__main__":
    main()
