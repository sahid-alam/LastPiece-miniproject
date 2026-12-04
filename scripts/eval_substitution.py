"""D18: is progressive widening (C2) worth a loop? Compare it with fetching once.

Owner: Track C. Wiring only; the arms are built in src/eval/runner.py and
replayed on the same simulated session as the main comparison.

Usage:
    python scripts/eval_substitution.py                 # real data, appends to EXPERIMENTS.md
    python scripts/eval_substitution.py --synthetic     # plumbing check, prints only

Arms, all at config alpha and lambda:
    - no over-fetch        ours(n_candidates=k+1, max_candidates=k+1)
    - no widening          ours(n_candidates, max_candidates=n_candidates)
    - widening loop        ours(n_candidates, max_candidates)            (current C2)
    - fetch once, pool N   fetch_once(pool=n_candidates, depth=max_candidates)  (D18 as written)
    - fetch once, pool max fetch_once(pool=max_candidates, depth=max_candidates) (MMR sees all)

Prints the usual results table, then the same arms bucketed by how much of the
catalogue was still for sale, which is where the arms can differ.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_experiments import (  # noqa: E402  scripts/ is on the path when run directly
    NumpyIndex,
    Row,
    append_to_experiments,
    real_setup,
    results_table,
    synthetic_catalogue,
    synthetic_relevance,
)
from src.eval.runner import RunResult, bucket_by_stock, fetch_once, ours, replay  # noqa: E402
from src.eval.simulation import simulate_session  # noqa: E402

SECTION = "## Substitution diagnostics"
# Lower bounds of the stock-remaining buckets. Depletion stops at 90% sold, so
# the last bucket holds the 10-20% state widening exists for.
BUCKET_EDGES = [0.8, 0.6, 0.4, 0.2]


def arms(cfg: dict, index) -> list[Row]:
    k = cfg["retrieval"]["k"]
    n, mx = cfg["retrieval"]["n_candidates"], cfg["retrieval"]["max_candidates"]
    a, lam = cfg["fusion"]["alpha"], cfg["rerank"]["lambda_"]
    return [
        Row(f"No over-fetch (depth {k + 1})", a, lam, lambda: ours(index, lam, k, k + 1, k + 1)),
        Row(f"No widening (depth {n})", a, lam, lambda: ours(index, lam, k, n, n)),
        Row(f"Widening loop ({n} to {mx}), current", a, lam, lambda: ours(index, lam, k, n, mx)),
        Row(f"Fetch {mx} once, MMR pool {n}", a, lam, lambda: fetch_once(index, lam, k, n, mx)),
        Row(f"Fetch {mx} once, MMR pool {mx}", a, lam, lambda: fetch_once(index, lam, k, mx, mx)),
    ]


def bucket_table(rows: list[Row], results: list[RunResult], k: int) -> str:
    lines = [
        f"| System | Stock remaining | Queries | Mean items returned | Short lists % "
        f"| Mean widening rounds | P@{k} |",
        "|---|---|---|---|---|---|---|",
    ]
    for row, r in zip(rows, results):
        for b in bucket_by_stock(r.steps, BUCKET_EDGES, k):
            lines.append(
                f"| {row.name} | {b.label} | {b.n_queries} | {b.mean_items_returned:.2f} "
                f"| {100 * b.short_list_rate:.1f} | {b.mean_widening_rounds:.2f} | {b.precision_at_k:.3f} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed, k, sim = cfg["project"]["random_seed"], cfg["retrieval"]["k"], cfg["simulation"]

    if args.synthetic:
        item_ids, vecs, attrs = synthetic_catalogue(seed)
        index = NumpyIndex(vecs, item_ids)
        relevant = synthetic_relevance(item_ids, attrs, cfg["evaluation"]["relevance"]["min_secondary_matches"])
    else:
        item_ids, index_at, relevant = real_setup(cfg)
        index = index_at(cfg["fusion"]["alpha"])

    rows = arms(cfg, index)
    steps = simulate_session(item_ids, sim["n_users"], sim["queries_per_user"], sim["deplete_fraction"], seed)
    results = []
    for row in rows:
        print(f"replaying {len(steps)} steps: {row.name}", file=sys.stderr)
        results.append(replay(steps, item_ids, row.build(), relevant, index.get_vector, k))

    mode = "synthetic" if args.synthetic else "real"
    config_line = (
        f"{mode} data, {len(item_ids)} items, {len(steps)} steps; seed={seed}, k={k}, "
        f"alpha={cfg['fusion']['alpha']}, lambda={cfg['rerank']['lambda_']}, "
        f"n_users={sim['n_users']}, queries_per_user={sim['queries_per_user']}, "
        f"deplete_fraction={sim['deplete_fraction']}, "
        f"encoder={'n/a' if args.synthetic else cfg['encoder']['model_name']}; "
        f"sold items scored per D15; ILD in the same fused space"
    )
    block = (
        f"### {dt.datetime.now():%Y-%m-%d %H:%M} ({mode}, D18 widening vs fetch once)\n\n"
        f"{config_line}\n\n{results_table(rows, results, k)}\n\n"
        f"By stock remaining:\n\n{bucket_table(rows, results, k)}\n"
    )
    print(block)
    if not args.synthetic:
        append_to_experiments(SECTION, block)
        print("appended to docs/EXPERIMENTS.md", file=sys.stderr)


if __name__ == "__main__":
    main()
