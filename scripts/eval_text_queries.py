"""D3 modality-gap check: text-query Precision@k vs item-to-item Precision@k.

Owner: Track C (#18). Replay, scoring and Stage C are the existing code; this
file only swaps the query vector.

Usage:
    python scripts/eval_text_queries.py --config config.yaml

What it does:
    1. encode-equivalence check: re-encode a sample of manifest descriptions
       with ClipEncoder and compare to the stored emb_text.npy rows. This
       justifies using the stored row as "the text embedding of the query".
    2. same simulated session as run_experiments.py (one simulate_session call)
    3. at config alpha: item-to-item arm vs text-query arm -> the D3 gap
    4. across fusion.alpha_sweep: both arms per alpha (index changes, the text
       query stays the text vector); ILD always in the config-alpha fused space
    5. print markdown only; EXPERIMENTS.md is filled in by hand.

Caveat to quote with the numbers: descriptions contain the category and colour
words D12 relevance is built from, so a text query is flattered by
construction. Real shopper queries are shorter and lack brand words.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + faiss OpenMP clash on macOS
import torch  # noqa: E402,F401  must initialise OpenMP before faiss (see src/index/faiss_index.py)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_experiments import Row, real_setup, results_table  # noqa: E402
from src.eval.runner import RunResult, ours, replay  # noqa: E402
from src.eval.simulation import simulate_session  # noqa: E402
from src.eval.text_queries import modality_gap, text_query_system  # noqa: E402

EQUIVALENCE_SAMPLE = 20  # enough to see any systematic mismatch, cheap to encode on CPU


def equivalence_check(cfg: dict, item_ids: list[str], text_emb: np.ndarray) -> tuple[float, int]:
    """Min cosine between stored text rows and fresh ClipEncoder output for a
    seeded sample of items with non-empty descriptions. Returns (min, n)."""
    import pandas as pd

    from src.encoders.clip_encoder import ClipEncoder

    manifest = pd.read_csv(cfg["paths"]["manifest"], dtype=str, keep_default_na=False)
    desc = dict(zip(manifest["item_id"], manifest["description"]))
    pos = {iid: i for i, iid in enumerate(item_ids)}
    candidates = [i for i in item_ids if desc.get(i, "").strip()]
    rng = np.random.default_rng(cfg["project"]["random_seed"])
    sample = [candidates[j] for j in rng.choice(len(candidates), EQUIVALENCE_SAMPLE, replace=False)]

    enc = ClipEncoder(cfg["encoder"]["model_name"], "cpu", cfg["encoder"]["batch_size"])
    enc.load()
    fresh = enc.encode_texts([desc[i] for i in sample])
    stored = text_emb[[pos[i] for i in sample]]
    return float(np.min(np.sum(fresh * stored, axis=1))), len(sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed, k, sim = cfg["project"]["random_seed"], cfg["retrieval"]["k"], cfg["simulation"]
    n_cand, max_cand = cfg["retrieval"]["n_candidates"], cfg["retrieval"]["max_candidates"]
    alpha, lam = cfg["fusion"]["alpha"], cfg["rerank"]["lambda_"]

    item_ids, index_at, relevant = real_setup(cfg)
    text_emb = np.load(cfg["paths"]["text_embeddings"])
    row_of = {iid: i for i, iid in enumerate(item_ids)}
    text_vector_of = lambda iid: text_emb[row_of[iid]]  # noqa: E731
    n_empty = int((~text_emb.any(axis=1)).sum())

    min_cos, n_checked = equivalence_check(cfg, item_ids, text_emb)
    print(f"encode-equivalence: min cosine {min_cos:.6f} over {n_checked} items", file=sys.stderr)

    ild_index = index_at(alpha)  # one shared space for every row's ILD
    steps = simulate_session(item_ids, sim["n_users"], sim["queries_per_user"], sim["deplete_fraction"], seed)
    fallback_steps: list[str] = []

    def run(index, text: bool) -> RunResult:
        fallback_steps.clear()
        system = (
            text_query_system(index, text_vector_of, lam, k, n_cand, max_cand, on_fallback=fallback_steps.append)
            if text else ours(index, lam, k, n_cand, max_cand)
        )
        return replay(steps, item_ids, system, relevant, ild_index.get_vector, k)

    rows: list[Row] = []
    results: list[RunResult] = []
    gaps: list[tuple[float, float, float, float, int]] = []
    for a in cfg["fusion"]["alpha_sweep"]:
        print(f"alpha={a}", file=sys.stderr)
        index = index_at(a)
        r_item = run(index, text=False)
        r_text = run(index, text=True)
        rows += [Row("Item-to-item (fused query)", a, lam, lambda: None),
                 Row("Text query (item description)", a, lam, lambda: None)]
        results += [r_item, r_text]
        gaps.append((a, r_item.precision_at_k, r_text.precision_at_k,
                     modality_gap(r_item.precision_at_k, r_text.precision_at_k), len(fallback_steps)))

    main_pair = [i for i, row in enumerate(rows) if row.alpha == alpha]
    best = max(gaps, key=lambda g: g[2])
    ref = next(g for g in gaps if g[0] == alpha)
    trigger = "FIRES" if ref[3] > 0.08 else "does not fire"

    print(f"### D3 modality gap ({len(item_ids)} items, {len(steps)} steps)\n")
    print(f"seed={seed}, k={k}, n_candidates={n_cand}, max_candidates={max_cand}, alpha={alpha}, lambda={lam}, "
          f"n_users={sim['n_users']}, queries_per_user={sim['queries_per_user']}, "
          f"deplete_fraction={sim['deplete_fraction']}, encoder={cfg['encoder']['model_name']}; "
          f"sold items scored per D15; ILD in the alpha={alpha} fused space\n")
    print(f"Encode-equivalence: min cosine {min_cos:.6f} over {n_checked} sampled descriptions "
          f"(ClipEncoder, cpu, vs stored emb_text rows).\n")
    print(f"Items with an empty description (zero text row): {n_empty}; steps that fell back to the fused "
          f"vector at alpha={alpha}: {ref[4]}.\n")
    print(f"At alpha={alpha}:\n")
    print(results_table([rows[i] for i in main_pair], [results[i] for i in main_pair], k))
    print(f"\nGap = P@{k}(item) - P@{k}(text) = {ref[3]:+.3f}; the 0.08 trigger {trigger}.\n")
    print("Alpha sweep, both arms (index changes with alpha, text query stays the text vector):\n")
    print(results_table(rows, results, k))
    print(f"\n| alpha | P@{k} item | P@{k} text | gap | fallback steps |\n|---|---|---|---|---|")
    for a, pi, pt, g, nf in gaps:
        print(f"| {a:g} | {pi:.3f} | {pt:.3f} | {g:+.3f} | {nf} |")
    print(f"\nBest text-query alpha: {best[0]:g} (P@{k} {best[2]:.3f}, gap to item-to-item at that alpha "
          f"{best[3]:+.3f}, gap to item-to-item at alpha={alpha} {modality_gap(ref[1], best[2]):+.3f}).")


if __name__ == "__main__":
    main()
