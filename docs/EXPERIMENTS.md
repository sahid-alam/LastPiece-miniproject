# Experiment log

Append a row every time you measure something. Unlogged results are lost
results, and the Phase 2 report gets written from this file.

Always record the config: seed, alpha, lambda, k, n_candidates, dataset size,
and the simulation settings (n_users, queries_per_user, deplete_fraction).
Sold items are scored per docs/DECISIONS.md D15 in every row.
A number without its settings is not reproducible and cannot go in the report.

---

## Main comparison

Fill this in once the pipeline runs end to end. Same simulated session, same
seed, for every row, or the comparison is meaningless.

| Date | System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency (ms) | Notes |
|------|--------|-------|--------|-----|----------|------|-----|--------------|--------------|-------|
| | Item-based CF | n/a | n/a | | | | | | | record matrix density and empty-result rate |
| | Content-only (image) | 0.0 | n/a | | | | | | | no stock filter, no MMR |
| | Content-only (text) | 1.0 | n/a | | | | | | | |
| | Ours, MMR off | | 1.0 | | | | | | | isolates the availability layer |
| | Ours, full | | 0.7 | | | | | | | |

### 2026-10-12 17:06 (real, main)

real data, 44419 items, 1000 steps; seed=42, k=5, n_candidates=50, max_candidates=500, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=patrickjohncyh/fashion-clip; sold items scored per D15; ILD in the alpha=0.5 fused space

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Content-only (image) | 0 | n/a | 0.448 | 0.058 | 0.946 | 0.179 | 45.5 | 2.35 | 3.52 | 0.0 |
| Content-only (text) | 1 | n/a | 0.469 | 0.058 | 0.946 | 0.123 | 45.3 | 3.01 | 7.12 | 0.0 |
| Ours, MMR off | 0.5 | 1 | 0.866 | 0.099 | 0.911 | 0.131 | 0.0 | 5.43 | 13.28 | 0.0 |
| Ours, full | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 2.39 | 3.04 | 0.0 |

### 2026-12-11 17:13 (real, main)

real data, 44419 items, 1000 steps; seed=42, k=5, n_candidates=50, max_candidates=500, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=patrickjohncyh/fashion-clip; sold items scored per D15; ILD in the alpha=0.5 fused space

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Content-only (image) | 0 | n/a | 0.448 | 0.058 | 0.946 | 0.179 | 45.5 | 2.36 | 3.81 | 0.0 |
| Content-only (text) | 1 | n/a | 0.469 | 0.058 | 0.946 | 0.123 | 45.3 | 2.02 | 2.46 | 0.0 |
| Item-based CF | n/a | n/a | 0.000 | 0.000 | 1.000 | 0.557 | 98.9 | 0.00 | 0.00 | 98.1 |
| Ours, MMR off | 0.5 | 1 | 0.866 | 0.099 | 0.911 | 0.131 | 0.0 | 2.19 | 2.44 | 0.0 |
| Ours, full | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 2.16 | 2.45 | 0.0 |

- Item-based CF: co-occurrence density 4.23e-03 at session end; empty lists 98.1%; sold shown 98.9% of shown slots.

### 2026-12-11 17:47 (real, main)

real data, 44419 items, 1000 steps; seed=42, k=5, n_candidates=50, max_candidates=500, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=openai/clip-vit-base-patch32; sold items scored per D15; ILD in the alpha=0.5 fused space

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Content-only (image) | 0 | n/a | 0.432 | 0.059 | 0.945 | 0.132 | 43.9 | 1.99 | 2.28 | 0.0 |
| Content-only (text) | 1 | n/a | 0.463 | 0.057 | 0.946 | 0.073 | 45.6 | 2.06 | 2.56 | 0.0 |
| Ours, MMR off | 0.5 | 1 | 0.850 | 0.099 | 0.911 | 0.082 | 0.0 | 2.30 | 2.72 | 0.0 |
| Ours, full | 0.5 | 0.7 | 0.846 | 0.101 | 0.908 | 0.100 | 0.0 | 2.29 | 3.16 | 0.0 |

## Alpha sweep (fusion weight)

lambda fixed at 0.7. Looking for where text starts helping and where it starts
hurting.

| alpha | P@5 | Coverage | ILD | Notes |
|-------|-----|----------|-----|-------|
| 0.0 | | | | image only |
| 0.2 | | | | |
| 0.3 | | | | |
| 0.4 | | | | |
| 0.5 | | | | |
| 0.6 | | | | |
| 0.7 | | | | |
| 0.8 | | | | |
| 1.0 | | | | text only |

### 2026-12-03 00:20 (real, alpha)

real data, 44419 items, 1000 steps; seed=42, k=5, n_candidates=50, max_candidates=500, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=patrickjohncyh/fashion-clip; sold items scored per D15; ILD in the alpha=0.5 fused space

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, alpha=0.0 | 0 | 0.7 | 0.785 | 0.101 | 0.909 | 0.226 | 0.0 | 4.24 | 9.46 | 0.0 |
| Ours, alpha=0.2 | 0.2 | 0.7 | 0.813 | 0.101 | 0.909 | 0.199 | 0.0 | 4.00 | 7.40 | 0.0 |
| Ours, alpha=0.3 | 0.3 | 0.7 | 0.831 | 0.101 | 0.909 | 0.182 | 0.0 | 4.20 | 7.55 | 0.0 |
| Ours, alpha=0.4 | 0.4 | 0.7 | 0.847 | 0.101 | 0.909 | 0.167 | 0.0 | 4.29 | 8.20 | 0.0 |
| Ours, alpha=0.5 | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 4.40 | 7.95 | 0.0 |
| Ours, alpha=0.6 | 0.6 | 0.7 | 0.860 | 0.101 | 0.909 | 0.155 | 0.0 | 2.67 | 3.26 | 0.0 |
| Ours, alpha=0.7 | 0.7 | 0.7 | 0.852 | 0.101 | 0.909 | 0.157 | 0.0 | 2.85 | 4.11 | 0.0 |
| Ours, alpha=0.8 | 0.8 | 0.7 | 0.840 | 0.101 | 0.909 | 0.161 | 0.0 | 2.56 | 3.01 | 0.0 |
| Ours, alpha=1.0 | 1 | 0.7 | 0.820 | 0.100 | 0.910 | 0.172 | 0.0 | 20.08 | 12.37 | 0.0 |

## Lambda sweep (diversity dial)

alpha fixed at the best value from above. This is the precision/diversity
trade-off curve, and it is the most important plot in the report.

| lambda | P@5 | Coverage | ILD | Notes |
|--------|-----|----------|-----|-------|
| 1.0 | | | | MMR off |
| 0.9 | | | | |
| 0.8 | | | | |
| 0.7 | | | | |
| 0.6 | | | | |
| 0.5 | | | | |
| 0.4 | | | | |
| 0.3 | | | | |

### 2026-10-12 17:26 (real, lambda)

real data, 44419 items, 1000 steps; seed=42, k=5, n_candidates=50, max_candidates=500, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=patrickjohncyh/fashion-clip; sold items scored per D15; ILD in the alpha=0.5 fused space

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, lambda=0.3 | 0.5 | 0.3 | 0.810 | 0.100 | 0.909 | 0.212 | 0.0 | 4.61 | 13.42 | 0.0 |
| Ours, lambda=0.4 | 0.5 | 0.4 | 0.819 | 0.100 | 0.910 | 0.208 | 0.0 | 3.99 | 10.24 | 0.0 |
| Ours, lambda=0.5 | 0.5 | 0.5 | 0.829 | 0.101 | 0.908 | 0.195 | 0.0 | 3.65 | 9.09 | 0.0 |
| Ours, lambda=0.6 | 0.5 | 0.6 | 0.846 | 0.102 | 0.907 | 0.173 | 0.0 | 3.08 | 5.76 | 0.0 |
| Ours, lambda=0.7 | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 2.85 | 5.21 | 0.0 |
| Ours, lambda=0.8 | 0.5 | 0.8 | 0.861 | 0.100 | 0.910 | 0.147 | 0.0 | 2.51 | 3.48 | 0.0 |
| Ours, lambda=0.9 | 0.5 | 0.9 | 0.865 | 0.100 | 0.910 | 0.138 | 0.0 | 2.21 | 2.93 | 0.0 |
| Ours, lambda=1.0 | 0.5 | 1 | 0.866 | 0.099 | 0.911 | 0.131 | 0.0 | 2.52 | 3.20 | 0.0 |

## Modality gap (D3)

Text-query P@5 vs item-to-item P@5, for the D3 trigger (gap > ~0.08 puts the dual index on the table). Produced by `scripts/eval_text_queries.py` (#18); same simulated session and replay as the main comparison. The text query is the query item's own description embedding (a row of emb_text.npy; verified equal to re-encoding the description). Stage C is identical for both arms, exclude_ids=[query_id].

real data, 44419 items, 1000 steps; seed=42, k=5, n_candidates=50, max_candidates=500, alpha=0.5, lambda=0.7, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=patrickjohncyh/fashion-clip; sold items scored per D15; ILD in the alpha=0.5 fused space

At alpha=0.5:

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Item-to-item (fused query) | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 3.11 | 5.49 | 0.0 |
| Text query (item description) | 0.5 | 0.7 | 0.826 | 0.098 | 0.912 | 0.173 | 0.0 | 4.14 | 7.59 | 0.0 |


Gap = P@5(item) - P@5(text) = +0.030; the 0.08 trigger does not fire.

Both arms across fusion.alpha_sweep (the index changes with alpha; the text query stays the text vector; ILD always in the alpha=0.5 space):

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| Item-to-item (fused query) | 0 | 0.7 | 0.785 | 0.101 | 0.909 | 0.226 | 0.0 | 4.12 | 7.57 | 0.0 |
| Text query (item description) | 0 | 0.7 | 0.693 | 0.087 | 0.929 | 0.259 | 0.0 | 4.56 | 10.56 | 0.0 |
| Item-to-item (fused query) | 0.2 | 0.7 | 0.813 | 0.101 | 0.909 | 0.199 | 0.0 | 6.95 | 13.91 | 0.0 |
| Text query (item description) | 0.2 | 0.7 | 0.796 | 0.092 | 0.922 | 0.193 | 0.0 | 5.12 | 12.89 | 0.0 |
| Item-to-item (fused query) | 0.3 | 0.7 | 0.831 | 0.101 | 0.909 | 0.182 | 0.0 | 2.83 | 5.44 | 0.0 |
| Text query (item description) | 0.3 | 0.7 | 0.809 | 0.095 | 0.918 | 0.183 | 0.0 | 3.66 | 8.20 | 0.0 |
| Item-to-item (fused query) | 0.4 | 0.7 | 0.847 | 0.101 | 0.909 | 0.167 | 0.0 | 3.17 | 5.64 | 0.0 |
| Text query (item description) | 0.4 | 0.7 | 0.818 | 0.097 | 0.915 | 0.177 | 0.0 | 3.37 | 5.82 | 0.0 |
| Item-to-item (fused query) | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 3.11 | 5.49 | 0.0 |
| Text query (item description) | 0.5 | 0.7 | 0.826 | 0.098 | 0.912 | 0.173 | 0.0 | 4.14 | 7.59 | 0.0 |
| Item-to-item (fused query) | 0.6 | 0.7 | 0.860 | 0.101 | 0.909 | 0.155 | 0.0 | 4.79 | 10.99 | 0.0 |
| Text query (item description) | 0.6 | 0.7 | 0.825 | 0.100 | 0.910 | 0.171 | 0.0 | 3.70 | 6.03 | 0.0 |
| Item-to-item (fused query) | 0.7 | 0.7 | 0.852 | 0.101 | 0.909 | 0.157 | 0.0 | 3.04 | 4.78 | 0.0 |
| Text query (item description) | 0.7 | 0.7 | 0.827 | 0.100 | 0.909 | 0.169 | 0.0 | 3.90 | 7.29 | 0.0 |
| Item-to-item (fused query) | 0.8 | 0.7 | 0.840 | 0.101 | 0.909 | 0.161 | 0.0 | 3.12 | 4.97 | 0.0 |
| Text query (item description) | 0.8 | 0.7 | 0.825 | 0.100 | 0.909 | 0.169 | 0.0 | 2.66 | 3.83 | 0.0 |
| Item-to-item (fused query) | 1 | 0.7 | 0.820 | 0.100 | 0.910 | 0.172 | 0.0 | 2.66 | 3.62 | 0.0 |
| Text query (item description) | 1 | 0.7 | 0.820 | 0.100 | 0.910 | 0.172 | 0.0 | 3.52 | 5.69 | 0.0 |

| alpha | P@5 item | P@5 text | gap | fallback steps |
|---|---|---|---|---|
| 0 | 0.785 | 0.693 | +0.093 | 0 |
| 0.2 | 0.813 | 0.796 | +0.018 | 0 |
| 0.3 | 0.831 | 0.809 | +0.022 | 0 |
| 0.4 | 0.847 | 0.818 | +0.029 | 0 |
| 0.5 | 0.856 | 0.826 | +0.030 | 0 |
| 0.6 | 0.860 | 0.825 | +0.035 | 0 |
| 0.7 | 0.852 | 0.827 | +0.025 | 0 |
| 0.8 | 0.840 | 0.825 | +0.015 | 0 |
| 1 | 0.820 | 0.820 | +0.000 | 0 |

Caveat: descriptions contain the category and colour words that D12 relevance is defined from (e.g. "Turtle Check Men Navy Blue Shirt" -> Shirts / Navy Blue), so these text queries are flattered by construction. Real shopper queries are shorter and lack brand words, so the true gap is probably larger than measured here.

## Substitution diagnostics

Evidence that Stage C keeps lists full as stock depletes, and the data for
D18 (widening loop vs fetching once). Produced by
`python scripts/eval_substitution.py`, which replays the main-comparison
session and buckets it by how much stock remains.

### 2026-12-04 22:47 (real, D18 widening vs fetch once)

real data, 44419 items, 1000 steps; seed=42, k=5, alpha=0.5, lambda=0.7, n_users=200, queries_per_user=5, deplete_fraction=0.9, encoder=patrickjohncyh/fashion-clip; sold items scored per D15; ILD in the same fused space

| System | alpha | lambda | P@5 | Coverage | Gini | ILD | Sold shown % | Latency mean (ms) | Latency p95 (ms) | Short lists % |
|---|---|---|---|---|---|---|---|---|---|---|
| No over-fetch (depth 6) | 0.5 | 0.7 | 0.484 | 0.057 | 0.946 | 0.111 | 0.0 | 2.18 | 2.62 | 82.5 |
| No widening (depth 50) | 0.5 | 0.7 | 0.850 | 0.100 | 0.909 | 0.157 | 0.0 | 2.30 | 2.72 | 1.9 |
| Widening loop (50 to 500), current | 0.5 | 0.7 | 0.856 | 0.101 | 0.908 | 0.158 | 0.0 | 2.38 | 2.92 | 0.0 |
| Fetch 500 once, MMR pool 50 | 0.5 | 0.7 | 0.852 | 0.101 | 0.908 | 0.163 | 0.0 | 2.82 | 3.35 | 0.0 |
| Fetch 500 once, MMR pool 500 | 0.5 | 0.7 | 0.851 | 0.101 | 0.908 | 0.164 | 0.0 | 3.49 | 4.73 | 0.0 |

By stock remaining:

| System | Stock remaining | Queries | Mean items returned | Short lists % | Mean widening rounds | P@5 |
|---|---|---|---|---|---|---|
| No over-fetch (depth 6) | 80-100% | 223 | 4.48 | 41.7 | 0.00 | 0.805 |
| No over-fetch (depth 6) | 60-80% | 222 | 3.41 | 82.9 | 0.00 | 0.618 |
| No over-fetch (depth 6) | 40-60% | 222 | 2.42 | 98.2 | 0.00 | 0.430 |
| No over-fetch (depth 6) | 20-40% | 222 | 1.51 | 98.6 | 0.00 | 0.259 |
| No over-fetch (depth 6) | under 20% | 111 | 0.72 | 100.0 | 0.00 | 0.132 |
| No widening (depth 50) | 80-100% | 223 | 5.00 | 0.0 | 0.00 | 0.890 |
| No widening (depth 50) | 60-80% | 222 | 5.00 | 0.0 | 0.00 | 0.871 |
| No widening (depth 50) | 40-60% | 222 | 5.00 | 0.0 | 0.00 | 0.846 |
| No widening (depth 50) | 20-40% | 222 | 5.00 | 0.0 | 0.00 | 0.831 |
| No widening (depth 50) | under 20% | 111 | 4.66 | 17.1 | 0.00 | 0.777 |
| Widening loop (50 to 500), current | 80-100% | 223 | 5.00 | 0.0 | 0.00 | 0.890 |
| Widening loop (50 to 500), current | 60-80% | 222 | 5.00 | 0.0 | 0.00 | 0.871 |
| Widening loop (50 to 500), current | 40-60% | 222 | 5.00 | 0.0 | 0.00 | 0.846 |
| Widening loop (50 to 500), current | 20-40% | 222 | 5.00 | 0.0 | 0.00 | 0.831 |
| Widening loop (50 to 500), current | under 20% | 111 | 5.00 | 0.0 | 0.19 | 0.827 |
| Fetch 500 once, MMR pool 50 | 80-100% | 223 | 5.00 | 0.0 | 0.00 | 0.890 |
| Fetch 500 once, MMR pool 50 | 60-80% | 222 | 5.00 | 0.0 | 0.00 | 0.872 |
| Fetch 500 once, MMR pool 50 | 40-60% | 222 | 5.00 | 0.0 | 0.00 | 0.844 |
| Fetch 500 once, MMR pool 50 | 20-40% | 222 | 5.00 | 0.0 | 0.00 | 0.830 |
| Fetch 500 once, MMR pool 50 | under 20% | 111 | 5.00 | 0.0 | 0.00 | 0.798 |
| Fetch 500 once, MMR pool 500 | 80-100% | 223 | 5.00 | 0.0 | 0.00 | 0.890 |
| Fetch 500 once, MMR pool 500 | 60-80% | 222 | 5.00 | 0.0 | 0.00 | 0.870 |
| Fetch 500 once, MMR pool 500 | 40-60% | 222 | 5.00 | 0.0 | 0.00 | 0.841 |
| Fetch 500 once, MMR pool 500 | 20-40% | 222 | 5.00 | 0.0 | 0.00 | 0.829 |
| Fetch 500 once, MMR pool 500 | under 20% | 111 | 5.00 | 0.0 | 0.00 | 0.796 |

## Latency

Measured on an actual laptop, CPU only. Name the machine.

| Machine | Catalogue size | Encode query (ms) | FAISS search (ms) | Stage C (ms) | Total (ms) |
|---------|----------------|-------------------|-------------------|--------------|------------|
| Apple M1, 16 GB, macOS, CPU only | 44,419 | 30.95 (mean 36.93, p95 57.62) | 2.58 (mean 3.02, p95 5.94) | 0.23 (mean 0.32, p95 0.69) | 33.81 (mean 40.27, p95 61.52) |

Cells are median (mean, p95) in ms. Encode is a text query (FashionCLIP, device cpu); an image query encodes in 53.14 (mean 60.70, p95 97.19) ms. Total = encode + search(50) + Stage C(pool 50).

FAISS search at depth 50 vs 500 (decides D18):

| Machine | depth 50 (ms) | depth 500 (ms) | Stage C, pool 50 (ms) | Stage C, pool 500 (ms) |
|---------|---------------|----------------|-----------------------|------------------------|
| Apple M1, 16 GB, macOS, CPU only | 2.58 (mean 3.02, p95 5.94) | 3.14 (mean 3.61, p95 5.66) | 0.23 (mean 0.32, p95 0.69) | 1.34 (mean 1.65, p95 2.82) |

Stage C columns use a fixed precomputed pool and a full stock, so only C1 filter + C3 MMR is timed. Realistic depleted state (90% of the catalogue sold, seeded): the real widening loop including its searches takes 3.83 (mean 4.33, p95 7.89) ms with a mean of 0.42 widening rounds and 0 short lists. Reproduce with `python scripts/measure_latency.py --n-queries 100 --warmup 10 --repeats 3 --image-queries`.

## Observations

Free text. Anything surprising, anything that looks wrong, anything you want to
explain in the viva. Date each entry.

**2026-10-12: first real run (Sahid).**
- **Encoding:** all 44,419 items, FashionCLIP on Apple M1 (16 GB), `--device mps`: 10.9 min at 67.8 items/s. 0 unreadable images, 7 empty descriptions.
- **Coverage has a ceiling:** 1000 queries x k=5 = 5000 slots for 44,419 items, so the maximum possible coverage is 0.113. Ours full reaches 0.101 (about 89% of the ceiling) vs 0.058 for content-only (about 51%). Read coverage against that ceiling, not against 1.0. The same structural limit keeps Gini high for every system.
- **The P@5 gap is mostly the availability layer.** Content-only shows about 45% sold items, which D15 scores as misses. Our 0.86 vs their 0.45 is the cost of ignoring stock, which is the claim this project makes.
- **MMR at lambda=0.7 is a small effect here:** ILD 0.131 -> 0.158, P@5 0.866 -> 0.856. The lambda sweep (#17) will show the full trade-off curve.
- **Latency:** every system is far under the 1 s budget (p95 at most 13 ms for search + Stage C; a text query encode adds about 35 ms after warm-up). "Ours, MMR off" mean 5.4 ms vs "full" 2.4 ms is almost certainly warm-up/order noise, not MMR being faster. #15 measures this properly with repeats.
- **Short lists:** 0% for ours even at 90% depletion. Substitution kept every list full, but the widening-round counts aren't recorded yet (see #17).

**2026-12-03: alpha sweep, real data (Sahid, #17).**
- **Fusion beats either modality alone.** P@5 rises from 0.785 (image only) to a peak of 0.856–0.860 at alpha 0.5–0.6, then falls to 0.820 (text only). Neither encoder alone is the best ranker, which supports one fused vector per item (D3).
- **Keep alpha = 0.5.** alpha=0.6 is +0.004 P@5, from one seed and 1000 lists, which is well inside the noise. Moving it would also mean re-running the main table and the lambda sweep, both done at 0.5. Not worth it on this evidence.
- **Coverage does not move with alpha** (0.100–0.101 everywhere, against the 0.113 ceiling). Alpha changes *which* items are shown, not *how many*. Coverage is driven by the availability layer, as the main table already showed.
- **Relevance-proxy caveat.** Descriptions contain the category and colour words that D12 relevance is built from ("Turtle Check Men Navy Blue Shirt" -> Shirts / Navy Blue), so text-heavy alpha is favoured by construction. Text only still loses to fusion, so the leak does not decide the result, but it is a limitation to state in the report.
- **ILD across this sweep is measured in the alpha=0.5 space**, not each row's own space. The higher ILD at alpha=0 (0.226) partly reflects that mismatch, so do not read it as "image-only is more diverse".
- **alpha=1.0 latency mean 20.1 ms > p95 12.4 ms** means one large outlier (probably the index rebuild or GC). It is noise, not a property of text-only retrieval. #15 measures latency properly with repeats.
- **This does not settle D3's modality-gap trigger.** All queries here are item-to-item. The text-query vs item-query check is #18.

**2026-12-04: substitution diagnostics and D18 (Sahid).**
- **Setup:** `scripts/eval_substitution.py`, same session and config as the main comparison (seed 42, alpha 0.5, lambda 0.7). One seed only.
- **Over-fetching is what keeps lists full.** Fetching only k+1 gives short lists 82.5% of the time and P@5 0.484. Depth 50 alone fixes almost all of it (1.9% short lists, P@5 0.850).
- **Widening only matters at the end, and there it matters.** Below 20% stock, depth 50 without widening gives 17.1% short lists and P@5 0.777. The loop gives 0% and 0.827, with 0.19 widening rounds per query on average. Above 20% stock it never widens, so the loop costs nothing there.
- **Fetching 500 once is no better.** It keeps lists full too, but P@5 is lower: 0.852 with an MMR pool of 50 and 0.851 with all 500, against 0.856 for the loop. It is also slower (mean 2.82 and 3.49 ms vs 2.38 ms). ILD is slightly higher (0.163-0.164 vs 0.158).
- **The gap is significant in the depleted state on this session.** Paired over the same queries, loop minus fetch-once (pool 50) P@5 is +0.029 below 20% stock (95% bootstrap CI +0.013 to +0.047, 20 of 111 queries differ) and +0.004 overall (CI +0.001 to +0.006).
- **Why the loop wins late:** when most stock has sold, the loop hands MMR only the few survivors from the top 50, which are all close to the query. Fetching once hands MMR survivors from as deep as rank 500, so MMR trades relevance for variety. The loop therefore shrinks MMR's pool as stock runs out, without a separate setting.
- **This contradicts the #15 recommendation to drop the loop.** That was a timing-only judgement; with quality measured, the loop is both more accurate and faster.

**2026-12-03: modality gap, D3 check (#18).**
- **Gap at alpha=0.5:** P@5 item-to-item 0.856 (reproduces the main table) vs text query 0.826, gap +0.030. The 0.08 trigger does not fire, so the dual index stays in FUTURE_WORK.
- **Gap by alpha:** +0.015 to +0.035 for alpha 0.2 to 0.8, 0.000 at alpha=1.0 (both arms are then the same text-to-text search). It exceeds 0.08 only at alpha=0 (+0.093), an image-only index that a pure-text query cannot match well; that is the modality gap in its raw form, and the fused index is what closes it.
- **Best alpha for text queries:** 0.7 (P@5 0.827), but text P@5 is flat at 0.82 to 0.83 for alpha 0.5 to 1.0, so it is within noise of the config alpha 0.5. No change to config alpha is justified by this.
- **Caveat:** descriptions contain the category and colour words D12 relevance is built from, so text queries are flattered by construction; real shopper queries are shorter and lack brand words. Treat the measured gap as a lower bound.
- **Encode-equivalence:** re-encoding 20 sampled descriptions with ClipEncoder (cpu) gives min cosine 1.000000 against the stored emb_text rows, so using the stored row as the text query is exact. 7 items have empty descriptions; none was a query in this session (0 fallback steps), so the step list is unchanged.

**2026-12-03: latency (#15).**
- **Setup:** Apple M1, 16 GB, macOS 27.3, Python 3.12.8, torch 2.14.1; FashionCLIP on CPU, FAISS single-threaded (why: docstring of `_import_faiss()` in `src/index/faiss_index.py`), 44,419 items, alpha=0.5, k=5, n_candidates=50, max_candidates=500, lambda=0.7, seed=42. `scripts/measure_latency.py`: 100 queries (item descriptions as text queries) after 10 warm-up queries, 3 repeats each, so 300 samples per component. Measured with the machine otherwise idle (the other Python jobs were finished before the run).
- **Budget:** end-to-end median 33.8 ms, p95 61.5 ms, about 16x under the 1 s limit. Encoding the query is about 92% of the time; retrieval plus Stage C is under 3 ms at the median. Item-to-item queries skip the encoder entirely.
- **D18 evidence:** depth 500 costs +0.56 ms over depth 50 on FAISS (2.58 -> 3.14) and a 500-item pool costs +1.1 ms in Stage C (0.23 -> 1.34, MMR is O(pool x k)). Fetching 500 on every query would add about 1.7 ms (roughly 5% of the 33.8 ms total). The widening loop it would replace averages 0.42 extra rounds at 90% depletion and costs 3.83 ms in total there, versus about 4.5 ms for always-500, so the two are within a millisecond and both negligible next to encoding. Timing alone therefore does not justify the loop. Note the 500-pool changes what MMR sees, so a simplification should also be checked on ILD/P@5 (not measured here). That check was done on 2026-12-04 and the loop was kept: see "Substitution diagnostics" and D18.
- **Caveats:** single machine, FAISS pinned to one thread by design; the depleted state uses uniformly random sales, not the simulator's sales order.

**2026-12-11: item-based CF baseline (#14).**
- **Setup:** `src/baselines/item_cf.py`, co-occurrence of items in the same user's history (views = each step's query item, purchases = each step's `sold_after`, attributed to that step's user per D16). It learns online and only from steps already served (`after_step`), with no popularity or content fallback and no stock filter, like the content-only rows. Same session, seed and D15 scoring as every other row (2026-12-11 17:13 table above).
- **Result:** P@5 0.000 and coverage 0.000. 98.1% of queries get an empty list, because the viewed item has never appeared in an earlier history. In the 1.9% that get a list, 98.9% of shown slots are already sold: the only items that share a history with others are purchases, and a purchased unit is gone (P1).
- **Density:** 4.23e-03 of the 44,419 x 44,419 co-occurrence matrix is non-zero at session end, and almost all of that mass connects sold items to each other.
- **Reading:** this is the structural claim, measured. Purchase-based item CF has nothing to recommend for a single-unit catalogue, and the little it learns points at stock that no longer exists. The ILD of 0.557 and the 0.00 ms latency are artefacts of near-empty lists and should not be read as results.
- **Other rows reproduce the 2026-10-12 table to three decimals**, so the session is unchanged.

**2026-12-11: base CLIP vs FashionCLIP (#16).**
- **Setup:** whole catalogue re-encoded with `openai/clip-vit-base-patch32`, the general model FashionCLIP was fine-tuned from (`scripts/encode_catalogue.py`, config copy in `data/processed/base_clip/`, gitignored). Same session, seed, scoring and settings. See the 17:47 table above, against the 17:13 FashionCLIP table.

| System | P@5 FashionCLIP | P@5 base CLIP | Coverage FashionCLIP | Coverage base CLIP |
|---|---|---|---|---|
| Content-only (image) | 0.448 | 0.432 | 0.058 | 0.059 |
| Content-only (text) | 0.469 | 0.463 | 0.058 | 0.057 |
| Ours, MMR off | 0.866 | 0.850 | 0.099 | 0.099 |
| Ours, full | 0.856 | 0.846 | 0.101 | 0.101 |

- **Result:** FashionCLIP is ahead by 0.006 to 0.016 P@5 on every row. Coverage is the same to three decimals.
- **Reading:** the fashion-tuned encoder buys a small, consistent precision gain from one seed. Almost all of the gap between the baselines and the pipeline comes from Stage C (about +0.39 P@5 and +0.04 coverage under either encoder), not from the choice of encoder. Our relevance rule uses the dataset's own article type, colour and usage labels, which a general model already separates well on clean studio photos. A harder relevance rule or real resale photos could widen the gap; that is untested.
- **ILD is not comparable across the two tables.** Each run measures ILD in its own encoder's space, and base CLIP's space is more tightly clustered: 0.100 vs 0.158 for the full pipeline. Compare ILD only within a table.
- **Decision unchanged:** FashionCLIP stays the default (D8). The ablation D8 planned is now run. It costs nothing extra at query time and is ahead on every row.
