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

## Substitution diagnostics

Evidence that Stage C keeps lists full as stock depletes. Bucket the simulated
session by how much stock remains.

| Stock remaining | Mean items returned (ours) | Mean items returned (no substitution) | Mean widening rounds |
|-----------------|---------------------------|---------------------------------------|----------------------|
| 90-100% | | | |
| 50-70% | | | |
| 20-40% | | | |
| under 20% | | | |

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

**2026-12-03: latency (#15).**
- **Setup:** Apple M1, 16 GB, macOS 27.3, Python 3.12.8, torch 2.14.1; FashionCLIP on CPU, FAISS single-threaded (why: docstring of `_import_faiss()` in `src/index/faiss_index.py`), 44,419 items, alpha=0.5, k=5, n_candidates=50, max_candidates=500, lambda=0.7, seed=42. `scripts/measure_latency.py`: 100 queries (item descriptions as text queries) after 10 warm-up queries, 3 repeats each, so 300 samples per component. Measured with the machine otherwise idle (the other Python jobs were finished before the run).
- **Budget:** end-to-end median 33.8 ms, p95 61.5 ms, about 16x under the 1 s limit. Encoding the query is about 92% of the time; retrieval plus Stage C is under 3 ms at the median. Item-to-item queries skip the encoder entirely.
- **D18 evidence:** depth 500 costs +0.56 ms over depth 50 on FAISS (2.58 -> 3.14) and a 500-item pool costs +1.1 ms in Stage C (0.23 -> 1.34, MMR is O(pool x k)). Fetching 500 on every query would add about 1.7 ms (roughly 5% of the 33.8 ms total). The widening loop it would replace averages 0.42 extra rounds at 90% depletion and costs 3.83 ms in total there, versus about 4.5 ms for always-500, so the two are within a millisecond and both negligible next to encoding. Timing alone therefore does not justify the loop. Note the 500-pool changes what MMR sees, so a simplification should also be checked on ILD/P@5 (not measured here). That check was done on 2026-12-04 and the loop was kept: see "Substitution diagnostics" and D18.
- **Caveats:** single machine, FAISS pinned to one thread by design; the depleted state uses uniformly random sales, not the simulator's sales order.
