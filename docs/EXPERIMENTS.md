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
| | | | | | |

FAISS search at depth 50 vs 500 (decides D18):

| Machine | depth 50 (ms) | depth 500 (ms) | Stage C, pool 50 (ms) | Stage C, pool 500 (ms) |
|---------|---------------|----------------|-----------------------|------------------------|
| | | | | |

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
