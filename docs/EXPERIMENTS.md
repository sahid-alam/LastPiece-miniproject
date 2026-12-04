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

**2026-12-03: modality gap, D3 check (#18).**
- **Gap at alpha=0.5:** P@5 item-to-item 0.856 (reproduces the main table) vs text query 0.826, gap +0.030. The 0.08 trigger does not fire, so the dual index stays in FUTURE_WORK.
- **Gap by alpha:** +0.015 to +0.035 for alpha 0.2 to 0.8, 0.000 at alpha=1.0 (both arms are then the same text-to-text search). It exceeds 0.08 only at alpha=0 (+0.093), an image-only index that a pure-text query cannot match well; that is the modality gap in its raw form, and the fused index is what closes it.
- **Best alpha for text queries:** 0.7 (P@5 0.827), but text P@5 is flat at 0.82 to 0.83 for alpha 0.5 to 1.0, so it is within noise of the config alpha 0.5. No change to config alpha is justified by this.
- **Caveat:** descriptions contain the category and colour words D12 relevance is built from, so text queries are flattered by construction; real shopper queries are shorter and lack brand words. Treat the measured gap as a lower bound.
- **Encode-equivalence:** re-encoding 20 sampled descriptions with ClipEncoder (cpu) gives min cosine 1.000000 against the stored emb_text rows, so using the stored row as the text query is exact. 7 items have empty descriptions; none was a query in this session (0 fallback steps), so the step list is unchanged.
