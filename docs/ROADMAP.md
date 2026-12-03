# Completion roadmap (proposal)

**Status:** proposal by Sahid, 2026-12-03. Not agreed yet. The team doc and the
GitHub issues stay the canonical plan and status (see `WORKPLAN.md`). Once
agreed, copy the dates into the team doc and close or open issues to match.

Items are ordered by dependency, not by date. The dates in `WORKPLAN.md`
(final on 28 Oct) are out of date; fill in the real Review 2 / final dates
before assigning due dates.

---

## Where we are

| Done | Evidence |
|---|---|
| Retrieval pipeline on real data (44,419 items, FashionCLIP, FAISS) | PRs #26, #33 |
| Stage C end to end; main comparison table | `EXPERIMENTS.md`, 2026-10-12 |
| Lambda sweep | `EXPERIMENTS.md`, 2026-10-12 |
| Alpha sweep (keep alpha = 0.5; fusion beats either modality) | `EXPERIMENTS.md`, 2026-12-03 |
| Real-data Streamlit demo, Review 1 slides | PRs #32, #33, #12 |

---

## Tier 1: finish what we committed to

These are needed for the report and the final review. Nothing here adds scope.

| # | Task | Issue | Owner | Depends on |
|---|---|---|---|---|
| 1 | **Substitution diagnostics table.** Record `n_widening_rounds` per served query (the `System` callable currently returns only IDs, so `RerankResult` diagnostics are lost before `StepRecord`). Add a "no substitution" arm and bucket both arms by `stock_remaining`. | #17 (closed too early; reopen) | Sahid (C) | none |
| 2 | **Latency table + depth 50 vs 500**, on a named laptop, with repeats and warm-up discarded. Break down encode / search / Stage C. | #15 | **unowned (B)**: Madiha, or Sahid after telling the group | none |
| 3 | **Decide D18** (widening loop vs single fetch of 500) from #2's numbers; update `DECISIONS.md`. | #18 | Sahid (C) | #2 |
| 4 | **D3 modality-gap check**: P@5 for text queries vs item-to-item queries. Trigger: gap > 0.08 means building the dual index is on the table (Tier 3). | #18 | Sahid (C) | none |
| 5 | **Item-CF row** in the main table: density, empty-result rate, sold-shown %. Runner wiring is sketched in `main_rows`. | #14 | Swati (A) | none |
| 6 | **Report plots**: lambda trade-off curve (the key plot), alpha curve, list length vs stock remaining, latency bars. | #19 | Lucky (D) | #1, #2, #5 |
| 7 | **Demo polish** | #20 | Lucky (D) | none |
| 8 | **Report chapters** written from `EXPERIMENTS.md` and `DECISIONS.md` | #21 | everyone | #1–#6 |
| 9 | **Code freeze, final slides, rehearsal** | #13, #22 | everyone | #8 |

Decisions needed for item 1:

- **What "no substitution" means.** Proposed: fetch exactly k, then filter (the
  "filter then fetch" order D5 rejects). This shows the short lists Stage C
  prevents. The alternative, "fetch 50, filter, never widen", is a weaker
  contrast, because 50 candidates rarely drop below 5 survivors until stock is
  nearly gone.
- **The `System` interface change** (returning diagnostics alongside IDs)
  touches `src/eval/runner.py` only. Every system other than ours returns
  zero rounds.

For item 4, the text query is the listing description. It contains the same
category and colour words the relevance rule uses, which flatters text
queries. Record that next to the number.

---

## Tier 2: improvements inside the two objectives

These make the existing claims stronger without adding features. Recommended
order:

| Improvement | Why it matters in the viva | Cost |
|---|---|---|
| **Multi-seed runs (5 seeds, mean ± std)** for the main table and both sweeps | The alpha sweep's top two differ by 0.004 P@5. Without a spread we cannot say which differences are real. | Small: a `--seeds` flag in the runner, then re-runs (~1 min per sweep) |
| **Paired bootstrap on per-query P@5**: ours vs content-only, MMR on vs off | Turns "0.86 vs 0.45" into a claim with a confidence interval. | Small, pure numpy in `src/eval/metrics.py`, unit-testable |
| **Report coverage against its ceiling**, plus one longer session (e.g. 10× queries) | Coverage is the headline metric, but 1,000 × 5 slots caps it at 0.113. A longer run shows whether the gap to content-only grows. | Config override plus one run |
| **Base-CLIP ablation** | Shows whether a fashion-specific encoder matters. Already planned. | Re-encode (~11 min on M1 MPS) plus one main-table run |
| **Exposure by category** (coverage per category) | Shows Stage C spreads exposure across the long tail rather than one category. Still the coverage metric, just broken down. | Small |

---

## Tier 3: scope expansions (need team sign-off)

Each of these goes beyond the two fixed objectives, so none starts without a
group decision. Anything not chosen stays in `FUTURE_WORK.md`.

| Candidate | Recommendation |
|---|---|
| **Small human-judged relevance set** (~100 queries judged by the four of us) | **Recommended if time allows.** It answers the biggest weakness of our evaluation, the label-derived relevance proxy and its overlap with the description text. It costs one weekend. |
| **Dual index** for text queries | Build only if Tier 1 item 4 fires the D3 trigger (gap > 0.08). |
| **Hard category diversity floor** (max 2 of 5 per category) | Not yet. The lambda sweep shows MMR moves ILD from 0.131 to 0.212. Measure category repetition in the top 5 first; build only if it is a visible problem. |
| **Zero-shot tagging for empty descriptions** | Skip. Only 7 of 44,419 items have no description in this dataset. |
| **Session personalisation** | Do not build (`FUTURE_WORK.md`). Mention it in the viva as the natural extension. |

---

## Suggested sequencing

1. **Now, in parallel:** Tier 1 items 1 and 4 (Sahid), 2 (B or Sahid),
   5 (Swati), 7 (Lucky).
2. **Then:** item 3 (D18), multi-seed and bootstrap, then a final re-run of
   the main table and both sweeps with every row present (CF included), so the
   report quotes one consistent set of numbers.
3. **Then:** plots (item 6), report (item 8), freeze and rehearsal (item 9).
4. **Any Tier 3 work** only after step 2 is done, and only if the group agrees.
