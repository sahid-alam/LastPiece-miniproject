"""Tests for the experiment runner: replay protocol and D15 scoring."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.eval.runner import StepRecord, bucket_by_stock, content_only, fetch_once, ours, replay
from src.eval.simulation import Step
from src.index.stock import Stock

K = 2


@pytest.fixture
def index(clustered_candidates, retrieve_fn):
    vecs, ids = clustered_candidates
    return SimpleNamespace(search=retrieve_fn, get_vector=lambda i: vecs[ids.index(i)])


@pytest.fixture
def ids(clustered_candidates) -> list[str]:
    return clustered_candidates[1]


def fixed(*lists: list[str]):
    """A system that returns pre-set lists in order, ignoring the stock."""
    it = iter(lists)
    return lambda query_id, stock: next(it)


def run(steps, ids, system, index, relevant=frozenset()):
    return replay(steps, ids, system, lambda q: set(relevant), index.get_vector, K)


def test_sold_item_shown_is_a_miss_and_not_coverage(ids, index):
    """D15: dup_b sold after step 0, so showing it at step 1 earns nothing."""
    steps = [Step("u0", "far", ("dup_b",)), Step("u0", "far", ())]
    system = fixed(["mid", "near"], ["dup_b", "dup_c"])
    r = run(steps, ids, system, index, relevant={"dup_b", "dup_c"})

    # Step 0: 0/2 relevant. Step 1: dup_b sold (miss), dup_c hit -> 1/2.
    assert r.precision_at_k == pytest.approx(0.25)
    # mid, near, dup_c were available when shown; dup_b was not.
    assert r.coverage == pytest.approx(3 / len(ids))


def test_sold_shown_pct_hand_checked(ids, index):
    steps = [Step("u0", "far", ("dup_a", "dup_b")), Step("u0", "far", ())]
    system = fixed(["dup_a", "near"], ["dup_a", "dup_b"])
    r = run(steps, ids, system, index)
    # 4 shown slots; 2 of them (both in step 1) were already sold.
    assert r.sold_shown_pct == pytest.approx(50.0)
    assert [s.n_sold_shown for s in r.steps] == [0, 2]


def test_each_replay_gets_a_fresh_full_stock(ids, index):
    steps = [Step("u0", "far", ("dup_a", "dup_b", "dup_c"))]
    seen: list[int] = []

    def spy(query_id: str, stock: Stock) -> list[str]:
        seen.append(stock.n_available())
        return []

    run(steps, ids, spy, index)
    run(steps, ids, spy, index)
    assert seen == [len(ids), len(ids)]


def test_all_systems_see_identical_steps_and_stock(ids, index):
    steps = [Step("u0", "far", ("dup_a",)), Step("u1", "mid", ("near", "dup_b"))]
    log: dict[str, list] = {"a": [], "b": []}

    def spy(name):
        return lambda q, stock: log[name].append((q, stock.available_ids())) or []

    run(steps, ids, spy("a"), index)
    run(steps, ids, spy("b"), index)
    assert log["a"] == log["b"]
    assert log["a"][1][1] == set(ids) - {"dup_a"}


def test_ours_never_shows_sold_or_query_item(ids, index):
    steps = [Step("u0", "dup_a", ("dup_b",)), Step("u0", "dup_a", ("near",)), Step("u0", "dup_a", ())]
    r = run(steps, ids, ours(index, 0.7, K, 3, len(ids)), index)
    assert r.sold_shown_pct == 0.0
    assert r.short_list_rate == 0.0
    assert all("dup_a" not in s.shown for s in r.steps)


def test_content_only_shows_sold_items(ids, index):
    """No stock filter: that is the baseline's point, and D15 must catch it."""
    steps = [Step("u0", "dup_a", ("dup_b",)), Step("u0", "dup_a", ())]
    r = run(steps, ids, content_only(index, K), index)
    assert r.steps[1].shown == ("dup_b", "dup_c")
    assert "dup_a" not in r.steps[1].shown
    assert r.sold_shown_pct == pytest.approx(25.0)


def test_latency_recorded_per_step(ids, index):
    steps = [Step("u0", "far", ()) for _ in range(3)]
    r = run(steps, ids, content_only(index, K), index)
    assert len(r.steps) == 3
    assert all(s.latency_ms >= 0.0 for s in r.steps)
    assert np.isfinite(r.latency_mean_ms) and np.isfinite(r.latency_p95_ms)


def test_stock_remaining_and_short_lists(ids, index):
    steps = [Step("u0", "far", ("dup_a", "dup_b", "dup_c")), Step("u0", "far", ())]
    r = run(steps, ids, fixed(["near"], ["near", "mid"]), index)
    assert [s.stock_remaining for s in r.steps] == pytest.approx([1.0, 0.5])
    assert r.short_list_rate == pytest.approx(0.5)


def test_after_step_hook_sees_only_the_past(ids, index):
    """The CF baseline (#14) learns via after_step; it must run after the
    step is served, never before."""
    order: list[str] = []

    def system(q, stock):
        order.append(f"serve {q}")
        return []

    system.after_step = lambda st: order.append(f"learn {st.query_id}")
    run([Step("u0", "far", ()), Step("u0", "mid", ())], ids, system, index)
    assert order == ["serve far", "learn far", "serve mid", "learn mid"]


def test_widening_rounds_recorded_for_ours_and_zero_for_baselines(ids, index):
    """Selling the whole near cluster forces ours to widen past depth 3."""
    sold = ("dup_a", "dup_b", "dup_c", "near")
    steps = [Step("u0", "far", sold), Step("u0", "dup_a", ())]
    widen = run(steps, ids, ours(index, 1.0, K, 3, len(ids)), index)
    assert widen.steps[0].n_widening_rounds == 0  # full stock: depth 3 is plenty
    assert widen.steps[1].n_widening_rounds >= 1
    assert len(widen.steps[1].shown) == K
    base = run(steps, ids, content_only(index, K), index)
    assert all(s.n_widening_rounds == 0 for s in base.steps)


def test_no_widening_arm_returns_short_list(ids, index):
    """n_candidates == max_candidates switches C2 off: the depleted query
    gets a short list where the widening arm stays full."""
    steps = [Step("u0", "far", ("dup_a", "dup_b", "dup_c", "near")), Step("u0", "dup_a", ())]
    no_widen = run(steps, ids, ours(index, 1.0, K, 3, 3), index)
    assert len(no_widen.steps[1].shown) < K
    assert no_widen.steps[1].n_widening_rounds == 0


def test_per_step_precision_matches_aggregate(ids, index):
    steps = [Step("u0", "far", ()), Step("u0", "far", ())]
    r = run(steps, ids, fixed(["near", "mid"], ["near", "dup_a"]), index, relevant={"near", "mid"})
    assert [s.precision for s in r.steps] == pytest.approx([1.0, 0.5])
    assert r.precision_at_k == pytest.approx(np.mean([s.precision for s in r.steps]))


def _rec(stock: float, n_shown: int, rounds: int = 0, precision: float = 0.0) -> StepRecord:
    return StepRecord("q", tuple(f"i{j}" for j in range(n_shown)), 0, stock, 1.0, precision, rounds)


def test_bucket_by_stock_hand_checked():
    records = [
        _rec(1.0, 2), _rec(0.85, 2, precision=1.0),     # 80-100%
        _rec(0.5, 1, rounds=1), _rec(0.79, 2, rounds=3),  # 40-80%
        _rec(0.1, 0, rounds=2),                          # under 40%
    ]
    b = bucket_by_stock(records, [0.4, 0.8], k=2)  # unsorted edges accepted
    assert [x.label for x in b] == ["80-100%", "40-80%", "under 40%"]
    assert [x.n_queries for x in b] == [2, 2, 1]
    assert b[0].precision_at_k == pytest.approx(0.5)
    assert b[1].mean_items_returned == pytest.approx(1.5)
    assert b[1].short_list_rate == pytest.approx(0.5)
    assert b[1].mean_widening_rounds == pytest.approx(2.0)
    assert b[2].short_list_rate == pytest.approx(1.0)


def test_bucket_edges_are_half_open_and_empty_buckets_dropped():
    b = bucket_by_stock([_rec(0.8, 2), _rec(0.1, 2)], [0.8, 0.5], k=2)
    assert [(x.label, x.n_queries) for x in b] == [("80-100%", 1), ("under 50%", 1)]


def test_bucket_by_stock_empty():
    assert bucket_by_stock([], [0.5], k=5) == []


def test_fetch_once_skips_sold_and_query_item_and_never_widens(ids, index):
    stock = Stock(ids)
    stock.mark_sold("dup_b")
    out = fetch_once(index, 0.7, K, pool_size=2, depth=len(ids))("dup_a", stock)
    # Survivors in order: dup_c, near, mid, far; the pool keeps the first two.
    assert set(out.item_ids) == {"dup_c", "near"}
    assert out.n_widening_rounds == 0 and not out.short_result


def test_fetch_once_pool_caps_what_mmr_sees(ids, index):
    """pool_size below k gives a short list even with stock left: the cap is real."""
    out = fetch_once(index, 0.7, K, pool_size=1, depth=len(ids))("dup_a", Stock(ids))
    assert out.item_ids == ["dup_b"]
    assert out.short_result


def test_fetch_once_matches_ours_when_mmr_is_off(ids, index):
    """lambda=1 is plain similarity order, so any pool holding the top-k
    survivors gives the same list as the widening loop."""
    stock = Stock(ids)
    for sold in ("dup_b", "dup_c", "near"):
        stock.mark_sold(sold)
    loop = ours(index, 1.0, K, 3, len(ids))("dup_a", stock)
    once = fetch_once(index, 1.0, K, pool_size=len(ids), depth=len(ids))("dup_a", stock)
    assert loop.item_ids == once.item_ids == ["mid", "far"]
    assert loop.n_widening_rounds > 0
