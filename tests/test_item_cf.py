"""Item-based CF baseline: co-occurrence counts, tie order, the empty list,
density, and that replay only ever feeds it the past."""

import numpy as np

from src.baselines.item_cf import ItemCFBaseline, item_cf_system
from src.eval.runner import replay
from src.eval.simulation import Step


def test_recommends_by_co_occurrence_then_id():
    cf = ItemCFBaseline()
    cf.observe("u1", ["a", "b", "c"])
    cf.observe("u2", ["a", "c"])
    cf.observe("u3", ["a", "d"])
    # c co-occurs with a for two users; b and d once each, tie broken by id.
    assert cf.recommend("a", k=3) == ["c", "b", "d"]
    assert cf.recommend("a", k=1) == ["c"]


def test_never_recommends_the_query_item():
    cf = ItemCFBaseline()
    cf.observe("u1", ["a", "b"])
    cf.observe("u1", ["a"])  # repeated view of the same item
    assert cf.recommend("a") == ["b"]


def test_unseen_item_gets_an_empty_list_not_a_fallback():
    cf = ItemCFBaseline()
    cf.observe("u1", ["a", "b"])
    assert cf.recommend("zzz") == []


def test_density_counts_directed_nonzero_pairs():
    cf = ItemCFBaseline()
    cf.observe("u1", ["a", "b"])  # a-b and b-a
    assert cf.density(4) == 2 / (4 * 3)
    assert ItemCFBaseline().density(4) == 0.0


def test_replay_feeds_only_the_past():
    # Step 2 queries "b". If CF had seen step 2's own interactions before
    # serving it, the u2 history (b, c) would make it recommend "c".
    steps = [
        Step(user_id="u1", query_id="a", sold_after=("b",)),
        Step(user_id="u2", query_id="b", sold_after=("c",)),
    ]
    ids = ["a", "b", "c"]
    system = item_cf_system(ItemCFBaseline(), k=2)
    result = replay(steps, ids, system, lambda q: set(), lambda i: np.ones(2, np.float32), k=2)
    assert result.steps[0].shown == ()  # nothing learned yet
    assert result.steps[1].shown == ("a",)  # learned from step 1 only
    assert result.steps[1].n_sold_shown == 0
    assert system.cf.recommend("b") == ["a", "c"]  # step 2 observed afterwards
