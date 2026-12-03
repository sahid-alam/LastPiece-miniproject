"""Tests for the text-query arm (D3 modality-gap check). Synthetic only."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.eval.text_queries import modality_gap, text_query_system
from src.index.stock import Stock

K = 2


@pytest.fixture
def index(clustered_candidates, retrieve_fn):
    vecs, ids = clustered_candidates
    return SimpleNamespace(search=retrieve_fn, get_vector=lambda i: vecs[ids.index(i)])


def test_uses_text_vector_not_fused(index, clustered_candidates):
    vecs, ids = clustered_candidates
    # the item's own fused vector points at "far"; its text vector at axis 0
    text = {"far": vecs[0]}
    system = text_query_system(index, lambda i: text[i], 1.0, K, 6, 6)
    assert system("far", Stock(ids)) == ["dup_a", "dup_b"]  # fused vector would give "mid" first


def test_zero_text_vector_falls_back_and_is_reported(index, clustered_candidates):
    _, ids = clustered_candidates
    seen: list[str] = []
    system = text_query_system(
        index, lambda i: np.zeros(8, dtype=np.float32), 1.0, K, 6, 6, on_fallback=seen.append
    )
    out = system("dup_a", Stock(ids))
    assert seen == ["dup_a"]
    assert "dup_a" not in out and len(out) == K  # query excluded, list still full


def test_modality_gap_sign():
    assert modality_gap(0.856, 0.8) == pytest.approx(0.056)
