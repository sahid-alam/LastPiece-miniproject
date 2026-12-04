"""Timing helpers: summary maths only, no clocks, models or data."""

import pytest

from src.eval.timing import drop_warmup, summarise


def test_summarise_known_values():
    s = summarise([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s.n == 5
    assert s.median == 3.0
    assert s.mean == pytest.approx(22.0)
    assert s.p95 == pytest.approx(80.8)  # linear interpolation between 4 and 100


def test_summarise_single_sample():
    s = summarise([7.0])
    assert (s.median, s.mean, s.p95) == (7.0, 7.0, 7.0)


def test_summarise_empty_raises():
    with pytest.raises(ValueError):
        summarise([])


def test_drop_warmup_discards_leading_samples():
    assert drop_warmup([9.0, 8.0, 1.0, 2.0], 2) == [1.0, 2.0]
    assert drop_warmup([1.0, 2.0], 0) == [1.0, 2.0]
    assert drop_warmup([1.0], 5) == []


def test_drop_warmup_negative_raises():
    with pytest.raises(ValueError):
        drop_warmup([1.0], -1)
