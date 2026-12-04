"""Pure timing helpers for scripts/measure_latency.py.

Kept free of I/O and clocks so the summary maths is unit-testable; the script
owns time.perf_counter and everything that touches models or data.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

__all__ = ["Summary", "summarise", "drop_warmup"]


class Summary(NamedTuple):
    """Median, mean and tail of a list of durations (same unit as the input)."""

    n: int
    median: float
    mean: float
    p95: float


def drop_warmup(samples: Sequence[float], warmup: int) -> list[float]:
    """Discard the first `warmup` samples: caches, lazy init and the BLAS thread
    pool make the first calls unrepresentative of steady-state serving."""
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    return list(samples[warmup:])


def summarise(samples: Sequence[float], p: float = 95.0) -> Summary:
    """Median, mean and p-th percentile. Median is the headline because latency
    is right-skewed; p95 is what the sub-second budget must survive."""
    if len(samples) == 0:
        raise ValueError("cannot summarise an empty list of samples")
    a = np.asarray(samples, dtype=np.float64)
    return Summary(len(a), float(np.median(a)), float(a.mean()), float(np.percentile(a, p)))
