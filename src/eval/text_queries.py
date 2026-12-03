"""Text-query system for the D3 modality-gap check (#18).

Same Stage C as `runner.ours`; only the query vector differs. Kept out of
runner.py so the item-to-item arm stays byte-identical to the published rows.
Pure: no files, no models. The caller supplies the text vectors.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.eval.runner import SearchIndex, System
from src.index.stock import Stock
from src.rerank.availability import rerank_with_availability

__all__ = ["text_query_system", "modality_gap"]


def text_query_system(
    index: SearchIndex,
    text_vector_of: Callable[[str], np.ndarray],
    lambda_: float,
    k: int,
    n_candidates: int,
    max_candidates: int,
    on_fallback: Callable[[str], None] | None = None,
) -> System:
    """Stage C driven by the query item's *text* embedding, not its fused vector.

    Why: an item-to-item query comes from the fused distribution the index was
    built from; a shopper's text query does not. Feeding the item's own text
    vector isolates that gap. An all-zero text vector (empty description) falls
    back to the fused vector so the step list stays identical to the other
    arms; on_fallback lets the caller count how often that happened.
    """

    def system(query_id: str, stock: Stock) -> list[str]:
        q = text_vector_of(query_id)
        if not np.any(q):
            q = index.get_vector(query_id)
            if on_fallback is not None:
                on_fallback(query_id)
        return rerank_with_availability(
            query_vec=q,
            retrieve_fn=index.search,
            stock=stock,
            k=k,
            n_candidates=n_candidates,
            max_candidates=max_candidates,
            lambda_=lambda_,
            exclude_ids=[query_id],
        ).item_ids

    return system


def modality_gap(p_item: float, p_text: float) -> float:
    """P@k(item-to-item) minus P@k(text query); positive means text is worse."""
    return p_item - p_text
