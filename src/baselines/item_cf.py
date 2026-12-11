"""Item-based collaborative filtering baseline.

Build it honestly and fairly. We expect it to fail, and the reason is
structural, so there is no need to weaken it:

  - Interactions are views (each step's query item) and purchases (each
    step's sold_after), attributed to that step's user (D16).
  - CF may only learn from steps BEFORE the current one. Fitting on the whole
    session first would leak the future (the runner calls after_step only
    once the step has been served).
  - Co-occurrence needs the same item to appear in two users' histories. A
    single-unit item can be bought once, so purchase co-occurrence can only
    ever point at items that are already sold, and sold items count as misses
    (D15). Whatever CF manages to recommend comes from the view signal alone.

Report with the numbers: matrix density, the share of queries that got an
empty list, and the share of recommended slots that were already sold.

Do not fall back to popularity or to content similarity when CF has nothing
to say. The empty list is the finding. Like the content-only baselines, CF
does not consult the stock table: textbook item-CF has no notion of stock.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from src.eval.simulation import Step
from src.index.stock import Stock

__all__ = ["ItemCFBaseline", "item_cf_system"]


class ItemCFBaseline:
    """Item-item co-occurrence CF, updated online as the session replays.

    co(i, j) = number of users whose history contains both i and j.
    """

    def __init__(self) -> None:
        # ponytail: store who touched what and count co-occurrence on demand.
        # A precomputed pair table would hold ~8M entries here (each simulated
        # user owns ~200 purchases); this keeps memory at the size of the
        # histories. Recommend cost is the sum of history sizes of the few
        # users who touched the query item.
        self._user_items: dict[str, set[str]] = {}
        self._item_users: dict[str, set[str]] = {}

    def observe(self, user_id: str, item_ids: Iterable[str]) -> None:
        """Add one step's interactions (views + purchases) to the model."""
        history = self._user_items.setdefault(user_id, set())
        for iid in item_ids:
            history.add(iid)
            self._item_users.setdefault(iid, set()).add(user_id)

    def _co_counts(self, item_id: str) -> Counter[str]:
        counts: Counter[str] = Counter()
        for user in self._item_users.get(item_id, ()):
            counts.update(self._user_items[user])
        counts.pop(item_id, None)
        return counts

    def recommend(self, item_id: str, k: int = 5) -> list[str]:
        """Top-k items by co-occurrence count with item_id; ties by item_id.

        Returns [] when item_id has no co-occurrences, which will be common.
        """
        counts = self._co_counts(item_id)
        return [iid for iid, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def density(self, n_items: int) -> float:
        """Non-zero share of the n_items x n_items co-occurrence matrix: the
        headline diagnostic for this row of the results table."""
        if n_items <= 1:
            return 0.0
        nonzero = sum(len(self._co_counts(iid)) for iid in self._item_users)
        return nonzero / (n_items * (n_items - 1))


def item_cf_system(cf: ItemCFBaseline, k: int):
    """Wrap cf as a runner System. after_step feeds it each served step, so it
    only ever learns from the past (see replay() in src/eval/runner.py)."""

    def system(query_id: str, stock: Stock) -> list[str]:
        return cf.recommend(query_id, k)

    def after_step(step: Step) -> None:
        cf.observe(step.user_id, (step.query_id, *step.sold_after))

    system.after_step = after_step  # type: ignore[attr-defined]
    system.cf = cf  # type: ignore[attr-defined]  # for density reporting
    return system
