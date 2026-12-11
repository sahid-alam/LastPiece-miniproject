"""The demo shop's catalogue (api/catalogue.py) on a tiny synthetic catalogue.
A fake encoder stands in for FashionCLIP: no model, no dataset, no FastAPI."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from api.catalogue import BadRequest, Catalogue, Item, NotFound, Settings, SoldOut
from src.encoders.fusion import l2_normalize
from src.index.faiss_index import VectorIndex

DIM = 8
COLOURS = ["Red", "Blue", "Black"]
CATS = ["Shirts", "Dresses", "Jeans"]


class FakeEncoder:
    """Text -> axis 0, images -> axis 1. Enough to check the plumbing."""

    def encode_texts(self, texts):
        return np.tile(np.eye(DIM, dtype=np.float32)[0], (len(texts), 1))

    def encode_images(self, images):
        return np.tile(np.eye(DIM, dtype=np.float32)[1], (len(images), 1))


def settings(tmp_path, **kw) -> Settings:
    base = dict(k=3, n_candidates=6, max_candidates=24, alpha=0.5, lambda_=0.7, seed=0,
                typo_cutoff=0.8, typo_min_length=3, brand_min_items=2, feed_size=4, results_k=3,
                uploads_dir=tmp_path / "uploads")
    return Settings(**{**base, **kw})


@pytest.fixture
def cat(tmp_path) -> Catalogue:
    rng = np.random.default_rng(0)
    vecs = l2_normalize(rng.normal(size=(27, DIM)).astype(np.float32), axis=1)
    items = [Item(f"i{n}", f"Acme Women {COLOURS[n % 3]} {CATS[n // 9]}", CATS[n // 9], COLOURS[n % 3],
                  brand="Acme", gender="Women") for n in range(27)]
    index = VectorIndex(DIM)
    index.build(vecs, [it.item_id for it in items])
    return Catalogue(index, items, settings(tmp_path), FakeEncoder(), thumbnail=lambda i: b"png")


def png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 10, 10)).save(buf, "PNG")
    return buf.getvalue()


def ids(out) -> list[str]:
    return [r["item_id"] for r in out["results"]]


def test_similar_excludes_query_and_sold_items(cat):
    first = ids(cat.similar("i0"))
    cat.buy(first[0])
    after = ids(cat.similar("i0"))
    assert "i0" not in after and first[0] not in after and len(after) == 3


def test_buy_twice_is_sold_out_and_bumps_version(cat):
    v = cat.stats()["version"]
    cat.buy("i1")
    with pytest.raises(SoldOut):
        cat.buy("i1")
    assert cat.stats()["version"] == v + 1 and cat.item("i1")["available"] is False


def test_unknown_item_is_not_found(cat):
    with pytest.raises(NotFound):
        cat.similar("nope")
    with pytest.raises(NotFound):
        cat.image("../../config.yaml")


def test_search_applies_filters_from_the_query(cat):
    out = cat.search_text("red dres")
    assert all(r["colour"] == "Red" and r["category"] == "Dresses" for r in out["results"])
    assert out["query"]["corrections"] == [{"typed": "dres", "used": "dress"}]
    assert out["trace"]["scope_size"] == 3


def test_filters_relax_when_too_little_is_left(cat):
    """3 red dresses, k=3: sell one and the weakest filter (colour) is dropped."""
    cat.buy(ids(cat.search_text("red dress"))[0])
    out = cat.search_text("red dress")
    relaxed = {f["field"] for f in out["query"]["filters"] if f["relaxed"]}
    assert relaxed == {"colour"}
    assert all(r["category"] == "Dresses" and r["available"] for r in out["results"])


def test_dropping_a_filter_chip_searches_without_it(cat):
    out = cat.search_text("red dress", drop=["colour"])
    assert [f["field"] for f in out["query"]["filters"]] == ["category"]


def test_trace_counts_diversity_swaps_against_lambda_one(cat):
    assert cat.similar("i0", lambda_=1.0)["trace"]["diversity_swaps"] == 0
    with pytest.raises(BadRequest):
        cat.similar("i0", lambda_=1.5)


def test_sell_lists_a_new_piece_that_is_recommendable_at_once(cat, tmp_path):
    out = cat.sell(png(), category="Jeans", colour="Blue", brand="Acme", gender="Women")
    new = out["item"]["item_id"]
    assert out["item"]["title"] == "Acme Women Blue Jeans" and out["item"]["available"]
    assert (tmp_path / "uploads" / f"{new}.jpg").is_file()
    # Fused image+text vector at alpha 0.5 sits between axes 0 and 1.
    assert np.allclose(cat.index.get_vector(new)[:2], [2 ** -0.5, 2 ** -0.5], atol=1e-5)
    assert new in [r["item_id"] for r in cat.feed()["just_listed"]]
    assert cat.search_text("blue jeans")["results"][0]["item_id"] == new


def test_sell_rejects_non_images_and_missing_fields(cat):
    with pytest.raises(BadRequest):
        cat.sell(b"not an image", category="Jeans", colour="Blue")
    with pytest.raises(BadRequest):
        cat.sell(png(), category="", colour="Blue")


def test_no_encoder_means_no_text_search_but_browsing_works(tmp_path, cat):
    bare = Catalogue(cat.index, cat.items.values(), settings(tmp_path))
    with pytest.raises(BadRequest):
        bare.search_text("red dress")
    assert len(ids(bare.similar("i0"))) == 3


def test_feed_prefers_unseen_and_stats_track_exposure(cat):
    first = {r["item_id"] for r in cat.feed()["discover"]}
    second = {r["item_id"] for r in cat.feed()["discover"]}
    assert len(first) == 4 and not first & second  # unseen pieces rotate in
    assert cat.stats()["n_shown"] == 8


def test_reset_puts_everything_back(cat):
    cat.buy("i2")
    cat.reset()
    assert cat.item("i2")["available"] and cat.stats()["n_shown"] == 0


def test_exact_search_skips_typo_correction(cat):
    assert cat.search_text("red dres", exact=True)["query"]["corrections"] == []


def test_explain_records_every_stage_without_touching_the_shop(cat):
    before_stock, before_shown = cat.stock.n_available(), dict(cat.shown)
    out = cat.explain(item_id="i0", sold=0.9)
    depths = [r["depth"] for r in out["rounds"]]
    assert depths[0] == 6 and all(b == min(a * 2, 24) for a, b in zip(depths, depths[1:]))
    sold = {c["item_id"] for r in out["rounds"] for c in r["candidates"] if c["sold"]}
    picks = [p["item_id"] for p in out["picks"]]
    assert sold and not sold & set(picks) and "i0" not in picks
    assert out["picks"][0]["redundancy"] == 0.0
    assert cat.stock.n_available() == before_stock and dict(cat.shown) == before_shown


def test_explain_with_nothing_sold_needs_no_widening(cat):
    out = cat.explain(text="red shirt", sold=0.0, lambda_=1.0)
    assert len(out["rounds"]) == 1 and out["sandbox_sold"] == 0
    assert [p["item_id"] for p in out["picks"]] == out["plain"]


def test_explain_rejects_bad_input(cat):
    for kw in ({}, {"item_id": "i0", "sold": 1.0}, {"item_id": "i0", "lambda_": 2.0}):
        with pytest.raises(BadRequest):
            cat.explain(**kw)
