"""Query understanding for the demo shop (api/query.py). Hand-written records only."""

from __future__ import annotations

import pytest

from api.query import QueryVocabulary, split_title

RECORDS = [
    dict(title="Puma Men Black Sports Shoes", category="Sports Shoes", colour="Black", usage="Sports", brand="Puma", gender="Men"),
    dict(title="Puma Women White Casual Shoes", category="Casual Shoes", colour="White", usage="Casual", brand="Puma", gender="Women"),
    dict(title="Puma Men Navy Blue Tshirt", category="Tshirts", colour="Navy Blue", usage="Sports", brand="Puma", gender="Men"),
    dict(title="Fabindia Women Blue Kurta", category="Kurtas", colour="Blue", usage="Ethnic", brand="Fabindia", gender="Women"),
    dict(title="Elle Women Red Dress", category="Dresses", colour="Red", usage="Casual", brand="Elle", gender="Women"),
    dict(title="Elle Women Red Shirt", category="Shirts", colour="Red", usage="Casual", brand="Elle", gender="Women"),
]


@pytest.fixture
def vocab() -> QueryVocabulary:
    return QueryVocabulary(RECORDS, brand_min_items=2)


def parse(vocab, q):
    return vocab.parse(q, cutoff=0.8, min_length=3)


def test_split_title_reads_brand_before_gender():
    assert split_title("Peter England Men Party Blue Jeans") == ("Peter England", "Men")
    assert split_title("Polaroid Sunglasses") == ("", "")


def test_typos_corrected_and_reported(vocab):
    p = parse(vocab, "red dres")
    assert p.corrected == "red dress"
    assert p.corrections == (("dres", "dress"),)
    assert p.filters == {"category": ("Dresses",), "colour": ("Red",)}


def test_known_words_and_numbers_never_corrected(vocab):
    p = parse(vocab, "kurta 2024")
    assert p.corrections == () and p.corrected == "kurta 2024"


def test_longest_phrase_wins_over_its_parts(vocab):
    """"sports shoes" is a category; "sports" alone is a usage."""
    assert parse(vocab, "sports shoes").filters == {"category": ("Sports Shoes",)}
    assert parse(vocab, "sports").filters == {"usage": ("Sports",)}


def test_head_words_expand_to_every_kind(vocab):
    assert parse(vocab, "blue").filters["colour"] == ("Blue", "Navy Blue")
    assert parse(vocab, "shoes").filters["category"] == ("Casual Shoes", "Sports Shoes")
    assert parse(vocab, "navy blue").filters["colour"] == ("Navy Blue",)


def test_gender_words_include_unisex_and_synonyms(vocab):
    assert parse(vocab, "ladies tee").filters == {"category": ("Tshirts",), "gender": ("Unisex", "Women")}


def test_brand_needs_enough_listings(vocab):
    assert parse(vocab, "puma").filters == {"brand": ("Puma",)}
    assert "brand" not in parse(QueryVocabulary(RECORDS, brand_min_items=10), "puma").filters


def test_free_text_has_no_filters(vocab):
    p = parse(vocab, "something for a beach wedding")
    assert p.filters == {} and p.corrected == "something for a beach wedding"


def test_unknown_real_words_are_not_rewritten_into_others():
    """"chunky" is not in this catalogue; it must not become "hunk"."""
    v = QueryVocabulary(RECORDS + [dict(title="Hunk Men Black Vest", category="Vests", colour="Black")], 2)
    assert v.parse("chunky sneakers", 0.8, 3).corrections == ()


def test_brand_that_is_an_everyday_word_is_not_a_filter():
    recs = RECORDS + [dict(title=f"Denim Men Blue Jeans {i}", category="Jeans", colour="Blue", brand="Denim", gender="Men") for i in range(2)]
    recs += [dict(title=f"Levis Men Blue Denim Jacket {i}", category="Jackets", colour="Blue", brand="Levis", gender="Men") for i in range(5)]
    assert "brand" not in QueryVocabulary(recs, 2).parse("denim jacket", 0.8, 3).filters
