"""Query understanding for the demo shop: typo correction and attribute filters.

Demo-only (DECISIONS D19). None of this is part of the evaluated pipeline in
docs/EXPERIMENTS.md, which runs item-to-item queries with no filters. It runs
before Stage A/B and only narrows the catalogue a query searches; ranking is
still FashionCLIP + Stage C.

Why rules over the catalogue's own vocabulary rather than a language model:
the shop must run offline on an 8 GB laptop, and every filter it applies is
something the UI can show as a removable chip, so a wrong guess costs one click.

Pure: no I/O, no globals. The vocabulary is built from plain dicts, so tests
use a handful of hand-written records.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping

__all__ = ["FIELDS", "ParsedQuery", "QueryVocabulary", "tokenize", "split_title"]

# Filter fields, strongest first. When one phrase could mean two fields
# ("sports" is a usage; "sports shoes" is a category) the longer phrase wins;
# for the same phrase the earlier field wins. Relaxation drops from the end.
FIELDS = ("category", "colour", "gender", "usage", "brand")

# Gender words a shopper types -> the dataset's labels. Unisex items suit both.
_GENDER = {
    **dict.fromkeys(["men", "man", "mens", "male", "gents"], ("Men", "Unisex")),
    **dict.fromkeys(["women", "woman", "womens", "female", "ladies", "lady"], ("Women", "Unisex")),
    **dict.fromkeys(["boys", "boy"], ("Boys", "Kids")),
    **dict.fromkeys(["girls", "girl"], ("Girls", "Kids")),
    **dict.fromkeys(["kids", "kid", "children", "child"], ("Kids", "Boys", "Girls")),
    "unisex": ("Unisex",),
}
_GENDER_LABELS = ("Men", "Women", "Boys", "Girls", "Kids", "Unisex")

# Everyday words for dataset categories. Only phrasings the category names
# cannot produce on their own; plurals and head words ("shoes" -> every
# "... Shoes") are derived automatically.
_CATEGORY_SYNONYMS = {
    "t shirt": ["Tshirts"], "t shirts": ["Tshirts"], "tee": ["Tshirts"], "tees": ["Tshirts"],
    "sneaker": ["Casual Shoes", "Sports Shoes"], "sneakers": ["Casual Shoes", "Sports Shoes"],
    "trainers": ["Sports Shoes"], "pants": ["Trousers", "Track Pants"], "shades": ["Sunglasses"],
    "purse": ["Handbags", "Clutches", "Wallets"], "hand bag": ["Handbags"], "hand bags": ["Handbags"],
    "handbag": ["Handbags"], "bag": ["Handbags", "Backpacks"], "bags": ["Handbags", "Backpacks"], "hoodie": ["Sweatshirts"], "hoodies": ["Sweatshirts"],
}

_MAX_PHRASE_WORDS = 4
# Corrections within this much similarity of the best match count as a tie,
# and the word the catalogue uses most wins: "shrit" -> "shirt" (thousands of
# titles), not "shrt" (an abbreviation in a handful).
_TIE_BAND = 0.1


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. "T-Shirt" -> ["t", "shirt"], so hyphens and
    spaces match the same phrase."""
    return re.findall(r"[a-z0-9]+", text.lower())


def split_title(title: str) -> tuple[str, str]:
    """(brand, gender) from a listing title like "Peter England Men Blue Jeans".

    Titles in this dataset follow brand, gender, then description; about 91%
    contain a gender word. Without one, both come back empty rather than
    guessed.
    """
    words = title.split()
    for i, w in enumerate(words):
        if w in _GENDER_LABELS:
            return " ".join(words[:i]), w
    return "", ""


def _singular(word: str) -> str:
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


@dataclass(frozen=True)
class ParsedQuery:
    original: str
    corrected: str                                   # what is searched
    corrections: tuple[tuple[str, str], ...] = ()    # (typed, used)
    filters: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # field -> allowed values
    matched: Mapping[str, str] = field(default_factory=dict)  # field -> phrase that set it, for the UI


class QueryVocabulary:
    """Phrases that map to filter values, plus every word the catalogue uses."""

    def __init__(self, records: Iterable[Mapping[str, str]], brand_min_items: int):
        records = list(records)
        values: dict[str, set[str]] = defaultdict(set)
        brand_counts: Counter[str] = Counter()
        words: Counter[str] = Counter()
        for r in records:
            for f in ("category", "colour", "usage"):
                if r.get(f):
                    values[f].add(r[f])
            if r.get("brand"):
                brand_counts[r["brand"]] += 1
            words.update(tokenize(r.get("title", "")))
        # A one-word brand that is also an everyday word ("Denim", "Basics")
        # would turn "denim jacket" into a brand filter. Keep it only if most
        # titles using the word are that brand's own.
        word_in_titles: Counter[str] = Counter()
        for r in records:
            word_in_titles.update(set(tokenize(r.get("title", ""))))
        values["brand"] = {
            b for b, n in brand_counts.items()
            if n >= brand_min_items
            and (len(tokenize(b)) > 1 or word_in_titles[tokenize(b)[0]] <= 2 * n)
        }

        # phrase -> (field, values); first writer wins, so fill strongest field first.
        self.phrases: dict[str, tuple[str, tuple[str, ...]]] = {}
        for f in FIELDS:
            if f == "gender":
                for phrase, labels in _GENDER.items():
                    self._put(phrase, f, labels)
                continue
            heads: dict[str, set[str]] = defaultdict(set)
            for v in sorted(values[f]):
                toks = tokenize(v)
                if not toks:
                    continue
                for phrase in {" ".join(toks), " ".join(toks[:-1] + [_singular(toks[-1])])}:
                    self._put(phrase, f, (v,))
                if f in ("category", "colour") and len(toks) > 1:
                    heads[toks[-1]].add(v)
                    heads[_singular(toks[-1])].add(v)
            if f == "category":  # before head words, so "bag" merges both sources
                for phrase, cats in _CATEGORY_SYNONYMS.items():
                    known = tuple(c for c in cats if c in values["category"])
                    if known:
                        self._put(phrase, f, known)
            # "blue" also means Navy Blue and Teal Blue; "shoes" every kind of shoe.
            for head, vs in heads.items():
                existing = self.phrases.get(head)
                if existing is None or existing[0] == f:
                    merged = set(vs) | set(existing[1] if existing else ())
                    self.phrases[head] = (f, tuple(sorted(merged)))

        for phrase in self.phrases:
            words.update(phrase.split())
        self.word_freq = words
        self._by_length: dict[int, list[str]] = defaultdict(list)
        for w in words:
            if w.isalpha():
                self._by_length[len(w)].append(w)

    def _put(self, phrase: str, f: str, vals: tuple[str, ...]) -> None:
        if phrase and phrase not in self.phrases:
            self.phrases[phrase] = (f, vals)

    def correct(self, token: str, cutoff: float, min_length: int) -> str:
        """Closest catalogue word, or the token unchanged.

        Only words the catalogue has never seen are touched, so a real but
        rare word ("kurta", "jhumka") is never "fixed" into a common one.
        Among near-equal matches the more frequent word wins: "shrit" ->
        "shirt", not "shrift". Candidates keep the first letter and are at most
        one letter longer or shorter: real typos rarely change either, and
        without that rule "chunky" became "hunk".
        """
        if token in self.word_freq or len(token) < min_length or not token.isalpha():
            return token
        pool = [w for n in range(len(token) - 1, len(token) + 2)
                for w in self._by_length.get(n, ()) if w[0] == token[0]]
        best = difflib.get_close_matches(token, pool, n=5, cutoff=cutoff)
        if not best:
            return token
        scores = {w: difflib.SequenceMatcher(None, token, w).ratio() for w in best}
        top = max(scores.values())
        return max((w for w in best if scores[w] >= top - _TIE_BAND), key=lambda w: (self.word_freq[w], scores[w]))

    def parse(self, query: str, cutoff: float, min_length: int, fix_typos: bool = True) -> ParsedQuery:
        """Fix typos (unless the shopper asked for the exact words), then read
        filters off the longest matching phrases."""
        tokens = tokenize(query)
        fixed = [self.correct(t, cutoff, min_length) for t in tokens] if fix_typos else tokens
        corrections = tuple((t, f) for t, f in zip(tokens, fixed) if t != f)

        filters: dict[str, set[str]] = defaultdict(set)
        matched: dict[str, list[str]] = defaultdict(list)
        i = 0
        while i < len(fixed):
            for n in range(min(_MAX_PHRASE_WORDS, len(fixed) - i), 0, -1):
                phrase = " ".join(fixed[i:i + n])
                hit = self.phrases.get(phrase)
                if hit:
                    f, vals = hit
                    filters[f].update(vals)
                    matched[f].append(phrase)
                    i += n
                    break
            else:
                i += 1

        corrected = " ".join(fixed) if corrections else query.strip()
        return ParsedQuery(
            original=query.strip(),
            corrected=corrected,
            corrections=corrections,
            filters={f: tuple(sorted(filters[f])) for f in FIELDS if f in filters},
            matched={f: " ".join(matched[f]) for f in FIELDS if f in matched},
        )
