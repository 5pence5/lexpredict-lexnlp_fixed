"""Guesses the language of a text, so that ``extract(text)`` works on its own.

It counts very common short words and checks for English prices when only 'per'
points to Italian. The words were written for this package. When the text does
not settle it, there is no guess.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Final

_WORDS: Final = {
    "en": "the of and to in that is for by with be shall this or as any not on are from an "
    "will which has at its such it their has been may",
    "de": "der die das und den von zu mit des im für auf ist nicht ein eine dem oder als auch "
    "wird werden sich nach bei einer durch zur zum sind",
    "fr": "le la les des et du en une est pour que qui dans par sur au aux ou avec ce cette "
    "son sa ses ne pas sont l d un",
    "es": "el la los las de y en del que por para una con se al su sus es lo como o no un "
    "será este esta entre",
    "pt": "o a os as do da dos das e em que para uma com se ao não por no na nos nas um ou "
    "sua seu será pelo pela",
    "it": "il lo la gli di e in del della che per una con si al non è sono da dei delle nel "
    "nella ed un alla",
    "nl": "de het een en van in is dat op te voor met zijn niet aan door als of bij wordt "
    "worden deze dit naar na ook er dan",
}
_SETS: Final = {language: frozenset(words.split()) for language, words in _WORDS.items()}
_TOKEN: Final = re.compile(r"[^\W\d_]+")
_WINDOW: Final = 4000
_ENGLISH_RATE: Final = re.compile(
    r"\bper\s+(?:(?:(?:ordinary|common|preferred)\s+)?share|"
    r"(?:user\s+per\s+|calendar\s+)?month|hour|day|week|quarter|year)\b"
)
_CURRENCY: Final = r"(?:[$£€]|\b(?:usd|gbp|eur|aud|cad|nzd)\b)"
_PRICE: Final = re.compile(rf"{_CURRENCY}\s*(?:[+\u2212-]\s*)?\d|\d\s*(?:{_CURRENCY}|%|bps\b)")
_PRICE_LABELS: Final = frozenset(
    {"pay", "payment", "price", "list", "fee", "charge", "rate", "rent", "interest", "and", "or"}
)


def _english_prices(text: str) -> bool:
    """Recognise a short English price list even when its only common word is 'per'."""
    words = text.lower()
    rest, rates = _ENGLISH_RATE.subn(" ", words)
    if not rates:
        return False
    rest, prices = _PRICE.subn(" ", rest)
    labels = {m[0].removesuffix("s") for m in _TOKEN.finditer(rest)}
    if not labels and "week" in words:  # "€5 per week" could equally be Dutch
        return False
    # A borrowed phrase in "Prezzo €5 per share" does not change the language.
    return prices > 0 and labels <= _PRICE_LABELS


def guess_language(text: str) -> str | None:
    """Return a language code, or ``None`` when the text does not settle it."""
    size = len(text)
    # The beginning, middle and end. Contracts often open with names and addresses.
    pieces = (
        [text]
        if size <= 3 * _WINDOW
        else [text[:_WINDOW], text[(size - _WINDOW) // 2 :][:_WINDOW], text[-_WINDOW:]]
    )
    counts = Counter(m[0].lower() for piece in pieces for m in _TOKEN.finditer(piece))
    total = sum(counts.values())
    if not total:
        return None
    ranked = sorted(
        ((sum(counts[word] for word in words), code) for code, words in _SETS.items()),
        reverse=True,
    )
    (best, language), (second, _) = ranked[0], ranked[1]
    if best / total < 0.12 or best < 1.3 * second:
        return None
    if language == "it" and best == counts["per"] and len(pieces) == 1 and _english_prices(text):
        return "en"
    return language
