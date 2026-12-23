"""Reads clause numbers that were typed by hand, and tells the kinds of number apart."""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

type Numeral = Literal["decimal", "letter", "roman", "LETTER", "ROMAN", "word"]

ATTACHMENT_WORDS: Final = (
    "schedule|exhibit|annex|annexe|annexure|appendix|attachment|addendum|"
    "anlage|anhang|bijlage|anexo|allegato|bilaga|bilag|vedlegg|liite|załącznik|příloha|anexa"
)
_DIVISIONS: Final = {
    "part": 1, "teil": 1, "deel": 1, "parte": 1, "partie": 1, "title": 1, "titre": 1,
    "chapter": 2, "kapitel": 2, "hoofdstuk": 2, "capítulo": 2, "chapitre": 2,
    "article": 3, "artikel": 3, "artículo": 3, "articolo": 3, "artigo": 3, "art.": 3, "§": 3,
    "section": 4, "clause": 4, "paragraph": 4, "abschnitt": 4, "cláusula": 4, "sección": 4,
    "seção": 4, "ziffer": 4,
}  # fmt: skip
_ORDINALS: Final = {
    word: number
    for number, word in enumerate(
        [
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
            "eleventh",
            "twelfth",
        ],
        1,
    )
}
_NOT_AFTER: Final = re.compile(
    r"\s*(?:%|per\s?cent|million|billion|m\b|bn\b|days?\b|months?\b|years?\b|hours?\b|"
    r"january|february|march|april|may\s+\d|june|july|august|september|october|november|december|"
    r"januar|februar|märz|mai\s+\d|juni|juli|oktober|dezember)",
    re.IGNORECASE,
)
_TYPED: Final = re.compile(
    r"""(?:
        (?P<dotted>[0-9]{1,3}(?:\.[0-9]{1,3}){1,6}\.?)(?=\s|$)
      | (?P<single>[0-9]{1,3}[.)])(?=\s|$)
      | (?P<bare>[0-9]{1,3})(?=\t|$)
      | (?P<paren>\((?:[a-z]|[A-Z]|([a-z])\5|[ivxlc]{1,7}|[IVXLC]{1,7}|[0-9]{1,3})\))(?=\s|$)
      | (?P<alpha>(?:[a-z]|[ivxlc]{1,7})[.)])(?=\s|$)
      | (?P<capital>(?:[A-Z]|[IVXLC]{1,7})\.)(?=\t|\s{2,}|$)
    )""",
    re.VERBOSE,
)
_DIVISION: Final = re.compile(
    rf"(?P<word>{'|'.join(re.escape(w) for w in sorted(_DIVISIONS, key=len, reverse=True))})"
    r"\s*(?P<number>[0-9]{1,3}(?:\.[0-9]{1,3}){0,5}|[IVXLC]{1,7}|[A-Z])"
    r"(?P<dot>\.)?(?=\t|\n|\s{2,}|\s*[:.–—-]\s|\s*$)",
    re.IGNORECASE,
)
_ATTACHMENT: Final = re.compile(
    rf"(?:the\s+)?(?:(?P<ordinal>{'|'.join(_ORDINALS)})\s+(?:schedule)"
    rf"|(?P<word>{ATTACHMENT_WORDS})"
    r"(?:\s*(?:no\.?|nr\.?)?\s*(?P<number>[0-9]{1,3}(?:[.-][0-9A-Z]{1,3})?[A-Z]?|[IVXLC]{1,7}|[A-Z]{1,2}))?"
    r")(?![\w])",
    re.IGNORECASE,
)
_ROMAN_DIGITS: Final = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


@dataclass(frozen=True, slots=True)
class Shape:
    """How a number looks. Clauses at one level nearly always share a shape."""

    numeral: Numeral
    dress: str = ""
    """The punctuation: ``.``, ``)`` or ``()``."""
    depth: int = 1
    """How many numbers it shows: two for ``2.1``."""
    rank: int = 0
    """The weight of its word: 1 for ``Part``, 4 for ``Section``, 0 without a word."""


@dataclass(frozen=True, slots=True)
class Reading:
    """One way to understand a printed number."""

    shape: Shape
    value: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TypedLabel:
    """A number found at the start of a paragraph."""

    end: int
    """Where the number stops in the text."""
    readings: tuple[Reading, ...]
    """The likelier one first."""


def roman_value(text: str) -> int | None:
    """Return the value of a Roman number, or ``None`` when it is not a proper one."""
    total = highest = 0
    for char in reversed(text.lower()):
        digit = _ROMAN_DIGITS.get(char, 0)
        if not digit:
            return None
        total += digit if digit >= highest else -digit
        highest = max(highest, digit)
    return total or None


def letter_value(text: str) -> int | None:
    """Return 1 for ``a``, 26 for ``z`` and 27 for ``aa``."""
    low = text.lower()
    if not low or len(set(low)) != 1 or not "a" <= low[0] <= "z":
        return None
    return ord(low[0]) - 96 + 26 * (len(low) - 1)


def _single_readings(text: str, dress: str, rank: int = 0) -> tuple[Reading, ...]:
    if text.isdecimal():
        return (Reading(Shape("decimal", dress, 1, rank), (int(text),)),)
    upper = text.isupper()
    found: list[Reading] = []
    roman, letter = roman_value(text), letter_value(text)
    if roman is not None:
        found.append(Reading(Shape("ROMAN" if upper else "roman", dress, 1, rank), (roman,)))
    if letter is not None:
        found.append(Reading(Shape("LETTER" if upper else "letter", dress, 1, rank), (letter,)))
    if len(text) == 1 and text.lower() != "i":
        found.reverse()  # A lone c, d, l, m, v or x is far more often a letter.
    return tuple(found)


def dress_of(text: str) -> str:
    """Return the punctuation of a printed number."""
    text = text.strip()
    if text.endswith(")"):
        return "()" if text.startswith("(") else ")"
    return "." if text.endswith(".") else ""


def read_typed(text: str) -> TypedLabel | None:
    """Find a hand-typed number at the start of a paragraph."""
    match = _TYPED.match(text)
    if match is None:
        return _read_division(text)
    label = match[0]
    if match.lastgroup is None or _NOT_AFTER.match(text, match.end()):
        return None
    if match["dotted"]:
        numbers = tuple(int(part) for part in label.strip(".").split("."))
        if len(numbers) == 3 and (numbers[2] > 99 or label[-1] == "."):
            return None  # Looks like a date.
        shape = Shape("decimal", dress_of(label), len(numbers))
        return TypedLabel(match.end(), (Reading(shape, numbers),))
    readings = _single_readings(label.strip("()."), dress_of(label))
    return TypedLabel(match.end(), readings) if readings else None


def _read_division(text: str) -> TypedLabel | None:
    match = _DIVISION.match(text)
    if match is None or not (match["word"][0].isupper() or match["word"] == "§"):
        return None
    rank = _DIVISIONS[match["word"].lower()]
    number = match["number"]
    dress = "." if match["dot"] else ""
    if "." in number:
        numbers = tuple(int(part) for part in number.split("."))
        readings: tuple[Reading, ...] = (
            Reading(Shape("decimal", dress, len(numbers), rank), numbers),
        )
    else:
        readings = _single_readings(number, dress, rank)
        if number.islower():
            return None
    return TypedLabel(match.end(), readings) if readings else None


def division_rank(label: str) -> int:
    """Return the rank of the word in a number such as ``Article 1``, or 0."""
    word = re.match(r"\s*([^\W\d_]+\.?|§)", label)
    return _DIVISIONS.get(word[1].lower(), 0) if word else 0


@dataclass(frozen=True, slots=True)
class AttachmentTitle:
    """The start of a schedule, exhibit, annex or appendix."""

    end: int
    word: str
    value: tuple[int, ...]


def read_attachment(text: str) -> AttachmentTitle | None:
    """Read ``Schedule 1`` and the like at the start of a title."""
    match = _ATTACHMENT.match(text)
    if match is None or not text[match.start()].isupper():
        return None
    if match["ordinal"]:
        return AttachmentTitle(match.end(), "schedule", (_ORDINALS[match["ordinal"].lower()],))
    word = match["word"].lower()
    number = match["number"]
    if number is None:
        return AttachmentTitle(match.end(), word, ())
    if number.islower():
        return None
    digits = re.match(r"[0-9]+", number)
    if digits:
        return AttachmentTitle(match.end(), word, (int(digits[0]),))
    value = letter_value(number) if len(number) == 1 and number != "I" else None
    value = value or roman_value(number) or letter_value(number)
    return AttachmentTitle(match.end(), word, (value,) if value else ())
