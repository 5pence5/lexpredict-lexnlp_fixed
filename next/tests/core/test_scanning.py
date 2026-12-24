"""A scanner finds what the pattern alone finds, only faster."""

# ruff: noqa: RUF001

from __future__ import annotations

import importlib
import pkgutil
import random
import re

import pytest

import lexnext
from lexnext.scanning import Scanner
from tests.clock import least_seconds

LONG = 61_000  # after this many characters a scanner takes its pattern apart
WORDS = [
    "the",
    "Agreement",
    "of",
    "and",
    "shall",
    "Listing",
    "Rules",
    "UK",
    "FCA",
    "Act",
    "2006",
    "section",
    "Section",
    "12.3",
    "(a)",
    "governed",
    "by",
    "law",
    "Id.",
    "supra",
    "Art.",
    "5",
    "Directive",
    "(EU)",
    "2016/679",
    "§",
    "409A",
    "§§",
    "7",
    "pre-action",
    "Protocol",
    "Straße",
    "naïve",
    "ſection",
    "King",
    "İstanbul",
    "dış",
    "SECTION",
    "PART",
    "I",
    "“Term”",
    "means",
    "\n",
    "\n\n",
    "\t",
    "\xa0",
    "[",
    "]",
    "$",
    "5,000",
    "%",
    "-",
    "–",
    "30",
    "days",
    "NO.",
    "no.",
    "12-345",
    "CV",
]


def _text(seed: int, length: int) -> str:
    chance = random.Random(seed)
    parts: list[str] = []
    size = 0
    while size < length:
        word = chance.choice(WORDS)
        if chance.random() < 0.1:
            word = chance.choice((word.upper(), word.lower(), word[1:], word[:2]))
        parts.append(word + chance.choice((" ", " ", " ", "", "\n", "  ")))
        size += len(parts[-1])
    return "".join(parts)


def _spans(matches) -> list[tuple[int, int]]:
    return [m.span() for m in matches]


def _check(scanner: Scanner, plain: re.Pattern[str], texts: list[str]) -> None:
    for text in texts:
        assert _spans(scanner.finditer(text)) == _spans(plain.finditer(text)), plain.pattern
        first, expected = scanner.search(text), plain.search(text)
        assert (first and first.span()) == (expected and expected.span()), plain.pattern


def _ready(pattern: str, flags: int = 0) -> Scanner:
    scanner = Scanner(pattern, flags)
    list(scanner.finditer(_text(0, LONG)))
    return scanner


@pytest.mark.parametrize(
    ("pattern", "flags"),
    [
        (r"\b(?:UK\s{1,2})?Listing\s{1,2}Rules\b", 0),
        (r"(?i:section)\s+\d+", 0),
        (r"section|part", re.IGNORECASE),
        (r"k(?:ing)?", re.IGNORECASE),
        (r"(?<=the\s)(?:Act|Agreement)(?=\s)", 0),
        (r"(?:Act|act){1,3}", 0),
        (r"\w+\s+Act\b", 0),
        (r"[Aa]rt\.\s?\d|\d{1,2}\s?days", 0),
        (r"(?P<a>\u201c)?Term(?(a)\u201d|)", 0),
        (r"\d*?-\d+", 0),
        (r"(?s:Id.{0,40}supra)", 0),
        (r"(?!)", 0),
        (r"stra(?:ss|\u00df)e", re.IGNORECASE),
        (r"^ ?Rules", re.MULTILINE),
        (r"(?:)", 0),
        (r"a*", 0),
    ],
)
def test_the_same_matches(pattern, flags):
    texts = [_text(seed, 3_000) for seed in range(1, 25)] + ["", "Act", " " * 2_000]
    _check(_ready(pattern, flags), re.compile(pattern, flags), texts)


def test_every_scanner_of_the_package():
    texts = [_text(seed, 4_000) for seed in range(30, 34)]
    checked = 0
    for info in pkgutil.walk_packages(lexnext.__path__, "lexnext."):
        if ".tools" in info.name or info.name.endswith("__main__"):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue  # it needs an extra that is not installed
        for value in list(vars(module).values()):
            if isinstance(value, Scanner):
                _check(_ready(value.pattern, value.flags & ~re.UNICODE), value.compiled, texts)
                checked += 1
    assert checked > 50


def test_overlapping_places_give_no_overlapping_matches():
    text = "aXbXaXbX" + "." * 1_000
    _check(_ready(r"[ab]X[ab]X"), re.compile(r"[ab]X[ab]X"), [text])


def test_start_and_end_mean_what_they_mean_in_re():
    text = _text(3, 5_000)
    scanner, plain = _ready(r"\bAct\b"), re.compile(r"\bAct\b")
    for bounds in ((100,), (100, 4_000), (4_990,)):
        assert _spans(scanner.finditer(text, *bounds)) == _spans(plain.finditer(text, *bounds))
        one, other = scanner.search(text, *bounds), plain.search(text, *bounds)
        assert (one and one.span()) == (other and other.span())


def test_a_word_that_the_text_lacks_costs_little():
    text = "The parties agree to the terms of this contract. " * 20_000
    scanner, plain = _ready(r"\b(?:UK\s)?Listing\sRules\b"), re.compile(r"\bListing\sRules\b")
    assert plain.search(text) is None
    assert scanner.search(text) is None

    def seconds(pattern: Scanner | re.Pattern[str]) -> float:
        return least_seconds(lambda: [pattern.search(text) for _ in range(5)])

    assert seconds(scanner) < seconds(plain) / 2


def test_searching_on_from_each_match_stops_at_the_next_one():
    scanner = _ready(r"\bAct\s\d{4}\b")
    text = "the Companies Act 2006 and its many schedules and all that follows; " * 20_000

    def walk(length: int) -> None:
        at = 0
        for _ in range(200):
            match = scanner.search(text[:length], at + 1)
            assert match is not None
            at = match.start()

    piece = len(text) // 20
    short = least_seconds(lambda: walk(piece))
    assert least_seconds(lambda: walk(len(text))) < 10 * short + 0.05
