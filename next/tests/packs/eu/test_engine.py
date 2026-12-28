# ruff: noqa: E501, RUF001
"""Hostile and random text against every reader of every language that has a data file."""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import cache
from typing import Any

import pytest

from lexnext.packs.eu.entities import companies, identifiers
from lexnext.packs.eu.eu_law import eu_reader
from lexnext.packs.eu.provisions import _compare, reader
from lexnext.packs.eu.references import ReferenceReader, references
from lexnext.packs.eu.rules import Names, Rules, expand, languages, rules
from lexnext.packs.eu.values import values
from tests.clock import check_growth

LANGUAGES = languages()
JUNK = [
    *(
        "1",
        "12",
        "2016/679",
        "(1)",
        "(a)",
        "(",
        ")",
        ",",
        ";",
        ".",
        ":",
        "-",
        "–",
        "§",
        "§§",
        "/",
        '"',
        "“",
        "”",
        "«",
    ),
    *(
        "»",
        "'",
        "’",
        "\n",
        "\n\n",
        "\t",
        "\u00a0",
        "\u202f",
        " ",
        "  ",
        "",
        "\u200b",
        "\u202e",
        "e\u0301",
        "\ud800",
    ),
    *(
        "\0",
        "٣",
        "²",
        "½",
        "①",
        "𝟙",
        "१२",
        "İ",
        "ß",
        "ﬁ",
        "Ǆ",
        "I",
        "IV",
        "iv",
        "C-131/12",
        "EU:C:2014:317",
        "ECLI:",
    ),
    *(
        "26/62",
        "1.000,50",
        "1,000.50",
        "€",
        "%",
        "‰",
        "31.12.2020",
        "2020-02-30",
        "99/99/9999",
        "No",
        "n°",
        "º",
        "A",
    ),
    *(
        "a",
        "B",
        "GmbH",
        "S.A.",
        "DE123456789",
        "0" * 12,
        "1234567890" * 5,
        "1.1.1.1.1",
        "A.B.",
        "&",
        "[",
        "]",
        "{",
        "|",
    ),
    *("\\", "(EU)", "EU", "UK", "v.", "no. 1234/56", "(²)", "²/²"),
]
SENTENCES = [
    "Article 6(1)(f) GDPR, Articles 101 and 102 TFEU; Regulation (EU) 2016/679 (OJ 2016 L 119, p. 1) (‘the GDPR’).",
    "Rs. C-131/12, Google Spain, EU:C:2014:317, Rn. 81; verb. Rs. 6/90 und 9/90; § 280 Abs. 1 Satz 1, §§ 281 ff. BGB",
    "article L. 121-1, alinéa 2, du code de la consommation; loi n° 78-17 du 6 janvier 1978; Cass. civ. 1re, 3 mai 2018",
    "artículo 1.2 a) de la Ley 39/2015, de 1 de octubre; STS 376/2017, de 14 de junio; 1.500.000,50 euros; el 5,5 %",
    "n.os 1 e 2 do artigo 5.º do Decreto-Lei n.º 7/2004, de 7 de janeiro; Alfa & Beta, Lda., NIPC 500 000 000",
    "art. 2, comma 1, lett. b), d.lgs. 8 giugno 2001, n. 231; Cass., sez. un., 12 gennaio 2010, n. 500; Rossi S.p.A.",
]

type Reader = Callable[[str], Iterable[Any]]


@cache
def readers(code: str) -> dict[str, Reader]:
    v = values(code)
    return {
        "references": references(code).find,
        "courts": references(code).courts,
        "provisions": reader(code).find,
        "acts": eu_reader(code).acts,
        "cases": eu_reader(code).cases,
        "money": v.money,
        "percents": v.percents,
        "number words": v.number_words,
        "dates": v.dates,
        "companies": companies(code).find,
        "identifiers": identifiers(code).find,
        "common identifiers": identifiers().find,
    }


@cache
def vocabulary(code: str) -> list[str]:
    """List words of the data file, so that random text reaches deep into the rules."""
    words: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and len(value) < 50 and not set("\\?<") & set(value):
            words.update(list(expand(value))[:2])

    for name in (
        "ordinals",
        "numbers",
        "money",
        "percent",
        "dates",
        "provisions",
        "eu",
        "court",
        "law",
        "companies",
        "ranks",
    ):
        walk(rules(code).data.get(name, {}))
    return sorted(words)


def check(code: str, text: str) -> None:
    """Run every reader and look at every span."""
    for name, read in readers(code).items():
        for item in read(text):
            where = f"{code} {name} {text!r}"
            assert 0 <= item.start < item.end <= len(text), where
            piece = text[item.start : item.end]
            assert piece == piece.strip(), f"{where}: blank edge in {piece!r}"


@pytest.mark.parametrize("code", LANGUAGES)
def test_random_text(code: str) -> None:
    rng = random.Random(f"random {code}")
    words = vocabulary(code)
    for _ in range(150):
        size = rng.choice([1, 2, 4, 12, 40])
        check(
            code,
            "".join(
                rng.choice(words if rng.random() < 0.55 else JUNK)
                + rng.choice(["", " ", " ", "\n", "\u00a0"])
                for _ in range(size)
            ),
        )


@pytest.mark.parametrize("code", LANGUAGES)
def test_damaged_citations(code: str) -> None:
    rng = random.Random(f"damaged {code}")
    for _ in range(150):
        text = " ".join(rng.sample(SENTENCES, 2))
        for _ in range(rng.randint(1, 10)):
            at = rng.randrange(len(text) + 1)
            text = (
                text[:at] + rng.choice([*JUNK, "", ""]) + text[at + rng.choice([0, 1, 1, 3, 20]) :]
            )
        check(code, text[rng.randrange(len(text) // 2) :])


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\0", "\ud800", "(", "§", "Art.", "1", "C-", "€", "SA", "“”", "ECLI:EU:C:"],
)
def test_tiny_text(text: str) -> None:
    for code in LANGUAGES:
        check(code, text)


HOSTILE = {
    "letters": lambda n: "a" * n,
    "digits": lambda n: "1" * n,
    "groups": lambda n: "1.000" * (n // 5),
    "blanks": lambda n: " " * n,
    "lines": lambda n: "\n" * n,
    "brackets": lambda n: "(" * n,
    "capitals": lambda n: "A " * (n // 2),
    "names": lambda n: "Abc " * (n // 4),
    "forms": lambda n: "Abc GmbH SA " * (n // 12),
    "quotes": lambda n: '(“A” ("' * (n // 7),
    "numbers of articles": lambda n: (
        "Article 1, 2, § " + ", ".join(str(i % 900) for i in range(n // 5))
    ),
    "cases": lambda n: "Joined Cases " + ", ".join(f"C-{i % 900 + 1}/12" for i in range(n // 9)),
    "old cases": lambda n: "Case " + ", ".join(f"{i % 400 + 1}/62" for i in range(n // 8)),
    "judgments": lambda n: "judgment of 1 May 2014, X, " * (n // 27) + "C-1/12",
    "abbreviations": lambda n: "".join(
        f"Regulation (EU) 2016/{i % 2000 + 1} (“{chr(65 + i % 26)}{chr(65 + i // 26 % 26)}{chr(65 + i // 676 % 26)}X”), "
        for i in range(n // 40)
    ),
    "the same": lambda n: "Directive 95/46/EC " + "that directive Article 5 thereof " * (n // 32),
    "outward": lambda n: "point (a) of " * (n // 13) + "Article 5",
}


def _quick(run: Callable[[], object], limit: float) -> bool:
    """Try up to three times, because a busy machine can be slow for a moment."""
    for _ in range(3):
        start = time.process_time()
        run()
        if time.process_time() - start < limit:
            return True
    return False


@pytest.mark.parametrize("code", LANGUAGES)
def test_long_lists_of_inner_units_are_read_once(code: str) -> None:
    """``para. 1, para. 1, …`` names no article. It was once read again from every item."""
    for unit in rules(code).data["provisions"]["unit"]:
        if not unit.get("opens") and unit["words"]:
            word = next(iter(expand(unit["words"][0])))
            text = f"{word} 1, " * 800
            assert _quick(lambda text=text: list(reader(code).find(text)), 1.0), f"{code} {word}"


@pytest.mark.parametrize("code", LANGUAGES)
def test_threads_agree(code: str) -> None:
    """A new reader, built and used by several threads at once, gives what one thread gives."""
    text = " ".join(SENTENCES)
    expected = [(m.start, m.end, m.value) for m in references(code).find(text)]
    shared = ReferenceReader(Rules(code))
    with ThreadPoolExecutor(8) as pool:
        for found in pool.map(shared.find, [text] * 24):
            assert [(m.start, m.end, m.value) for m in found] == expected


def test_numbers_too_long_to_keep_are_left_out() -> None:
    for code in LANGUAGES:
        assert not list(values(code).money("1234567890" * 5 + " €"))
        (amount,) = values(code).money("123456789012 €")
        assert amount.value.amount == Decimal(123456789012)


def test_names_from_a_text_are_taken_letter_by_letter() -> None:
    names: Names[str] = Names()
    names.add_found("SCC-Decision (a|b)", "x")
    text = "SCC‑Decision (a|b), scc-decision (a|b), SCC-Decision a"
    assert [(text[s:e], v) for s, e, v in names.find(text)] == [("SCC‑Decision (a|b)", ["x"])]


@pytest.mark.parametrize(
    ("last", "value", "order"),
    [
        ("a", "b", 1),
        ("a", "f", 2),
        ("b", "a", 0),
        ("i", "iii", 2),
        ("ii", "iii", 1),
        ("4", "5", 1),
        ("5", "a", None),
    ],
)
def test_order_of_items(last: str, value: str, order: int | None) -> None:
    assert _compare(last, value) == order


@pytest.mark.parametrize("kind", HOSTILE)
@pytest.mark.parametrize("code", LANGUAGES)
def test_time_grows_with_the_length_of_hostile_text(code: str, kind: str) -> None:
    """The languages share their code, and differ in words and patterns.

    A slow pattern shows in a short text. What adds a little to each step needs a long one, and
    for that one language is enough, which takes turns.
    """
    turn = LANGUAGES.index(code) + list(HOSTILE).index(kind)
    # Each of several joined cases names all the others, so a list of them grows with its square.
    listed = kind in {"cases", "old cases"}
    text = cache(HOSTILE[kind])  # some take longer to write than to read
    for number, (name, read) in enumerate(readers(code).items()):
        long = (turn + number) % len(LANGUAGES) == 0 and not listed
        check_growth(
            lambda text, read=read: list(read(text)),
            text,
            20_000 if long else 4000,
            f"{code} {name} on {kind}",
            limit=6 if listed else 1.5,
            least=0.00005,
        )
