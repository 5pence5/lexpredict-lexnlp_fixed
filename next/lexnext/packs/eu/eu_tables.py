# ruff: noqa: E501, RUF002
"""Offline tables of EU acts and EU court decisions.

    act_exists("32016R0679")          True
    eli_for("32016R0679")             "http://data.europa.eu/eli/reg/2016/679/oj"
    cases_by_number("C-131/12")       (CaseRecord(...), ...)
    case_by_ecli("ECLI:EU:C:2014:317").name

The data is a snapshot of Cellar, the repository of the EU Publications Office (see SOURCES-eu.md).
It is read on first use, never changed afterwards, and safe to use from several threads.
"""

from __future__ import annotations

import datetime
import gzip
import itertools
import json
import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "ActInfo",
    "ActName",
    "CaseRecord",
    "act_exists",
    "act_info",
    "act_names",
    "case_by_ecli",
    "case_url",
    "cases_by_number",
    "eli_for",
    "eurlex_url",
    "snapshot_date",
]

_DATA = Path(__file__).resolve().parent / "data"
_EPOCH = datetime.date(1950, 1, 1).toordinal()


@dataclass(frozen=True, slots=True, kw_only=True)
class ActInfo:
    """What the table knows about one EU act."""

    celex: str
    type: str  # CELEX letter: R, L, D, H, F, E, S, K, O, Q
    year: int
    number: int
    form: str | None  # Cellar resource type: "REG", "REG_IMPL", "DIR_DEL", "DEC" ...
    date: str | None  # date of the document, ISO
    in_force: bool | None  # None when Cellar does not say; False covers repealed and expired
    eli: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseRecord:
    """One decision of an EU court."""

    number: str  # "C-131/12", "26/62", "T-201/04", "Opinion 2/13"
    celex: str
    ecli: str | None  # with the "ECLI:" prefix
    date: str | None
    court: str  # "C" Court of Justice, "T" General Court, "F" Civil Service Tribunal
    kind: str  # "judgment", "order", "ag_opinion", "opinion", "review", "ruling", "garnishee", "third_party"
    name: str | None  # short name of the case; opinions of the Court have none
    joined: tuple[str, ...]  # numbers of the cases joined to this one


@dataclass(frozen=True, slots=True, kw_only=True)
class ActName:
    """A short name of an EU act in one language."""

    name: str
    language: str  # "en", "de", "fr", "es", "pt"
    celex: str
    ambiguous: bool  # the same words also mean something else


def _load(name: str) -> dict[str, Any]:
    with gzip.open(_DATA / name, "rt", encoding="utf-8") as file:
        table: dict[str, Any] = json.load(file)
    return table


def _unrange(text: str) -> Iterator[int]:
    for part in text.split(",") if text else ():
        first, _, last = part.partition("-")
        yield from range(int(first), int(last or first) + 1)


def _unrun(text: str) -> str:
    return "".join(symbol * int(count or 1) for symbol, count in re.findall(r"(\D)(\d*)", text))


def _dates(deltas: list[int | None]) -> Iterator[str | None]:
    day = _EPOCH
    for delta in deltas:
        if delta is None:
            yield None
        else:
            day += delta
            yield datetime.date.fromordinal(day).isoformat()


# ------------------------------------------------------------------ acts

_ACT = re.compile(r"3([0-9]{4})([A-Z])([0-9]{4,5}(?:\([0-9]{1,3}\)|P[0-9]{1,5})?)")
_CELEX = re.compile(r"[0-9CE][0-9]{4}[A-Z]{1,2}[0-9A-Z()/_.-]{0,40}")


@cache
def _acts() -> dict[str, Any]:
    return _load("eu_acts.json.gz")


@cache
def _act_year(letter: str, year: str) -> Mapping[str, tuple[str, str, str | None]]:
    """CELEX number part -> (form symbol, validity symbol, date), for one type and year."""
    out: dict[str, tuple[str, str, str | None]] = {}
    for width in ("4", "5", "x"):
        group = _acts()["groups"].get(letter, {}).get(f"{year}:{width}")
        if group is None:
            continue
        numbers = (
            group["n"].split(" ")
            if width == "x"
            else [f"{n:0{width}d}" for n in _unrange(group["n"])]
        )
        out.update(
            zip(
                numbers,
                zip(_unrun(group["f"]), _unrun(group["v"]), _dates(group["d"]), strict=True),
                strict=True,
            )
        )
    return MappingProxyType(out)


def _find_act(celex: str) -> tuple[str, str, str, tuple[str, str, str | None] | None] | None:
    match = _ACT.fullmatch(celex)
    if match is None or match[2] not in _acts()["types"]:
        return None
    year, letter, number = match.groups()
    return year, letter, number, _act_year(letter, year).get(number)


def act_exists(celex: str) -> bool | None:
    """Whether Cellar held this act when the snapshot was taken.

    None means the table cannot tell: the year of the snapshot or a later one, a corrigendum, or a
    document that is not a sector 3 act of a covered type. False means that Cellar had no such number.
    """
    found = _find_act(celex)
    if found is None:
        return None
    year, letter, number, entry = found
    if entry is not None:
        return True
    if year >= _acts()["snapshot"][:4]:
        return None
    # Decisions of the first years are filed by page: 31962D0101P0164.
    return (
        any(key.startswith(number + "P") for key in _act_year(letter, year))
        if len(number) == 4
        else False
    )


def act_info(celex: str) -> ActInfo | None:
    """Return what the table knows about an act."""
    found = _find_act(celex)
    if found is None:
        return None
    year, letter, digits, entry = found
    if entry is None:
        return None
    form_symbol, valid, date = entry
    table = _acts()
    form = table["forms"].get(form_symbol)
    number = int(digits[: 5 if digits[4:5].isdigit() else 4])
    eli = table["eli_exceptions"].get(celex)
    if eli is None:
        eli = f"{table['eli_types'].get(form, (form or '').lower())}/{year}/{number}/oj"
    return ActInfo(
        celex=celex,
        type=letter,
        year=int(year),
        number=number,
        form=form,
        date=date,
        in_force={"y": True, "n": False}.get(valid),
        eli=f"http://data.europa.eu/eli/{eli}" if eli else None,
    )


def eli_for(celex: str) -> str | None:
    """Return the European Legislation Identifier of an act, or None when it is not known."""
    info = act_info(celex)
    return info.eli if info else None


_LANGUAGES = frozenset(
    [
        "bg",
        "cs",
        "da",
        "de",
        "el",
        "en",
        "es",
        "et",
        "fi",
        "fr",
        "ga",
        "hr",
        "hu",
        "it",
        "lt",
        "lv",
        "mt",
        "nl",
        "pl",
        "pt",
        "ro",
        "sk",
        "sl",
        "sv",
    ]
)


def eurlex_url(celex: str, lang: str = "en") -> str:
    """Address of the EUR-Lex page for any CELEX number. Does not check that the document exists."""
    if not _CELEX.fullmatch(celex):
        raise ValueError(f"not a CELEX number: {celex[:60]!r}")
    if lang.lower() not in _LANGUAGES:
        raise ValueError(f"not an official EU language code: {lang[:20]!r}")
    return f"https://eur-lex.europa.eu/legal-content/{lang.upper()}/TXT/?uri=CELEX:{celex}"


# ------------------------------------------------------------------ cases

_KINDS = {
    "J": "judgment",
    "O": "order",
    "C": "ag_opinion",
    "P": "ag_opinion",
    "V": "opinion",
    "D": "review",
    "X": "ruling",
    "S": "garnishee",
    "T": "third_party",
}
_HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-") | dict.fromkeys(
    map(ord, "\u00a0\u2009\u202f"), " "
)
_NUMBER = re.compile(
    r"(?:(?P<court>[CTF])\s?-\s?|(?P<opinion>opinion|avis|gutachten|dictamen|parecer|ruling|délibération)\s(?:C\s?-\s?)?)?"
    r"(?P<number>[0-9]{1,4})\s?[/-]\s?(?P<year>(?:19|20)?[0-9]{2})"
    r"(?:\s?(?:P|PPU|R|RX|RENV|REV|DEP|OP|SA|AJ|INTP|OST|RX-II|TO|EP|REC)(?:\s?\([RI]\)|-R)?){0,3}",
    re.IGNORECASE,
)

type _Key = tuple[str, int, int]


@dataclass(frozen=True, slots=True)
class _Cases:
    by_number: Mapping[_Key, tuple[CaseRecord, ...]]
    by_ecli: Mapping[str, CaseRecord]


def _display(key: _Key, prefixed_1989: frozenset[int]) -> str:
    court, year, number = key
    if court == "V":
        return f"Opinion {number}/{year % 100:02d}"
    if court == "C" and (year < 1989 or (year == 1989 and number not in prefixed_1989)):
        return f"{number}/{year % 100:02d}"
    return f"{court}-{number}/{year % 100:02d}"


@cache
def _cases() -> _Cases:
    table = _load("eu_cases.json.gz")
    names: dict[_Key, str] = {}
    for group, titles in table["names"].items():
        numbers = _unrange(titles["n"])
        for number, title in zip(
            numbers, titles["t"].split("\n") if titles["t"] else (), strict=True
        ):
            names[group[0], int(group[1:]), number] = title
    joined: dict[str, list[_Key]] = {
        celex: [_joined_key(item) for item in keys.split(" ")]
        for celex, keys in table["joined"].items()
    }
    prefixed = frozenset(table["prefixed_1989"])
    exceptions: dict[str, str] = table["ecli_exceptions"]
    by_number: dict[_Key, list[CaseRecord]] = {}
    by_ecli: dict[str, CaseRecord] = {}
    for group, columns in table["groups"].items():
        court, letter, year = group[0], group[1], group[2:]
        for item, ordinal, date in zip(
            columns["n"].split(" "), columns["e"], _dates(columns["d"]), strict=True
        ):
            digits, bracket, suffix = item.partition("(")
            celex = f"6{year}{court}{letter}{int(digits):04d}{bracket}{suffix}"
            key = ("V" if letter in "VX" else court, int(year), int(digits))
            others = joined.get(celex, [])
            ecli = (
                f"ECLI:EU:{court}:{(date or '')[:4]}:{ordinal}"
                if ordinal
                else exceptions.get(celex)
            )
            record = CaseRecord(
                number=_display(key, prefixed),
                celex=celex,
                ecli=ecli,
                date=date,
                court=court,
                kind=_KINDS[letter],
                name=None if key[0] == "V" else names.get(key),
                joined=tuple(_display(other, prefixed) for other in others),
            )
            for each in itertools.chain((key,), others):
                by_number.setdefault(each, []).append(record)
            if ecli:
                by_ecli.setdefault(ecli, record)
    order = {"judgment": 0, "opinion": 0, "ruling": 0, "review": 1}
    return _Cases(
        MappingProxyType(
            {
                k: tuple(sorted(v, key=lambda r: (order.get(r.kind, 2), r.date or "", r.celex)))
                for k, v in by_number.items()
            }
        ),
        MappingProxyType(by_ecli),
    )


def _joined_key(item: str) -> _Key:
    year, _, number = item[1:].partition("/")
    return item[0], _full_year(int(year)), int(number)


def _full_year(year: int) -> int:
    if year >= 100:
        return year
    return 1900 + year if year > 50 else 2000 + year


def cases_by_number(number: str) -> tuple[CaseRecord, ...]:
    """Every decision in a case, judgments first, then by date.

    Accepts "C-131/12", "C‑131/12 P", "26/62", "26-62" and "Opinion 2/13" (also Avis, Gutachten, Dictamen,
    Parecer). A joined case is found under each of its numbers. A bare number is read as an old Court of
    Justice case, so it finds nothing from 1990 on. An empty answer means "no decision in the table",
    not "no such case": the case may be pending.
    """
    match = _NUMBER.fullmatch(number.translate(_HYPHENS).strip()) if len(number) <= 60 else None
    if match is None:
        return ()
    year = _full_year(int(match["year"]))
    if match["opinion"]:
        court = "V"
    elif match["court"]:
        court = match["court"].upper()
    elif year < 1990:
        court = "C"
    else:
        return ()
    return _cases().by_number.get((court, year, int(match["number"])), ())


def case_by_ecli(ecli: str) -> CaseRecord | None:
    """Look up "ECLI:EU:C:2014:317"; the "ECLI:" prefix may be left out and case does not matter."""
    key = ecli.strip().upper()
    return _cases().by_ecli.get(key if key.startswith("ECLI:") else "ECLI:" + key)


def case_url(record: CaseRecord, lang: str = "en") -> str:
    """Return the EUR-Lex page of a decision."""
    return eurlex_url(record.celex, lang)


# ------------------------------------------------------------------ names


@cache
def act_names() -> tuple[ActName, ...]:
    """Every short name in data/eu_names.toml, in file order."""
    with (_DATA / "eu_names.toml").open("rb") as file:
        acts = tomllib.load(file)["act"]
    return tuple(
        ActName(
            name=item if isinstance(item, str) else item["name"],
            language=language,
            celex=act["celex"],
            ambiguous=not isinstance(item, str) and item.get("ambiguous", False),
        )
        for act in acts
        for language in ("en", "de", "fr", "es", "pt")
        for item in act.get(language, ())
    )


def snapshot_date() -> str:
    """Return the day the tables of acts and cases were taken from Cellar."""
    return str(_acts()["snapshot"])
