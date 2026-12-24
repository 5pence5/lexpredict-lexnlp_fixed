# ruff: noqa: E501, RUF001
"""EU acts and EU court cases, which look much the same in every language."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache
from typing import Final

from lexnext.scanning import AnyPattern

from .eu_tables import CaseRecord, act_exists, case_by_ecli, cases_by_number, eli_for, eurlex_url
from .rules import Law, Rules, any_of, rules
from .scan import Anchored, Finder, Places

HYPHEN: Final = r"[-‑\u2010–]"
_ECLI: Final = Finder(
    re.compile(
        r"(?<![\w:])(?:ECLI\s?:\s?(?P<country>[A-Z]{2})|(?P<eu>EU))\s?:\s?(?P<court>[A-Z][A-Z0-9]{0,6})"
        r"\s?:\s?(?P<year>[12]\d{3})\s?:\s?(?P<number>[A-Z0-9](?:[A-Z0-9.]{0,23}[A-Z0-9])?)(?!\w)"
    )
)
_CELEX: Final = Finder(
    re.compile(r"(?<![\w/])(?P<celex>[1-9][12]\d{3}[A-Z]{1,2}\d{3,4}(?:\(\d{2}\))?)(?!\w)")
)
_ELI: Final = re.compile(
    r"(?:https?://)?data\.europa\.eu/eli/(?P<type>[a-z_]+)/(?P<year>\d{4})/(?P<number>\d+)"
    r"(?:/oj(?:/[a-z]{3})?)?"
)
_NAME_REACH: Final = 200
_LEAD_REACH: Final = 320
_ELI_LETTER: Final = {"reg": "R", "dir": "L", "dec": "D", "reco": "H"}


@dataclass(frozen=True, slots=True)
class Instrument:
    """A law named in the text. ``law`` is ``None`` when it cannot be told which."""

    start: int
    end: int
    law: Law | None
    form: str = "full"
    rule: str = ""
    score: float = 1.0
    candidates: tuple[str, ...] = ()
    choices: tuple[Law, ...] = ()
    """Laws the words may also mean. The rest of the text may tell which."""
    antecedent: int | None = None
    """For ``the same Regulation``: the place in the text of the law it points at."""


@dataclass(frozen=True, slots=True)
class EuCase:
    """A case of the EU courts, or any decision given by its ECLI."""

    start: int
    end: int
    work_id: str
    jurisdiction: str
    rule: str
    pinpoint: tuple[tuple[str, str], ...] = ()
    title: str | None = None
    court: str | None = None
    date: str | None = None
    url: str | None = None
    fields: tuple[tuple[str, str], ...] = ()


def eu_law(celex: str, title: str, lang: str, *, kind: str = "legislation") -> Law:
    """Describe an EU act by its CELEX number."""
    fields = [("celex", celex)]
    if eli := eli_for(celex):
        fields.append(("eli", eli))
    return Law(
        id=f"celex:{celex}",
        title=title,
        jurisdiction="eu",
        kind=kind,
        url=_page(celex, lang),
        fields=tuple(fields),
    )


def _page(celex: str, lang: str) -> str | None:
    try:
        return eurlex_url(celex, lang)
    except ValueError:
        return None


class EuReader:
    """Finds EU acts by number and EU cases, in one language."""

    def __init__(self, language: Rules) -> None:
        self._lang = language.code
        eu = language.data["eu"]
        self._words = {
            letter: language.compile(any_of(w), ignore_case=True)
            for letter, w in eu["words"].items()
        }
        every = any_of([w for words in eu["words"].values() for w in words])
        community = any_of(sorted({"EU", *eu["communities"]}))
        group = rf"\(\s?{community}(?:\s?,\s?{community})*\s?\)"
        number = eu["number"]
        issuer = eu.get("issuer", "(?!)")
        body = (
            rf"(?:(?P<group>{group})\s{{0,4}})?(?:(?P<nr>{number})\s{{0,4}})?"
            rf"(?P<open>\[)?(?P<a>\d{{1,4}})\s?/\s?(?P<b>\d{{1,4}})(?!\d)"
            rf"(?:\s?/\s?(?P<suffix>{community})(?:\s?,\s?{community})?)?(?(open)\]|(?!\s?/\s?\d))"
        )
        self._bare: str = eu.get("bare", "")
        self._act = Finder(
            language.compile(
                rf"(?<!\w)(?P<word>{every})\s{{1,6}}(?:{issuer}\s{{1,6}})?{body}", ignore_case=True
            )
        )
        self._more = language.compile(
            rf"\s{{0,3}}(?:,|;|{eu['and']})\s{{1,6}}(?:{number}\s?)?{body}", ignore_case=True
        )
        cases = language.data["eu_cases"]
        prefix = cases["prefix"]
        case = language.compile(
            rf"(?<![\w/])(?:(?P<prefix>(?i:{prefix}))\s{{0,4}})?(?:(?P<court>[CTF])\s?{HYPHEN}\s?)?"
            r"(?P<number>\d{1,4})\s?/\s?(?P<year>\d{2})(?![\d/]|\.\d)"
            r"(?:\s(?:P|PPU|RENV|REV|DEP|RX|R|SA|OP|AJ)(?:\(R\))?(?!\w)){0,3}"
        )
        self._case = Anchored(case, r"\d(?=\s?/\s?\d\d)")
        self._link = language.compile(
            rf"\s{{0,3}}(?:,|;|{eu['and']}|\()\s{{0,4}}", ignore_case=True
        )
        self._lead = self._optional(language, cases, "lead", r"\Z")
        self._later = self._optional(language, cases, "lead_next", r"\Z")
        self._tail = self._optional(language, cases, "tail")
        self._joined = self._optional(language, cases, "joined")
        self._until = self._optional(language, cases, "range")
        opinion = cases.get("opinion", "(?!)")
        self._opinion = Finder(
            language.compile(rf"(?<!\w)(?:{opinion}) (?P<number>\d{{1,2}}/\d\d)(?![\d/])")
        )
        self._point = language.compile(
            rf"\s{{0,3}}\)?\s{{0,3}},?\s{{0,3}}(?:{cases['pinpoint']})\s{{0,4}}(?P<n>\d{{1,4}})",
            ignore_case=True,
        )

    @staticmethod
    def _optional(
        language: Rules, data: dict[str, str], key: str, end: str = ""
    ) -> AnyPattern | None:
        return language.compile(f"(?:{data[key]}){end}", ignore_case=True) if key in data else None

    def letter(self, word: str) -> str | None:
        """Return the CELEX letter of a word for an act, such as ``L`` for a directive."""
        return next((k for k, p in self._words.items() if p.fullmatch(word)), None)

    # ------------------------------------------------------------ acts

    def acts(self, text: str, places: Places | None = None) -> Iterator[Instrument]:
        """Yield every EU act given by number, and every CELEX number or ELI."""
        places = places or Places(text)
        for match in self._act.finditer(places):
            letter = next(k for k, p in self._words.items() if p.fullmatch(match["word"]))
            start: int | None = match.start()
            current: re.Match[str] | None = match
            while current is not None:
                act = self._resolve(current, letter, match.start() if start is not None else None)
                if act is None:
                    break
                yield act
                start = None
                current = self._more.match(text, current.end())
        for match in _CELEX.finditer(places):
            law = eu_law(match["celex"], match["celex"], self._lang)
            if match["celex"][0] == "3" and act_exists(match["celex"]) is not False:
                yield Instrument(match.start(), match.end(), law, "id", "eu.celex")
        for match in _ELI.finditer(text) if "data.europa.eu/eli/" in text else ():
            known = _ELI_LETTER.get(match["type"].split("_")[0])
            if known:
                celex = f"3{match['year']}{known}{int(match['number']):04}"
                law = eu_law(celex, celex, self._lang)
                yield Instrument(match.start(), match.end(), law, "id", "eu.eli")

    def _resolve(self, match: re.Match[str], letter: str, start: int | None) -> Instrument | None:
        marked = bool(match["group"] or match["suffix"])
        a, b = match["a"], match["b"]
        year_first = letter != "R" or not match["nr"]
        orders = [(a, b), (b, a)] if year_first else [(b, a), (a, b)]
        letters = {"D": "DFS"}.get(letter, letter)
        options = [
            f"3{year}{kind}{int(number):04}"
            for year_text, number in orders
            if (year := _act_year(year_text)) is not None and int(number) > 0
            for kind in letters
        ]
        if not options:
            return None
        known = [c for c in options if act_exists(c)]
        if not (
            marked
            or (
                known
                and (letter == "L" or (letter == "R" and match["nr"]) or self._plain(letter, a, b))
            )
        ):
            return None
        celex = known[0] if known else options[0]
        begin = start if start is not None else match.start("group" if match["group"] else "a")
        title = " ".join(match[0].split()) if start is not None else celex
        law = eu_law(celex, title, self._lang)
        if known or act_exists(celex) is None:
            return Instrument(begin, match.end(), law, "full", "eu.act")
        # Written like an EU act, but there is no such number.
        return Instrument(begin, match.end(), law, "full", "eu.act.unknown", 0.4)

    def _plain(self, letter: str, a: str, b: str) -> bool:
        """Say whether numbers alone show an EU act: ``Regulation 2016/679``."""
        if letter not in self._bare:
            return False
        return len(a) == 4 or (letter == "R" and (len(b) == 4 or len(a) == 3))

    # ------------------------------------------------------------ cases

    def cases(self, text: str, places: Places | None = None) -> Iterator[EuCase]:
        """Yield cases of the EU courts, and decisions of any court given by ECLI."""
        places = places or Places(text)
        eclis = {m.start(): m for m in _ECLI.finditer(places)}
        starts = sorted(eclis)
        used: set[int] = set()
        previous = 0
        for group in self._groups(text, eclis):
            numbers = [_number(m) for m in group]
            joined = len(group) > 1 and self._are_joined(group[0], numbers)
            shared = (
                self._ecli_after(text, group[-1].end(), numbers, eclis, starts) if joined else None
            )
            for i, match in enumerate(group):
                start, end = match.start(), match.end()
                last = i == len(group) - 1
                at = (
                    shared
                    if joined
                    else self._ecli_after(text, end, numbers[i : i + 1], eclis, starts)
                )
                ecli = None
                if at is not None:
                    used.add(at)
                    ecli = _ecli(eclis[at])
                    end = eclis[at].end() if last or not joined else end
                elif last and self._tail and (tail := self._tail.match(text, end)):
                    end = tail.end()
                if i == 0 and self._lead:
                    start = self._lead_start(text, start, previous)
                previous = end
                others = (*numbers[:i], *numbers[i + 1 :]) if joined else ()
                yield self._case_at(text, start, end, numbers[i], ecli, others)
        for start, found in eclis.items():
            if start not in used:
                yield self._by_ecli(text, start, found)
        for match in self._opinion.finditer(places):
            if cases_by_number(f"Opinion {match['number']}"):
                yield self._case_at(
                    text, match.start(), match.end(), f"Opinion {match['number']}", None
                )

    def _groups(
        self, text: str, eclis: Mapping[int, re.Match[str]]
    ) -> Iterator[list[re.Match[str]]]:
        """Yield case numbers, with those of one list together."""
        group: list[re.Match[str]] = []
        for match in self._case.finditer(text):
            near = bool(group) and self._near(text, group[-1].end(), match.start())
            if not match["court"]:
                if not 50 < int(match["year"]) < 90 or len(match["number"]) > 3:
                    continue
                if not (match["prefix"] or near or self._is_old_case(text, match, eclis)):
                    continue
            if group and not (near and not match["prefix"]):
                yield group
                group = []
            group.append(match)
        if group:
            yield group

    def _is_old_case(
        self, text: str, match: re.Match[str], eclis: Mapping[int, re.Match[str]]
    ) -> bool:
        """Tell ``311/84`` for a case from other numbers by the ECLI after it or the words before it."""
        link = self._link.match(text, match.end())
        if link and link.end() in eclis:
            return True
        return self._lead is not None and self._lead_start(text, match.start(), 0) != match.start()

    def _near(self, text: str, end: int, start: int) -> bool:
        if start - end > 24:
            return False
        return bool(
            self._link.fullmatch(text, end, start)
            or (self._until and self._until.fullmatch(text[end:start].strip()))
        )

    def _are_joined(self, first: re.Match[str], numbers: list[str]) -> bool:
        """Say whether a list of numbers is one judgment in joined cases."""
        if self._joined is None:
            return False
        records = _records(numbers[0])
        others = {n.removeprefix("C-") for r in records for n in r.joined}
        if any(n.removeprefix("C-") in others for n in numbers[1:]):
            return True
        return bool(first["prefix"] and self._joined.search(first["prefix"]))

    def _ecli_after(
        self,
        text: str,
        end: int,
        numbers: list[str],
        eclis: Mapping[int, re.Match[str]],
        starts: list[int],
    ) -> int | None:
        """Find the ECLI that belongs to a number, right after it or after the name of the case."""
        link = self._link.match(text, end)
        if link and link.end() in eclis:
            return link.end()
        i = bisect_left(starts, end)
        if i == len(starts) or starts[i] - end > _NAME_REACH or ";" in text[end : starts[i]]:
            return None
        record = case_by_ecli(_ecli(eclis[starts[i]]))
        names = {n.removeprefix("C-") for n in (record.number, *record.joined)} if record else set()
        return starts[i] if any(n.removeprefix("C-") in names for n in numbers) else None

    def _lead_start(self, text: str, start: int, floor: int) -> int:
        """Find where a citation begins: ``judgment of 13 May 2014, Google Spain, C-131/12``."""
        begin = max(floor, start - _LEAD_REACH)
        window = text[begin:start]
        for lead in (self._lead, self._later):
            at = found = -1
            while lead and (match := lead.search(window, at + 1)):
                at = found = match.start()
            if found >= 0:
                return begin + found
        return start

    def _case_at(
        self,
        text: str,
        start: int,
        end: int,
        number: str,
        ecli: str | None,
        joined: tuple[str, ...] = (),
    ) -> EuCase:
        records = _records(number)
        record = next((r for r in records if ecli and r.ecli == "ECLI:" + ecli), None)
        record = record or (records[0] if records else None)
        fields = [("docket", number)]
        if joined:
            fields.append(("joined", ", ".join(joined)))
        if ecli or (record and record.ecli):
            fields.append(("ecli", "ECLI:" + ecli if ecli else str(record and record.ecli)))
        if record:
            fields.append(("celex", record.celex))
        return EuCase(
            start,
            end,
            f"cjeu:{number.replace('Opinion ', 'opinion-')}",
            "eu",
            "eu.case",
            self._pinpoint(text, end),
            title=record.name if record else None,
            court={"T": "eugc", "F": "eucst"}.get(number[0], "cjeu"),
            date=record.date if record else None,
            url=_page(record.celex, self._lang) if record else None,
            fields=tuple(fields),
        )

    def _by_ecli(self, text: str, start: int, found: re.Match[str]) -> EuCase:
        ecli, end = _ecli(found), found.end()
        country = (found["country"] or "EU").lower()
        record = case_by_ecli(ecli) if country == "eu" else None
        if record and record.kind == "judgment":
            number = record.number if record.number[0].isalpha() else "C-" + record.number
            case = self._case_at(text, start, end, number, ecli)
            return replace(case, rule="eu.ecli")
        if country == "eu":
            court, jurisdiction = {"C": "cjeu", "T": "eugc", "F": "eucst"}.get(found["court"]), "eu"
        else:
            court, jurisdiction = found["court"].lower(), "int" if country == "ce" else country
        return EuCase(
            start,
            end,
            f"ecli:{ecli}",
            jurisdiction,
            "ecli",
            self._pinpoint(text, end),
            title=record.name if record else None,
            court=court,
            date=record.date if record else found["year"],
            url=_page(record.celex, self._lang) if record else None,
            fields=(("ecli", "ECLI:" + ecli),),
        )

    def _pinpoint(self, text: str, end: int) -> tuple[tuple[str, str], ...]:
        match = self._point.match(text, end)
        return (("paragraph", match["n"]),) if match else ()


def _number(match: re.Match[str]) -> str:
    return f"{(match['court'] or 'C').upper()}-{int(match['number'])}/{match['year']}"


def _records(number: str) -> tuple[CaseRecord, ...]:
    return cases_by_number(number) or cases_by_number(number.removeprefix("C-"))


def _ecli(match: re.Match[str]) -> str:
    country = match["country"] or "EU"
    return f"{country}:{match['court']}:{match['year']}:{match['number']}"


def _act_year(text: str) -> int | None:
    number = int(text)
    if len(text) == 4:
        return number if 1951 < number < 2100 else None
    return 1900 + number if len(text) == 2 and number > 51 else None


@cache
def eu_reader(code: str) -> EuReader:
    """Return the reader for a language. Built once."""
    return EuReader(rules(code))
