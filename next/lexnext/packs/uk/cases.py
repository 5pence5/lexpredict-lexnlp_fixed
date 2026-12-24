# ruff: noqa: E501
"""Finds UK case citations: neutral citations and law reports."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from importlib.resources import files

from lexnext import (
    Candidate,
    Context,
    ExtractorSpec,
    LazyResource,
    Link,
    Part,
    ReferenceValue,
    TextView,
)
from lexnext.scanning import Scanner

from .courts import COURTS, Court
from .layout import closed_up

FIND_CASE_LAW = "https://caselaw.nationalarchives.gov.uk/"
BAILII = "https://www.bailii.org/"

# -- neutral citations --------------------------------------------------------------------------

# High Court and Court of Protection numbers run through all divisions, so the number alone
# identifies the judgment and a missing "(Ch)" does not matter.
_SHARED_NUMBERS = frozenset({"EWHC", "EWCOP"})
_SHARED_SINCE = 2002
_BAILII_BY_NUMBER = frozenset({"UKSC", "UKHL", "UKPC", "EWCA", "EWHC"})
"""Courts whose BAILII pages are named by number alone."""
_DIVISION_ALIASES = {
    "QBD": "QB", "KBD": "KB", "CH": "CH", "COMMERCIAL": "COMM", "FAMILY": "FAM", "CIVIL": "CIV",
    "CRIMINAL": "CRIM", "ADMIRALTY": "ADMLTY", "PATENTS": "PAT",
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class _NeutralTable:
    pattern: re.Pattern[str]
    courts: dict[tuple[str, str], Court]
    codes: dict[str, str]
    """The code as officially written, by its upper-case form."""


def _load_neutral() -> _NeutralTable:
    courts: dict[tuple[str, str], Court] = {}
    codes: dict[str, str] = {}
    for court in COURTS.get():
        if court.code is None:
            continue
        codes[court.code.upper()] = court.code
        courts.setdefault((court.code.upper(), (court.division or "").upper()), court)
    names = "|".join(
        re.escape(c).replace(r"\ ", r"\s{1,3}")
        for c in sorted(codes.values(), key=len, reverse=True)
    )
    pattern = re.compile(
        r"[\[(]\s?(?P<year>1[5-9][0-9]{2}|20[0-9]{2})\s?[\])]\s{0,3}"
        rf"(?P<code>{names})(?![A-Za-z])\.?\s{{0,3}}"
        r"(?:\(?(?P<middle>[A-Z][A-Za-z&]{1,9}\.?)\)?\s{0,3})?"
        r"(?P<number>(?:[A-Z]{1,2}\s?)?[0-9][0-9A-Z_]{0,12}(?:[/_][0-9A-Z]{2,8}){0,2})(?![0-9A-Za-z])"
        r"(?:\s{0,3}[(\[](?P<suffix>[A-Z][A-Za-z0-9]{0,10}(?:\s{1,3}Court)?)[)\]])?",
        re.IGNORECASE,
    )
    return _NeutralTable(pattern, courts, codes)


_NEUTRAL = LazyResource(_load_neutral)
_UNSPACED = Scanner(
    r"(?<![A-Za-z0-9\[])(?P<year>20[0-9]{2})\s?(?P<code>UT(?=[0-9])|CSIH|CSOH|HCJAC|FAI)\s?(?P<number>[0-9]{1,4})(?![0-9])"
)

_EMPLOYMENT_APPEAL = Scanner(
    r"\bUKEAT[A-Z]{0,2}/(?P<number>[0-9]{4})/(?P<year>[0-2][0-9])(?:/[A-Z]{2,4})?(?![0-9A-Za-z])"
)
_SHERIFF_COURT = Scanner(
    r"(?<![\[(0-9])(?P<year>20[0-9]{2})\s{1,2}SC\s{1,2}(?P<division>[A-Z]{3,4})\s{1,2}(?P<number>[0-9]{1,3})(?![0-9])"
)

# -- law reports --------------------------------------------------------------------------------

_REPORT = re.compile(
    r"(?P<open>[\[(])\s?(?P<year>1[5-9][0-9]{2}|20[0-9]{2})(?:\s?[-\u2013/]\s?(?:[0-9]{4}|[0-9]{2}))?\s?[\])]\s{0,3}"
    r"(?P<volume>[0-9]{1,3}\s{1,3})?"
    r"(?P<abbr>[A-Z][A-Za-z&.'\u2019]{0,12}(?:\s{1,3}(?:&\s{0,3})?[A-Za-z][A-Za-z&.'\u2019]{0,9}){0,4})"
    r"(?P<series>\s{0,3}\((?!at\b)[A-Z][A-Za-z. ]{0,11}\))?\s{0,3}"
    r"(?P<page>[A-Z]?[0-9]{1,5}[A-Za-z]?)(?![0-9A-Za-z])"
)
_FOLLOWING = re.compile(
    r"\s{0,3}[,;=]\s{0,3}(?P<volume>[0-9]{1,3})\s{1,3}(?P<abbr>[A-Z][A-Za-z&.'\u2019]{0,12}(?:\s{1,3}(?:&\s{0,3})?[A-Za-z][A-Za-z&.'\u2019]{0,9}){0,3})"
    r"\s{1,3}(?P<page>[0-9]{1,5})(?![0-9A-Za-z])"
)
_VOLUME_INSIDE = Scanner(
    r"(?P<open>[\[(])\s?(?P<year>18[6-7][0-9])(?:\s?[-\u2013/]\s?(?:[0-9]{4}|[0-9]{2}))?\s?[\])]\s{0,3}"
    r"L\.?\s?R\.?\s{0,3}(?P<volume>[0-9]{1,2})\s{0,3}(?P<abbr>[A-Z][A-Za-z&. ]{0,12}?)\s{0,3}(?P<page>[0-9]{1,4})(?![0-9])"
)
_NO_BRACKETS = Scanner(
    r"(?<![\[(0-9A-Za-z/])(?P<year>1[89][0-9]{2}|20[0-9]{2})\s{1,3}(?P<volume>[12]\s{1,2})?"
    r"(?P<abbr>S\.?\s?L\.?\s?T\.?|S\.?\s?C\.?\s?L\.?\s?R\.?|S\.?\s?C\.?\s?C\.?\s?R\.?|S\.?\s?C\.?\s?L\.?|S\.?\s?C\.?|J\.?\s?C\.?"
    r"|G\.?\s?W\.?\s?D\.?|S\.?\s?L\.?\s?C\.?\s?R\.?|Fam\.?\s?L\.?\s?R\.?|Hous\.?\s?L\.?\s?R\.?|Rep\.?\s?L\.?\s?R\.?)"
    r"(?P<series>\s{0,3}\([A-Z][A-Za-z. ]{0,11}\))?\s{0,3}"
    r"(?P<page>[A-Z]?[0-9]{1,4}(?:-[0-9]{1,4})?)(?![0-9A-Za-z])"
)


@dataclass(frozen=True, slots=True)
class Report:
    """One series of law reports."""

    abbr: str
    name: str
    jurisdiction: str
    year_style: str
    volume: str
    start_year: int | None
    end_year: int | None


def _squash(abbr: str) -> str:
    return re.sub(r"[\s.'\u2019]", "", abbr).replace("and", "&")


def _load_reports() -> dict[str, tuple[Report, ...]]:
    raw = json.loads(files(__package__).joinpath("data", "reports.json").read_text("utf-8"))
    found: dict[str, tuple[Report, ...]] = {}
    for row in raw:
        report = Report(
            row["abbr"], row["name"], row["jurisdiction"], row["year_style"], row["volume"],
            row["start_year"], row["end_year"],
        )  # fmt: skip
        for key in {_squash(n) for n in (row["abbr"], *row["variants"])}:
            found[key] = (*found.get(key, ()), report)
    return found


_REPORTS = LazyResource(_load_reports)

# -- around the citation ------------------------------------------------------------------------

_AT_PARAGRAPH = re.compile(
    r"(?:\s{0,3},)?\s{0,3}(?:at\s{1,3})?(?:para(?:graph)?s?\.?\s{0,3}\[?(?P<word>[0-9]{1,4})\]?"
    r"|(?:at\s{0,3})?\[(?P<square>[0-9]{1,3}|1[0-4][0-9]{2})\])(?!\s{0,3}[0-9]{0,3}\s{0,3}[A-Z]{2})"
)
_AT_PAGE = re.compile(
    r"(?:\s{0,3},)?\s{1,3}(?:at\s{1,3}(?:pp?\.?\s{0,2})?|pp?\.?\s{0,2})(?P<page>[0-9]{1,4})[A-H]?(?![0-9\]])"
    r"|\s{0,3},\s{0,3}(?P<bare>[0-9]{1,4})(?:[A-H])?(?:\s?[-\u2013]\s?(?:[0-9]{1,4}[A-H]?|[A-H]))?(?=\s{0,3}(?:[,.;:)\n]|$))"
)
_BETWEEN = re.compile(
    r"(?:\s{0,3}[,;=]\s{0,3}|\s{1,3}|\s{0,3},?\s{0,3}(?:reported|also reported) at\s{1,3})"
)
_VERSUS = re.compile(r"\s{1,3}(?:v\.?|V\.?|-v-|vs\.?|versus)\s{1,3}")
_SINGLE = re.compile(
    r"\b(?:(?:In\s{1,3})?[Rr]e:?|Ex\s{1,3}parte|In\s{1,3}the\s{1,3}[Mm]atter\s{1,3}of)\s{1,3}(?=[A-Z(])"
)
_WORD = re.compile(r"\S+")
_LINKING = frozenset(
    [
        "of",
        "the",
        "and",
        "&",
        "for",
        "in",
        "on",
        "to",
        "de",
        "la",
        "le",
        "van",
        "von",
        "der",
        "den",
        "du",
        "ex",
        "parte",
        "application",
        "a",
        "co",
        "plc",
        "ltd",
        "llp",
        "limited",
        "no",
        "by",
        "with",
        "t/a",
        "trading",
        "as",
        "others",
        "another",
        "anor",
        "ors",
        "nominees",
        "re",
    ]
)
_BREAK_BEFORE = frozenset(
    [
        "in",
        "after",
        "before",
        "as",
        "then",
        "therefore",
        "see",
        "also",
        "cf",
        "per",
        "and",
        "but",
        "following",
        "applying",
        "applied",
        "considered",
        "from",
        "by",
        "of",
        "the",
        "under",
        "that",
        "citing",
        "distinguishing",
        "distinguished",
        "approved",
        "approving",
        "overruled",
        "as",
        "both",
        "e.g.",
        "eg",
        "compare",
        "where",
        "contrast",
        "since",
        "with",
        "while",
        "although",
        "because",
        "to",
        "on",
    ]
)
_NAME_REACH = 260


def _left_party(text: str, low: int, versus: int) -> int | None:
    """Return where the first party's name starts."""
    start = None
    depth = 0
    for match in reversed(list(_WORD.finditer(text, low, versus))):
        word = match[0]
        depth += word.count(")") - word.count("(")
        bare = word.lstrip("(\"'\u201c\u2018[")
        lower = bare.lower().rstrip(",")
        if depth > 0:
            if word.startswith("(") and depth == 0:
                start = match.start()
            continue
        if start is not None and re.search(r"[.;:?!]$", word) and not re.fullmatch(
            r"(?:[A-Z]\.){1,4}|(?:Mr|Mrs|Dr|Co|Ltd|St|Bros|Inc|No|Messrs)\.", bare
        ):  # fmt: skip
            break
        if word.endswith(")") and start is None and "(" in word:
            start = match.start()
        elif bare[:1].isupper() or bare[:1].isdigit() or bare[:1] == "@":
            if lower in _BREAK_BEFORE and start is not None and lower != "the":
                break
            start = match.start() + len(word) - len(bare) if bare != word else match.start()
            if bare != word and word[0] in "\"'\u201c\u2018[":
                break
        elif word.startswith("(") or lower in _LINKING:
            continue
        else:
            break
    return start


def _trim_lead(text: str, start: int, versus: int) -> int:
    """Drop words before the first party, as in "After", "In" or "the Scotland Act 1998 and"."""
    left = text[start:versus]
    cut = 0
    for match in re.finditer(
        r"\b(?:Act|Rules|Regulations|Order)\s{1,3}[0-9]{4},?\s{1,3}(?:and|or)\s{1,3}|\sin\s{1,3}(?=[A-Z])",
        left,
    ):
        if left.count("(", 0, match.start()) <= left.count(")", 0, match.start()):
            cut = match.end()
    first = re.match(r"(\S+)\s{1,3}(?=[A-Z@(0-9])", left[cut:])
    if first and first[1].lower().rstrip(",") in _BREAK_BEFORE:
        cut += first.end()
    return start + cut


def case_name(text: str, end: int, floor: int) -> tuple[int, int] | None:
    """Return the span of the case name that ends just before a citation at ``end``."""
    low = max(floor, end - _NAME_REACH)
    stop = end
    while stop > low and text[stop - 1] in " \t\r\n\u00a0,(\"'\u201d\u2019":
        stop -= 1
    if stop <= low:
        return None
    paragraph = text.rfind("\n\n", low, stop)
    low = paragraph + 2 if paragraph >= 0 else low
    last = None
    for match in _VERSUS.finditer(text, low, stop):
        last = match
    if last:
        # "Smith v Jones (1854) 9 Exch 341 and ..." must not swallow the text in between.
        right = text[last.end() : stop]
        # The second party cannot contain the end of a sentence.
        if right[:1].isupper() or right[:1] in "([\"'\u201c0123456789" or right.startswith("the "):
            broken = re.search(
                r"(?<![A-Z])(?<!Co)(?<!Ltd)(?<!No)(?<!Inc)(?<!Bros)[.;?!]\s{1,3}[A-Z]", right
            )
            if not broken and right[-1] != ":" and right.count("(") <= right.count(")") + 1:
                start = _left_party(text, low, last.start())
                if start is not None:
                    return _trim_lead(text, start, last.start()), stop
        return None
    for match in _SINGLE.finditer(text, low, stop):
        last = match
    if last and len(text[last.end() : stop].split()) <= 12 and not re.search(
        r"[;?!]|\.\s", text[last.end() : stop]
    ):  # fmt: skip
        return last.start(), stop
    return None


@dataclass(slots=True)
class _Citation:
    start: int
    end: int
    rule: str
    score: float
    work: str | None
    jurisdiction: str
    court: str | None = None
    year: str | None = None
    url: str | None = None
    candidates: tuple[str, ...] = ()
    fields: dict[str, str] = field(default_factory=dict)
    pinpoint: tuple[tuple[str, str], ...] = ()
    parts: tuple[Part, ...] = ()
    title: str | None = None
    lead: int | None = None
    after: int = 0


def _neutral(text: str) -> Iterable[_Citation]:
    table = _NEUTRAL.get()
    for match in table.pattern.finditer(text):
        code = " ".join(match["code"].split()).upper()
        written = match["code"]
        if len(code) < 4 and (written.islower() or match[0][0] == "("):
            continue  # "(2015) cat 5" is a cable
        middle, suffix = match["middle"], match["suffix"]
        division = re.sub(r"[.\s]|Court", "", middle or suffix or "").upper()
        division = _DIVISION_ALIASES.get(division, division)
        court = table.courts.get((code, division))
        end = match.end()
        if court is None and suffix and not middle:
            # "[2020] UKSC 5 (Note)" keeps the court and leaves the bracket out.
            court = table.courts.get((code, ""))
            if court:
                end = match.end("number")
        if court is None and code not in _SHARED_NUMBERS and code != "SC":
            if not any(c == code for c, _ in table.courts):
                continue
            yield _Citation(match.start(), end, "neutral-unknown-division", 0.4, None,
                            _jurisdiction_of_code(code, table), year=match["year"])  # fmt: skip
            continue
        year, number = match["year"], match["number"].upper().replace(" ", "")
        if number.isdigit():
            number = str(int(number))  # "UKFTT 00123" and "UKFTT 123" are one case
        if code == "UKPC" and number.startswith("D"):
            court = table.courts[("UKPC", "D")]
        if code == "SC" and court is None:
            if not middle or not middle.isupper():
                continue
            key = f"sc/{middle.lower()}"
        elif code in _SHARED_NUMBERS and (int(year) >= _SHARED_SINCE or court is None):
            key = code.lower()
        else:
            assert court is not None  # noqa: S101
            key = court.id
        sure = court is not None and (court.start_year is None or int(year) >= court.start_year)
        citation = _Citation(
            match.start(), end, "neutral" if sure else "neutral-retrospective",
            1.0 if sure else 0.8, f"ukncn:{key}/{year}/{number.lower()}",
            court.jurisdiction if court else _jurisdiction_of_code(code, table),
            court.id if court else None, year,
        )  # fmt: skip
        if court is None:
            citation.fields["court_code"] = f"{table.codes[code]} {middle or ''}".strip()
        elif number.isdigit():
            if court.on_find_case_law and sure:
                citation.url = f"{FIND_CASE_LAW}{court.id}/{year}/{number}"
            if court.bailii_path and code in _BAILII_BY_NUMBER:
                citation.fields["bailii"] = f"{BAILII}{court.bailii_path}/{year}/{number}.html"
        yield citation


def _other_neutral(text: str) -> Iterable[_Citation]:
    """Find the older and looser forms, such as "UKEAT/0123/19" and "2016 SC EDIN 12"."""
    table = _NEUTRAL.get()
    for match in _UNSPACED.finditer(text):
        court = table.courts.get((match["code"], ""))
        if court:
            yield _Citation(
                match.start(), match.end(), "neutral", 0.8,
                f"ukncn:{court.id}/{match['year']}/{match['number']}",
                court.jurisdiction, court.id, match["year"],
            )  # fmt: skip

    for match in _EMPLOYMENT_APPEAL.finditer(text):
        year = 2000 + int(match["year"])
        yield _Citation(
            match.start(), match.end(), "neutral", 0.95,
            f"ukncn:ukeat/{year}/{match['number']}", "gb", "ukeat", str(year),
        )  # fmt: skip
    for match in _SHERIFF_COURT.finditer(text):
        court = table.courts.get(("SC", match["division"]))
        if court:
            yield _Citation(
                match.start(), match.end(), "neutral", 0.9,
                f"ukncn:{court.id}/{match['year']}/{match['number']}", "gb-sct", court.id, match["year"],
            )  # fmt: skip


def _jurisdiction_of_code(code: str, table: _NeutralTable) -> str:
    return next((c.jurisdiction for (k, _), c in table.courts.items() if k == code), "gb")


def _reports(text: str) -> Iterable[_Citation]:
    table = _REPORTS.get()
    for pattern in (_VOLUME_INSIDE, _REPORT, _NO_BRACKETS):
        for match in pattern.finditer(text):
            groups = match.groupdict()
            abbr = _squash(match["abbr"])
            if pattern is _VOLUME_INSIDE:
                abbr = "LR" + abbr
            series = " ".join(
                (groups.get("series") or "").strip(" ()\n\t").replace(".", "").split()
            )
            known = table.get(abbr + (f"({series.replace(' ', '')})" if series else ""), ())
            if known:
                series = ""
            else:
                known = table.get(abbr, ())
            volume = (match["volume"] or "").strip()
            opened = groups.get("open")
            style = {"[": "square", "(": "round", None: "none"}[opened]
            fit = [
                r for r in known
                if (r.volume != "required" or volume)
                and (len(abbr) > 2 or r.year_style in {style, "either"} or style == "none" or abbr == "SC")
            ]  # fmt: skip
            # "[2019] 12 M 34" has the shape of a citation only for the old Scottish reports.
            if len(abbr) == 1 and (style == "square") != (abbr == "P"):
                continue
            if not fit:
                continue
            exact = [r for r in fit if _in_years(r, int(match["year"]))]
            if not exact and len(abbr) == 1:
                continue
            exact = exact or fit
            report = exact[0]
            place = f"{volume}/{match['page']}" if volume else match["page"]
            if series:
                place = f"{series.lower().replace(' ', '-')}/{place}"
            slug = _slug(report)
            # In the older style the volume says where to look and the year is only a help.
            if volume and (
                report.year_style == "round" or (style == "round" and report.volume == "required")
            ):
                work = f"ukrep:{slug}/{place}"
            else:
                work = f"ukrep:{slug}/{match['year']}/{place}"
            right = report.year_style in {style, "either"} and _in_years(report, int(match["year"]))
            fields = {"report": report.name, "reporter": report.abbr, "page": match["page"]}
            if volume:
                fields["volume"] = volume
            if series:
                fields["series"] = series
            yield _Citation(
                match.start(), match.end(), "report" if right else "report-odd-style",
                0.95 if right else 0.6, work if len(exact) == 1 else None, report.jurisdiction,
                year=match["year"], fields=fields,
                candidates=() if len(exact) == 1 else tuple(f"ukrep:{r.abbr}" for r in exact),
            )  # fmt: skip


def _with_following(text: str, found: list[_Citation]) -> list[_Citation]:
    """Add reports without a year after another citation, as in "9 Exch 341, 156 ER 145"."""
    table = _REPORTS.get()
    result: list[_Citation] = []
    for index, citation in enumerate(found):
        result.append(citation)
        limit = found[index + 1].start if index + 1 < len(found) else len(text)
        while match := _FOLLOWING.match(text, result[-1].end):
            known = [r for r in table.get(_squash(match["abbr"]), ()) if r.volume == "required"]
            if len(known) != 1 or match.end() > limit:
                break
            report = known[0]
            result.append(
                _Citation(
                    match.start("volume"), match.end(), "report-no-year", 0.8,
                    f"ukrep:{_slug(report)}/{match['volume']}/{match['page']}",
                    report.jurisdiction, year=citation.year,
                    fields={"report": report.name, "reporter": report.abbr,
                            "page": match["page"], "volume": match["volume"]},
                )
            )  # fmt: skip
    return result


def _slug(report: Report) -> str:
    return re.sub(
        r"[^a-z0-9]+", "-", report.abbr.lower().replace("&", "and").replace("'", "")
    ).strip("-")


def _in_years(report: Report, year: int) -> bool:
    return (report.start_year or 0) - 1 <= year <= (report.end_year or 9999) + 1


def _pinpoint(text: str, citation: _Citation) -> None:
    citation.after = citation.end
    match = _AT_PARAGRAPH.match(text, citation.end)
    if match:
        unit, value = "paragraph", match["word"] or match["square"]
        group = "word" if match["word"] else "square"
    elif citation.rule.startswith("report") and (match := _AT_PAGE.match(text, citation.end)):
        group = "page" if match["page"] else "bare"
        unit, value = "page", match[group]
        if group == "bare" and int(value) < int(re.sub(r"\D", "", citation.fields["page"]) or 0):
            return
    else:
        return
    citation.pinpoint = ((unit, value),)
    citation.parts = (*citation.parts, Part("pinpoint", match.start(group), match.end(group)))
    citation.after = match.end()


class UKCases:
    """Finds neutral citations and law reports, with the case name and pinpoint."""

    spec = ExtractorSpec(
        id="uk.cases",
        version="1.0.0",
        kinds=frozenset({"citation.case"}),
        locales=frozenset({"en"}),
        relations=frozenset({"citation.parallel"}),
        triggers=None,
    )

    def load(self) -> None:
        """Read the data files now, so that the first document is not slow."""
        _NEUTRAL.get()
        _REPORTS.get()

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:  # noqa: ARG002
        """Yield one candidate for each citation. Parallel citations link to the first."""
        closed = closed_up(view.text)
        return closed.restore(self._find(closed.text))

    def _find(self, text: str) -> Iterator[Candidate]:
        found: list[_Citation] = []
        for citation in sorted(
            (*_neutral(text), *_other_neutral(text), *_reports(text)),
            key=lambda c: (c.start, -c.score, -c.end),
        ):
            if not found or citation.start >= found[-1].end:
                found.append(citation)
        found = _with_following(text, found)
        for index, citation in enumerate(found):
            before = found[index - 1] if index else None
            _pinpoint(text, citation)
            if before and _BETWEEN.fullmatch(text, before.after, citation.start):
                citation.lead = before.lead if before.lead is not None else index - 1
                citation.title = before.title
                continue
            span = case_name(text, citation.start, before.after if before else 0)
            if span:
                citation.title = " ".join(text[span[0] : span[1]].split())
                citation.parts = (*citation.parts, Part("case_name", *span))
        for index, citation in enumerate(found):
            tail = "/".join(f"{unit}_{value}" for unit, value in citation.pinpoint)
            place = f"{citation.work}#{tail}" if tail and citation.work else citation.work
            url = citation.url
            if url and citation.pinpoint and citation.pinpoint[0][0] == "paragraph":
                url = f"{url}#para_{citation.pinpoint[0][1]}"
            status = "resolved" if citation.work else "unresolved"
            yield Candidate(
                kind="citation.case",
                start=citation.start,
                end=citation.end,
                value=ReferenceValue(
                    jurisdiction=citation.jurisdiction,
                    status="ambiguous" if citation.candidates else status,  # type: ignore[arg-type]
                    id=place,
                    work_id=citation.work,
                    pinpoint=citation.pinpoint,
                    candidates=citation.candidates,
                    title=citation.title,
                    court=citation.court,
                    date=citation.year,
                    url=url,
                    fields=tuple(citation.fields.items()),
                ),
                raw_score=citation.score,
                rule_id=citation.rule,
                parts=citation.parts,
                key=f"c{index}",
                links=(Link(kind="citation.parallel", key=f"c{citation.lead}"),)
                if citation.lead is not None
                else (),
            )
