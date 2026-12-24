# ruff: noqa: E501
"""Finds the names of UK courts and tribunals."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib.resources import files

from lexnext import Candidate, Context, ExtractorSpec, LazyResource, ReferenceValue, TextView
from lexnext.scanning import Scanner

from .layout import Closed, closed_up
from .legislation import BRITISH


@dataclass(frozen=True, slots=True)
class Court:
    """One court or tribunal, or one division of it."""

    id: str
    code: str | None
    division: str | None
    name: str
    names: tuple[str, ...]
    jurisdiction: str
    pattern_style: str
    start_year: int | None
    end_year: int | None
    on_find_case_law: bool
    bailii_path: str | None


def _load_courts() -> tuple[Court, ...]:
    raw = json.loads(files(__package__).joinpath("data", "courts.json").read_text("utf-8"))
    return tuple(
        Court(
            row["id"], row["code"], row["division"], row["name"], tuple(row["names"]),
            row["jurisdiction"], row["pattern_style"], row["start_year"], row["end_year"],
            row["fcl"], row["bailii_path"],
        )
        for row in raw
    )  # fmt: skip


COURTS = LazyResource(_load_courts)

# Courts of this name exist in many countries, so the name alone settles little.
_SHARED = frozenset(
    {
        "Administrative Court", "Business List", "Revenue List", "Financial List", "Competition List",
        "Court of King's Bench", "Court of Queen's Bench", "Queen's Bench Division", "King's Bench Division",
        "Queen's Bench", "King's Bench", "Parole Board", "Upper Tribunal", "Lands Tribunal", "Copyright Tribunal",
        "Patents Court", "Admiralty Court", "Mercantile Court", "Property Chamber", "Tax Chamber",
        "Lands Chamber", "Exchequer Court", "Court of Exchequer", "Assize Court", "Assizes", "EAT", "CAT",
        "county court", "crown court", "magistrates' court", "employment tribunal", "Employment Tribunal",
        "Employment Tribunals", "Industrial Tribunal", "Industrial Tribunals", "Coroners Court",
        "Court of Common Pleas", "Consistory Court", "Consistory Courts", "Technology and Construction Court",
        "Employment Appeal Tribunal", "Mental Health Review Tribunal", "Appeals List", "High Court Judge",
        "Supreme Court", "High Court", "Court of Appeal", "Crown Court", "County Court", "Family Court",
        "Chancery Division", "Commercial Court", "Youth Court", "Companies Court", "Court Martial",
        "Divisional Court", "Court of Chancery", "House of Lords", "Privy Council", "Family Division",
        "Bankruptcy Court", "Divorce Court", "Juvenile Court", "High Court of Justice", "Election Court",
        "Coroners' Court", "Coroner's Court", "Court of Criminal Appeal", "Planning Court",
        "Court of Probate", "District Court", "Magistrates' Court", "Magistrates' Courts",
    }
)  # fmt: skip
_SHARED_UPPER = frozenset(name.upper() for name in _SHARED)
_SEATED = frozenset(
    {
        "Sheriff Court",
        "Crown Court",
        "County Court",
        "Magistrates' Court",
        "Employment Tribunal",
        "Combined Court",
    }
)
_SITS_AT = frozenset({"Crown Court", "County Court", "Family Court"})
_SEAT = re.compile(
    r"(?<![A-Za-z])(?P<seat>[A-Z][a-z]+(?:[-\s](?:[A-Z][a-z]+|upon|on|of|and)){0,3})\s{1,2}$"
)
_NOT_SEATS = frozenset(
    {
        "The",
        "A",
        "An",
        "At",
        "In",
        "By",
        "To",
        "From",
        "That",
        "This",
        "Any",
        "Before",
        "And",
        "Each",
    }
)
_AT = re.compile(
    r"\s{1,2}(?:sitting\s{1,2})?(?:at|AT)\s{1,2}(?P<seat>[A-Z][A-Za-z]+(?:(?:[ -](?:upon|under|on|le|UPON|UNDER|ON|LE))?[ -][A-Z][A-Za-z]+){0,3})"
)
_CHAMBER = re.compile(
    r"\s{1,2}(?P<chamber>(?:[A-Z][A-Za-z&]+,?\s{1,2}){1,6}(?:Chamber|CHAMBER))\b(?:\s{1,2}\((?P<list>[A-Z][A-Za-z ]{2,40})\))?"
)
_A_JUDGE = re.compile(r"\s{1,2}(?:Judges?|JUDGES?|Rules?)\b")
_COURTS_OF = Scanner(
    r"\b(?:(?P<adjective>English|Scottish|Welsh|Northern Irish)\s{1,3}[Cc]ourts?|"
    r"[Cc]ourts?\s{1,3}of\s{1,3}(?P<place>England(?:\s{1,3}(?:and|&)\s{1,3}Wales)?|Scotland|Northern\s{1,3}Ireland|"
    r"Wales|the\s{1,3}United\s{1,3}Kingdom))\b"
)
_PLACES = {
    "english": "gb-eaw", "welsh": "gb-eaw", "england": "gb-eaw", "wales": "gb-eaw",
    "scottish": "gb-sct", "scotland": "gb-sct", "northern": "gb-nir", "the": "gb",
}  # fmt: skip
_NEAR = 1500
_WORD_BEFORE = re.compile(r"(?P<word>U\.\s?S\.|[A-Z][A-Za-z]+(?:['\u2019]s)?)\s{1,3}$")
_HARMLESS = frozenset(
    [
        "The",
        "A",
        "An",
        "In",
        "At",
        "By",
        "To",
        "From",
        "Before",
        "And",
        "Or",
        "Of",
        "For",
        "Any",
        "Each",
        "This",
        "That",
        "If",
        "When",
        "Where",
        "While",
        "As",
        "But",
        "His",
        "Her",
        "London",
        "English",
        "UK",
        "British",
        "Birmingham",
        "Manchester",
        "Leeds",
        "Bristol",
        "Cardiff",
        "Liverpool",
        "Newcastle",
        "Central",
        "Commercial",
        "Royal",
        "Under",
        "Our",
        "Your",
        "Its",
        "Whether",
        "However",
        "Although",
        "Since",
        "Until",
        "After",
        "On",
        "Both",
        "Either",
        "Neither",
        "THE",
    ]
)
_SPOKEN_CODES = frozenset({"EAT", "CAT"})
_SPOKEN = re.compile(r"\b(?:[Tt]he|THE)\s$")
_LOWER_CASE = frozenset(
    {"County Court", "Crown Court", "Magistrates' Court", "Employment Tribunal"}
)
_ELSEWHERE = re.compile(
    r"\s{0,3},?\s{0,3}(?:of|in|for)\s{1,3}(?:the\s{1,3})?(?!England|Scotland|Northern|Wales|United Kingdom|Justice|"
    r"Session|Appeal|Judicature|first)[A-Z]"
)


@dataclass(frozen=True, slots=True)
class _Names:
    pattern: re.Pattern[str]
    courts: dict[str, tuple[Court, ...]]


def _plain(name: str) -> str:
    return " ".join(name.replace("\u2019", "'").split())


def _load_names() -> _Names:
    found: dict[str, tuple[Court, ...]] = {}
    for court in COURTS.get():
        for name in {_plain(n).removeprefix("The ") for n in (court.name, *court.names)}:
            if len(name) > 5:
                found[name] = (*found.get(name, ()), court)
        for code in _SPOKEN_CODES & {court.code or ""}:
            found[code] = (court,)
        for name in _LOWER_CASE & {court.name}:
            found[name.lower()] = (court,)
    for name in [n for n in found if " " in n]:
        found[name.upper()] = found[name]  # "IN THE HIGH COURT OF JUSTICE"
    # Names with one first letter stand together, so that a place in the text tries only those.
    words: dict[str, list[str]] = {}
    for name in sorted(found, key=len, reverse=True):
        rest = re.escape(name[1:]).replace(r"\ ", r"\s{1,3}").replace("'", "['\u2019]")
        words.setdefault(name[0], []).append(rest)
    names = "|".join(f"{re.escape(first)}(?:{'|'.join(rest)})" for first, rest in words.items())
    letters = "".join(map(re.escape, words))
    return _Names(re.compile(rf"(?=[{letters}])(?<![A-Za-z])(?:{names})(?![A-Za-z])"), found)


_NAMES = LazyResource(_load_names)


class UKCourts:
    """Finds named courts, and phrases such as "the courts of England and Wales"."""

    spec = ExtractorSpec(
        id="uk.courts",
        version="1.0.0",
        kinds=frozenset({"citation.court"}),
        uses=frozenset({"citation.legislation", "citation.rule"}),
        locales=frozenset({"en"}),
    )

    def load(self) -> None:
        """Read the data files now, so that the first document is not slow."""
        _NAMES.get()

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Yield one candidate for each named court."""
        closed = closed_up(view.text)
        return closed.restore(self._find(closed, context))

    def _find(self, closed: Closed, context: Context) -> Iterator[Candidate]:
        text = closed.text
        names = _NAMES.get()
        laws = [
            law
            for kind in ("citation.legislation", "citation.rule")
            for law in context.results(kind)
            if isinstance(law.value, ReferenceValue) and law.value.status == "resolved"
        ]
        spans = sorted((closed.inside(law.start), closed.inside(law.end)) for law in laws)
        # Other packs report laws too. Only a British one shows that a court is British.
        british = sorted(
            (closed.inside(law.start), closed.inside(law.end))
            for law in laws
            if isinstance(law.value, ReferenceValue)
            and (law.value.jurisdiction or "").startswith("gb")
        )
        for match in names.pattern.finditer(text):
            place = bisect_right(spans, (match.start(), 1 << 60)) - 1
            if place >= 0 and spans[place][1] > match.start():
                continue  # the Employment Tribunals Act 1996
            name = _plain(match[0])
            courts = names.courts[name]
            shared = name in _SHARED or (name.isupper() and name in _SHARED_UPPER)
            if name in _SPOKEN_CODES and not _SPOKEN.search(
                text[max(0, match.start() - 5) : match.start()]
            ):
                continue
            if _A_JUDGE.match(text, match.end()):
                continue  # "First-tier Tribunal Judge Osei" is a person
            if shared:
                word = _WORD_BEFORE.search(text, max(0, match.start() - 30), match.start())
                if _ELSEWHERE.match(text, match.end()) or (
                    word and word["word"] not in _HARMLESS and name not in _SEATED
                ):
                    continue
                near = max(0, match.start() - _NEAR), match.end() + _NEAR
                law = bisect_right(british, (near[1], 0)) - 1
                if not (law >= 0 and british[law][1] > near[0]) and not BRITISH.search(text, *near):
                    continue
            start = match.start()
            fields: dict[str, str] = {}
            seat = _SEAT.search(text, max(0, start - 60), start) if name in _SEATED else None
            if seat and seat["seat"].split()[0] not in _NOT_SEATS:
                fields["seat"] = " ".join(seat["seat"].split())
                start = seat.start("seat")
            end = match.end()
            if name.title() in _SITS_AT and (at := _AT.match(text, end)) and not seat:
                fields["seat"] = " ".join(at["seat"].split()).title()
                end = at.end()
            elif name.lower() == "first-tier tribunal" and (part := _CHAMBER.match(text, end)):
                fields["chamber"] = " ".join(part["chamber"].split()).title()
                end = part.end()
            ids = tuple(f"ukcourt:{c.id}" for c in courts)
            only = courts[0] if len(courts) == 1 else None
            yield Candidate(
                kind="citation.court",
                start=start,
                end=end,
                value=ReferenceValue(
                    fields=tuple(fields.items()),
                    jurisdiction=courts[0].jurisdiction,
                    status="resolved" if only else "ambiguous",
                    form="named",
                    id=ids[0] if only else None,
                    work_id=ids[0] if only else None,
                    candidates=() if only else ids,
                    title=only.name if only else None,
                    court=only.id if only else None,
                ),
                raw_score=0.6 if shared else 0.95,
                rule_id="shared-name" if shared else "name",
            )
        for match in _COURTS_OF.finditer(text):
            code = _PLACES[(match["adjective"] or match["place"]).split()[0].lower()]
            yield Candidate(
                kind="citation.court",
                start=match.start(),
                end=match.end(),
                value=ReferenceValue(
                    jurisdiction=code,
                    form="named",
                    id=f"ukcourts:{code}",
                    work_id=f"ukcourts:{code}",
                    title="Courts of the jurisdiction",
                ),
                raw_score=0.9,
                rule_id="courts-of-a-place",
            )
