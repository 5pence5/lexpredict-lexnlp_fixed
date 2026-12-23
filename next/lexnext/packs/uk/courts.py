# ruff: noqa: E501
"""Finds the names of UK courts and tribunals."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.resources import files

from lexnext import Candidate, Context, ExtractorSpec, LazyResource, ReferenceValue, TextView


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
        "Supreme Court", "High Court", "Court of Appeal", "Crown Court", "County Court", "Family Court",
        "Chancery Division", "Commercial Court", "Youth Court", "Companies Court", "Court Martial",
        "Divisional Court", "Court of Chancery", "House of Lords", "Privy Council", "Family Division",
        "Bankruptcy Court", "Divorce Court", "Juvenile Court", "High Court of Justice", "Election Court",
        "Coroners' Court", "Coroner's Court", "Court of Criminal Appeal", "Planning Court",
        "Court of Probate", "District Court", "Magistrates' Court", "Magistrates' Courts",
    }
)  # fmt: skip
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
_COURTS_OF = re.compile(
    r"\b(?:(?P<adjective>English|Scottish|Welsh|Northern Irish)\s{1,3}[Cc]ourts?|"
    r"[Cc]ourts?\s{1,3}of\s{1,3}(?P<place>England(?:\s{1,3}(?:and|&)\s{1,3}Wales)?|Scotland|Northern\s{1,3}Ireland|"
    r"Wales|the\s{1,3}United\s{1,3}Kingdom))\b"
)
_PLACES = {
    "english": "gb-eaw", "welsh": "gb-eaw", "england": "gb-eaw", "wales": "gb-eaw",
    "scottish": "gb-sct", "scotland": "gb-sct", "northern": "gb-nir", "the": "gb",
}  # fmt: skip
_UK_SIGNS = re.compile(
    r"\b(?:England|Scotland|Wales|Northern Ireland|United Kingdom|UK|EWHC|EWCA|UKSC|UKHL|CSOH|CSIH|"
    r"NIQB|NIKB|King's Bench|Queen's Bench|Senior Courts|solicitor|barrister|\u00a3)|\u00a3"
)
_SPOKEN_CODES = frozenset({"EAT", "CAT"})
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
    words = [
        re.escape(name).replace(r"\ ", r"\s{1,3}").replace("'", "['\u2019]")
        for name in sorted(found, key=len, reverse=True)
    ]
    return _Names(re.compile(rf"(?<![A-Za-z])(?:{'|'.join(words)})(?![A-Za-z])"), found)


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

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Yield one candidate for each named court."""
        text = view.text
        names = _NAMES.get()
        laws = [
            law
            for kind in ("citation.legislation", "citation.rule")
            for law in context.results(kind)
            if isinstance(law.value, ReferenceValue) and law.value.status == "resolved"
        ]
        spans = sorted((law.start, law.end) for law in laws)
        british: bool | None = True if laws else None
        for match in names.pattern.finditer(text):
            place = bisect_right(spans, (match.start(), 1 << 60)) - 1
            if place >= 0 and spans[place][1] > match.start():
                continue  # the Employment Tribunals Act 1996
            name = _plain(match[0])
            courts = names.courts[name]
            shared = name in _SHARED
            if shared:
                if _ELSEWHERE.match(text, match.end()):
                    continue
                if british is None:
                    british = _UK_SIGNS.search(text) is not None
                if not british:
                    continue
            start = match.start()
            fields: dict[str, str] = {}
            seat = _SEAT.search(text, max(0, start - 60), start) if name in _SEATED else None
            if seat and seat["seat"].split()[0] not in _NOT_SEATS:
                fields["seat"] = " ".join(seat["seat"].split())
                start = seat.start("seat")
            ids = tuple(f"ukcourt:{c.id}" for c in courts)
            only = courts[0] if len(courts) == 1 else None
            yield Candidate(
                kind="citation.court",
                start=start,
                end=match.end(),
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
            word = (match["adjective"] or match["place"]).split()[0].lower()
            code = _PLACES[word]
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
