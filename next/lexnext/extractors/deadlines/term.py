"""Reading how long the contract itself runs.

Renewal notices are counted back from "the expiration of the Initial Term", a
day that few contracts write down. Most give a start and a length: "The initial
term shall begin on the Effective Date and continue for three (3) years".
"""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from .dates import DateMention
from .quantities import Quantity
from .scan import Link, PeriodItem
from .trigger import event_at

_CONTRACT: Final = r"(?:agreement|contract|licen[cs]e|lease)"


@dataclass(frozen=True, slots=True)
class TermRule:
    """One sentence that says when a term of the contract starts and ends."""

    start: int
    end: int
    name: str
    """``initial`` for the initial term, ``contract`` for the whole, or a defined name."""
    begins: tuple[int, int] | None
    """Position of the event that starts the term. ``None`` when the sentence has none."""
    period: Quantity | None = None
    ends_on: DateMention | None = None
    to_anniversary: bool = False
    """Whether the text names the anniversary itself: "until the third anniversary"."""
    day_before: bool = False
    """Whether it ends the day before that: "the day prior to the third anniversary"."""
    stated: Link | None = None
    """The words joining a period to both written dates, including any counting rule."""


_SUBJECT: Final = re.compile(
    rf"\b(?:(?P<initial>(?i:(?:initial|original|primary|base))\s+(?i:term|period)\b)"
    rf"|(?P<whole>(?i:term|duration)\s+of\s+(?i:this|the)\s+(?i:{_CONTRACT})\b"
    rf"|(?i:this\s+{_CONTRACT})(?=\s+(?i:shall|will|is|commences|begins|becomes|takes|remains|continues|expires|has)\b)"
    r"|(?i:the)\s+[\"“]?(?i:term)\b(?!\s+(?i:sheet|loan)))"
    r"|(?P<named>[A-Z][a-z]+\s+Term)\b)"
)
# "during the term of this Agreement and for two years": the term is mentioned, not set.
_MENTIONED: Final = re.compile(
    r"\b(?:during|throughout|within|for|of|after|following|upon|until|if|by|in|under|on|to|than|with|extend\w*|"
    r"renew\w*|any|event|remainder)\s+(?:that\s+)?"
    r"(?:(?:the|said|such|this|then[- ]current|entire|an?)\s+)*"
    r"[\"“]?$",
    re.IGNORECASE,
)
_SETS: Final = re.compile(
    r"[\"”)]*(?:\s*\([^()]{0,80}\))?(?:\s*,?\s*(?:of|under)\s+(?:this|the)\s+(?:[\w’']+\s*){1,4}?)?[\"”)]*(?:\s*\([^()]{0,80}\))?\s*,?\s*"
    r"(?:shall|will|is|are|means?|commences?|begins?|starts?|becomes?|takes|remains?|continues?|expires?|has|:|for|from|runs?|lasts?)"
    r"(?!\s+(?:be\s+)?(?:early\s+|earlier\s+)?(?:terminated|surviv\w+|not))(?=\W)",
    re.IGNORECASE,
)
_SENTENCE_END: Final = re.compile(r"\.(?=\s+[A-Z\d(\"“]|\s*$)|;|\n\s*\n")
# "The term shall, unless sooner terminated by the parties, expire in five years"
_ASIDE: Final = re.compile(
    r",\s*(?:subject\s+to|unless|except|notwithstanding)\b[^,.;]*,|(?<=shall),?\s+unless\b[^,.;]*,",
    re.IGNORECASE,
)
_RENEWAL: Final = re.compile(
    r"\b(?:renew\w*|extend(?:ed|s)?\s+(?:automatically|for\s+(?:an\s+)?(?:additional|successive|further))|automatic\w*|"
    r"thereafter\s+(?:for|be|shall|continue)|additional|successive|unless|provided|notwithstanding|subject\s+to|if\s+either|"
    r"notice|during|(?<!day\s)prior\s+to|except)\b",
    re.IGNORECASE,
)
_BEGINS: Final = re.compile(
    r"\b(?:commenc\w+|begin\w*|start\w*|effective|in\s+(?:force|effect)|enter\w*\s+into\s+(?:force|effect)|run\w*)\s+"
    r"(?:immediately\s+)?(?:on|upon|as\s+of|from|with|at)\s+(?:and\s+as\s+of\s+)?",
    re.IGNORECASE,
)
_LASTS: Final = re.compile(
    r"\b(?:for|be|is|of|means|mean|:|has|last|extend|expires?|end|ends|ending|terminates?|in|until|continue|full|initial|minimum|"
    r"through|to|a|the|on)\s+(?:(?:for|a|an|the|term|period|of|initial|full|fixed|minimum|on|in|date|that|which|is|day|total)\s+)*"
    r"(?:(?:prior\s+to|before|preceding)\s+(?:the\s+)?)?[\[(]?\s*$",
    re.IGNORECASE,
)
_UNTIL: Final = re.compile(
    r"\b(?:until|through|(?:ends?|ending|expir\w+|terminat\w+|conclud\w+)(?:\s+on)?|to|till)\s+"
    r"(?:and\s+including\s+)?(?:(?:midnight|[\d:]+\s*[ap]\.?m\.?,?)\s+)?(?:on\s+)?(?:the\s+)?$",
    re.IGNORECASE,
)
_DAY_BEFORE: Final = re.compile(
    r"\bday\s+(?:immediately\s+)?(?:prior\s+to|before|preceding)\s+(?:the\s+)?$", re.IGNORECASE
)
_FROM: Final = re.compile(r"\bfrom\s+(?:and\s+including\s+)?$", re.IGNORECASE)
_WHICH_FIRST: Final = re.compile(
    r"\b(?:earlier|earliest|later|latest|first|last|longer|shorter)\s+(?:to\s+occur\s+)?of\b",
    re.IGNORECASE,
)
_LINKS: Final = frozenset(["after", "before"])


def find_terms(
    text: str, periods: Sequence[PeriodItem], dates: Sequence[DateMention]
) -> tuple[TermRule, ...]:
    """Return the sentences that fix how long the contract runs."""
    found: list[TermRule] = []
    for match in _SUBJECT.finditer(text):
        if found and match.start() < found[-1].end:
            continue
        if _MENTIONED.search(text, max(0, match.start() - 60), match.start()):
            continue
        if not _SETS.match(_ASIDE.sub("", text[match.end() : match.end() + 400])):
            continue
        limit = min(len(text), match.end() + 450)
        stop = _SENTENCE_END.search(text, match.end(), limit)
        end = stop.start() if stop else limit
        aside = _ASIDE.sub(lambda m: "~" * len(m[0]), text[match.end() : end])
        if later := _RENEWAL.search(aside):
            end = match.end() + later.start()
        if rule := _read(text, match, end, periods, dates):
            found.append(rule)
    return tuple(found)


def _read(
    text: str,
    subject: re.Match[str],
    end: int,
    periods: Sequence[PeriodItem],
    dates: Sequence[DateMention],
) -> TermRule | None:
    begin = subject.end()
    name = "contract"
    if subject["initial"]:
        name = "initial"
    elif subject["named"]:
        name = " ".join(subject["named"].lower().split())
        name = "initial" if name == "initial term" else name
    starts = _BEGINS.search(text, begin, end)
    begins = event_at(text, starts.end()) if starts else None
    inside = [d for d in dates if begin <= d.start and d.end <= end]
    ends_on = next(
        (d for d in inside if d.value and _UNTIL.search(text, max(begin, d.start - 45), d.start)),
        None,
    )
    if begins is None and (
        opening := next(
            (d for d in inside if _FROM.search(text, max(begin, d.start - 20), d.start)), None
        )
    ):
        begins = (opening.start, opening.end)
    item = next(
        (
            p
            for p in periods
            if begin <= p.quantity.start < end
            and p.quantity.unit in ("month", "year", "day", "week")
            and not (p.quantity.business or p.quantity.mixed or p.quantity.low is not None)
            and p.quantity.count
            and _LASTS.search(text, max(begin - 2, p.quantity.start - 60), p.quantity.start)
        ),
        None,
    )
    if item is None and ends_on is None:
        return None
    anniversary = day_before = False
    if item is not None:
        head = text[max(0, item.quantity.start - 40) : item.quantity.start]
        if re.search(r"\b(?:month|quarter|year)\s+(?:in|during)\s+which\b", head):
            return None  # "the last day of the month in which the fifth anniversary falls"
        anniversary = text[item.quantity.start : item.quantity.end].endswith("anniversary")
        anniversary |= text[item.quantity.end :].lstrip()[:11].lower() == "anniversary"
        day_before = anniversary and _DAY_BEFORE.search(head) is not None
        link = item.link
        if link and link.trigger and link.relation in _LINKS:
            if link.relation == "before":
                return None
            words = text[slice(*link.trigger)].lower()
            if words not in ("thereafter", "hereafter"):
                begins = link.trigger
    if begins is not None:
        first = begins[0]
        begins = next(((d.start, d.end) for d in dates if d.start <= first < d.end), begins)
    last = max(item.quantity.end if item else 0, ends_on.end if ends_on else 0)
    quantity = item.quantity if item else None
    if _WHICH_FIRST.search(text, begin, last):
        return None  # "until the earlier of the fifth anniversary and ..."
    link = item.link if item else None
    stated = link if link and link.bounds and link.bounds[1] == ends_on else None
    return TermRule(
        subject.start(), last, name, begins, quantity, ends_on, anniversary, day_before, stated
    )


_END_OF: Final = re.compile(
    r"(?:the\s+)?(?:date\s+of\s+(?:the\s+)?)?(?:end|expir(?:ation|y)|conclusion|completion|close)(?:\s+date)?\s+of\s+"
    r"(?:the|this|such|said|its|any)?\s*(?:\d{1,3}\s+(?=initial))?"
    r"(?P<which>(?:(?:then|initial|original|primary|base|current|existing|applicable|[a-z]+)[\s-]+)*?)"
    r"(?:(?:\w+[\s-]+)?\(?\d*\)?[\s-]*(?:year|month)['’]?s?[\s-]+)?"
    rf"(?P<noun>term|{_CONTRACT})(?:\s+(?:of\s+this\s+\w+|hereof))?"
    r"(?P<renewal>\s*,?\s*(?:or|and)\s+(?:of\s+)?(?:any|each|the\s+then|such)\s+[^,.;]*?\b(?:renew|exten|success|additional)[^.;]*)?",
    re.IGNORECASE,
)
_FIRST: Final = re.compile(r"\b(?:initial|original|primary|base)\b", re.IGNORECASE)
_LATER_TERM: Final = re.compile(
    r"\b(?:renew\w*|exten\w+|additional|successive|second|subsequent|each)\b", re.IGNORECASE
)
_ORDINARY: Final = re.compile(
    r"(?:(?:then|initial|original|primary|base|current|existing|applicable)[\s-]+)*", re.IGNORECASE
)


def term_named(words: str) -> str | None:
    """Return which term an event ends: "the expiration of the Initial Term" is ``initial``.

    Returns ``None`` for other events, and for the end of a renewal.
    """
    match = _END_OF.fullmatch(words)
    if match is None:
        return None
    which = match["which"].strip()
    if _LATER_TERM.search(which):
        return None
    if _FIRST.search(which):
        return "initial"
    if _ORDINARY.fullmatch(match["which"]):
        return "contract"
    return f"{' '.join(which.lower().split())} {match['noun'].lower()}"


def choose_terms(rules: Sequence[TermRule], name: str) -> list[TermRule]:
    """Return the rules that can fix the end of the named term."""
    exact = [rule for rule in rules if rule.name == name]
    if name != "contract" and (exact or name != "initial"):
        return exact
    return [rule for rule in rules if rule.name in ("initial", "contract")]
