# SPDX-License-Identifier: MIT
"""Turn the core's extraction result into the facts the graph links.

It goes by kind names, parts and relations, and by the few fields it needs from
each value. It imports no extractor, so it works with whichever are installed,
and a kind that nobody extracted is simply missing from the graph.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date as calendar_date
from decimal import Decimal
from itertools import accumulate, pairwise
from typing import Any, Final, cast

from lexnext import Engine, Extraction, ExtractionResult, default_engine

from .agencies import agencies
from .appointments import with_appointment
from .condition_times import trim_demands
from .facts import (
    Amount,
    AmountKind,
    Clause,
    Deadline,
    Facts,
    Norm,
    NormKind,
    Party,
    Range,
    Reference,
    RefRelation,
    Relation,
    Term,
    Unit,
    joined_actions,
)
from .fit import is_time_of_term
from .intervals import Within
from .price_lists import payment_times
from .regular import listed_days, regular_times
from .timing import (
    BILLING_POINT,
    CHECK_CLOCK,
    CLOCK,
    TIME_UNIT,
    date_choices,
    event_trigger,
    frequency_only,
    read_date,
    read_length,
    read_relation,
)
from .timing import UNITS as _UNITS
from .who import _full_name, _quoted_alias

type Found = Extraction[object]

_SHORT: Final = 600
"""A longer definition is a clause of its own, and its times are not what the term means."""
_FIGURES: Final = frozenset({"money", "percent"})

_NORMS: Final[dict[str, NormKind]] = {
    "obligation": "obligation",
    "prohibition": "prohibition",
    "permission": "permission",
    "right": "right",
    "exemption": "exemption",
    "consequence": "obligation",
}
_RELATIONS: Final = frozenset({"refers_to", "subject_to", "notwithstanding", "breach_of"})
_GRAPH_INPUTS: Final = frozenset(
    {
        *_NORMS,
        *_FIGURES,
        "clause.numbered",
        "date",
        "deadline",
        "duration",
        "measure",
        "mention.party",
        "mention.reference",
        "party",
        "payment",
        "period.event",
        "period.lookback",
        "reference.clause",
        "term.definition",
        "term.use",
    }
)
_GRAPH_PREFIXES: Final = tuple(k + "." for k in sorted(_GRAPH_INPUTS))
_GRAPH_LINKS: Final = frozenset(
    {"clause.part_of", "mention.refers_to", "reference.points_to", "term.refers_to"}
)
_FIXES: Final = r"(?:un)?(?:cur|remed|rectif|correct)\w*"
_NOT_FIXED: Final = re.compile(
    rf"\b(?:if|unless|where|when)\b|\b(?:not|never|without)\b.*\b{_FIXES}|\bfail\w*\b|\buncured\b"
    r"|\bunremedied\b",
    re.I | re.S,
)
_DATE_CUE: Final = re.compile(
    r"\b(?:(?:on|at)\s+or\s+(?:before|after|prior\s+to|by)"
    r"|not?\s+(?:later|earlier|sooner)\s+than|not\s+before|(?:not\s+)?prior\s+to"
    r"|by|on|until|before|after|from|following|within|for|during|throughout"
    r"|(?:starting|commencing|beginning)\s+on|(?:at\s+least|not\s+less\s+than))"
    r"\s+(?:(?:a|the)\s+)?(?:period\s+of\s+)?$",
    re.I,
)
_CHARGES: Final = (
    r"(?:the |such )?(?:total |aggregate )?"
    r"(?:payments?|sum|amount|charges?|damages|penalt(?:y|ies)|fees?) "
)
_THEN_CAP: Final = re.compile(
    r"(?:(?:of delay|on (?:that|such|the) (?:sum|amount|balance)|including taxes"
    r"|or (?:any )?part (?:thereof|of (?:a|an) \w+)) )?"
    r"(?:but |provided (?:that )?|subject to |with |for )?"
    r"(?:up to|(?:no|not) more than|not (?:to )?exceed(?:ing)?"
    rf"|(?:{_CHARGES})?(?:shall |will )(?:in no (?:case|event)|not) exceed"
    rf"|(?:in no (?:case|event)|under no circumstances) (?:shall |will )?(?:{_CHARGES})?"
    r"(?:exceed|more than)"
    r"|(?:up to )?(?:a |the )?(?:maximum|cap)(?: (?:total|aggregate|payment|amount)){0,2}"
    r"(?: in the aggregate)? of|capped at)"
)
"""Only join an explicit limit on the rate. A second promise can have its own cap."""
_AND_LIMIT: Final = re.compile(r"\s+and\s+(?:a\s+)?maximum\s+of\s+", re.I)
_LIMIT_FOR: Final = re.compile(
    r"\s+(?:for|in)\s+(?!(?:the\s+)?(?:total|aggregate|all|any|each|every)\b)\w", re.I
)
_CHECK_LIMIT: Final = "Check how often the limit applies before calculating a total."
_RESET: Final = re.compile(
    r"\s+(?:for|in|on|during)\s+(?:any|each|every|a single)\s+(?:single\s+)?"
    r"(?:business\s+|calendar\s+)?(?:day|week|month|quarter|year|incident|event|breach)\b",
    re.I,
)
_PROMPT: Final = (
    r"(?:immediately|promptly|forthwith|at\s+once"
    r"|without\s+(?:(?:undue|unreasonable|unnecessary)\s+)?delay"
    r"|as\s+(?:soon|expeditiously|quickly)\s+as\s+(?:reasonably\s+)?(?:possible|practicable|feasible)"
    r"|(?P<noun>at\s+the\s+(?:first|earliest(?:\s+reasonable)?)\s+opportunity"
    r"|with\s+(?:all\s+)?reasonable\s+d[ie]spatch)"
    r"|in\s+a\s+timely\s+(?:manner|fashion)|on\s+a\s+timely\s+basis)"
)
_SOON: Final = re.compile(rf"\s*(?:{_PROMPT}|as\s+soon\s+as)\b", re.I)
"""Limits that give no number. For "monthly" and the like see ``regular.py``."""
_BILLING: Final = re.compile(
    r"(?:pay(?!\s+(?:attention|regard|heed|tribute)\b)|invoice|bill|remit"
    r"|be\s+(?:paid|payable|invoiced|billed)"
    r"|(?:submit|issue|send|deliver|provide|make)\s+"
    r"(?:(?:an?|the|each|its|such|properly|correctly|formatted|detailed|itemi[sz]ed|valid"
    r"|final|interim|monthly|electronic|written|tax|vat)\s+){0,4}(?:invoices?|payments?)"
    r"(?=$|\s*[,;:]|\s+(?:for|to|in|on|of|under|with|covering|relating|pursuant)\b))\b",
    re.I,
)
_BILLED_ITEM: Final = re.compile(
    r"\b(?:invoices?|charges?|costs?|expenses?|fees?|taxes|duties)\s+"
    r"(?:issued|received|submitted|sent|approved|incurred|charged|imposed|arising)\s+$",
    re.I,
)
_OTHER_BILLING_DETAIL: Final = re.compile(
    r"\b(?:within|dated|(?:and|or)\s+(?:submit|issue|send|deliver|provide|pay|return|invoice|report))\b",
    re.I,
)
_PROMPT_NOTICE: Final = re.compile(
    r"(?:prompt|immediate|timely)(?=\s+(?:(?:written|oral|formal|verbal)\s+)?(?:notice|notification)\b)",
    re.I,
)
_PROMPT_LEAD: Final = re.compile(rf"\b{_PROMPT}\s+$", re.I)
_PROMPT_EVENT: Final = re.compile(
    r"\s+(?:after|following|upon|from|(?P<before>before|prior\s+to))\s+(?=\w)",
    re.I,
)
_WITHIN: Final = re.compile(r"within\s+", re.I)
_PROVIDED_BY: Final = re.compile(r"\s+provided\s+(?:for\s+)?(?:in|by|under)\b", re.I)
_FIRST_DAY: Final = re.compile(
    r"(?:(?:on|at)\s+or\s+after|not\s+(?:before|prior\s+to)|not?\s+(?:earlier|sooner)\s+than)\b",
    re.I,
)
_OTHER_DAY: Final = "Check which date applies. The contract gives more than one possibility."
_EVENT_CHOICE: Final = re.compile(r"\b(?:earlier|later)\s+of\b", re.I)
_AT_CLOCK: Final = re.compile(rf"(?:\s*+,)?\s++at\s+{CLOCK.pattern}", re.I)
_CLOCK_STOP: Final = re.compile(r"[ap]\.m\.$", re.I)
_OFFSET: Final = r"\s+(?:after|before|following|from|of|prior\s+to|in\s+advance\s+of)\s+"
_OFFSET_FROM: Final = re.compile(_OFFSET + r"(?=\w)", re.I)
_TO_DAY: Final = re.compile(_OFFSET + r"(?:(?:[\w-]+\s+){0,6}dated\s+)?", re.I)
_OPERATIVE: Final = re.compile(r"(?:during|throughout|for\s+a\s+period\s+of)\b", re.I)
_SERVICE_NAME: Final = r"(?:response|resolution|turnaround|repair)\s+time"
_SERVICE_TIME: Final = re.compile(
    r"\b(?:(?P<with>with)|maintain|meet|ensure|provide|(?P<promise>guarantee)|(?P<also>and))\s+"
    rf"(?:(?:an?|the)\s+)?(?P<measure>(?:(?P<firm>maximum|guaranteed|required)\s+)?{_SERVICE_NAME})\s+"
    r"(?:of|(?P<cap>not\s+(?:exceeding|to\s+exceed)|of\s+no\s+more\s+than))\s+$",
    re.I,
)
_SERVICE_CEILING: Final = re.compile(
    rf"\b{_SERVICE_NAME}\s+(?:shall|must|will|may)\s+not\s+exceed\s+$", re.I
)
_NOT_SERVICE_LIMIT: Final = re.compile(
    r"\s+(?:or\s+(?:more|longer|greater)|per\s+(?:day|week|month|year))\b", re.I
)
_SERVICE_REPORT: Final = re.compile(
    r"(?:report|describe|record|list|disclose|measure|audit|summari[sz]e"
    r"|provide\s+(?:an?|the)\s+(?:report|list|breakdown))\b",
    re.I,
)
_HISTORIC: Final = re.compile(
    r"\b(?:incurred|paid|payable|accrued|earned|received|charged|invoiced|reported|"
    r"fees|costs|expenses|revenue|liability|damages)\b",
    re.I,
)
_CLOCK_CONTINUES: Final = re.compile(r"\s+(?:on|at)\s+|,\s+", re.I)
_DAY_LEAD: Final = re.compile(
    r"(?:the\s+)?(?:date\s+of\s+)?(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s+)?",
    re.I,
)
_INSTALMENTS: Final = re.compile(
    r"(?:on(?:\s+or\s+(?:before|prior\s+to))?|by|not?\s+later\s+than)\s+", re.I
)
_LAST_DATE: Final = re.compile(r"(?:\s*,\s*|\s+)and\s+", re.I)
_NEXT_DATE: Final = re.compile(
    r"\s*+,?\s*+and\s+(?:(?:again|also|then|subsequently|finally)\s+)?"
    r"(?=(?:by|on|at|before|prior\s+to|not?\s+later\s+than)\b)",
    re.I,
)
_PERIOD_END: Final = re.compile(
    r"\b(?:(?:on|at)\s+or\s+(?:before|prior\s+to|by|after)"
    r"|not?\s+(?:later|earlier|sooner)\s+than|not\s+before|(?:not\s+)?prior\s+to"
    r"|by|on|at|upon|before|after|following|until)\s+(?:the\s+)?(?:date\s+of\s+)?"
    r"(?:end|expiry|expiration|close|last\s+day)\s+of\s+(?:(?:the|an?)\s+)?(?:period\s+of\s+)?$",
    re.I,
)
_PERIOD_TITLE: Final = re.compile(
    r"\s+(?:(?:notice|cure|review|grace|waiting|payment|evaluation|initial)\s+)?(?:term|period)\b"
    r"|(?<=s)(?=\s*(?:[,;.)]|$))"
    r"|(?=\s+(?:after|following|from|subsequent\s+to|commencing|beginning|starting)\s+)",
    re.I,
)
_ANOTHER_END: Final = re.compile(r"\s*,?\s*(?:or|whichever)\b", re.I)
_BEFORE_PERIOD_END: Final = re.compile(rf"\b(?:{TIME_UNIT})s?\s+$", re.I)
_LIMIT_START: Final = re.compile(
    rf"\b(?:{_FIRST_DAY.pattern}|not\s+until|from|after|following|during|throughout"
    r"|(?P<bar>before|prior\s+to|until)"
    r"|(?:commencing|beginning|starting)(?:\s+(?:on|from))?)\s+(?:the\s+)?$",
    re.I,
)
_PERIOD_START: Final = re.compile(
    r"\b(?P<cue>on|upon|at|by|from|after|before|prior\s+to|following|until)\s+"
    r"(?P<event>(?:the\s+)?(?:start|beginning|commencement|first\s+day)\s+of\s+"
    r"(?:(?:the|an?)\s+)?)$",
    re.I,
)
_STRICT_DAY: Final = re.compile(r"(?:before|prior\s+to)\b", re.I)
_DAY_MODIFIER: Final = re.compile(r"\b(?:not|(?:on|at)\s+or)\s+$", re.I)
_RECEIPT: Final = (
    r"\b(?:(?P<cue>(?:on|at)\s+or\s+(?:before|after|prior\s+to)"
    r"|not?\s+(?:later|earlier|sooner)\s+than|not\s+(?:before|prior\s+to)"
    r"|upon|on|after|following|before|prior\s+to|by|from)\s+)?"
    r"(?P<event>(?:the\s+)?(?:[\w-]+['\u2019]s\s+)?receipt\s+of|receiving"
    r"|the\s+(?:day|date)\s+(?:on\s+which\s+)?(?:the\s+)?[\w-]+\s+receives)\s+"
    r"(?:(?:an?|the|such|its)\s+)?"
)
_RECEIVED_NOTICE: Final = re.compile(_RECEIPT + "$", re.I)
_RECEIVED_ITEM: Final = re.compile(_RECEIPT, re.I)
_DATED_ITEM: Final = re.compile(r"\bdated\s+", re.I)
_DATE_NOTE: Final = "Check which date applies. The day and month have more than one reading."
_PERIOD: Final = re.compile(r"\b(?:period|term|duration|life)\b", re.I)
_DAY_NAME: Final = re.compile(
    r"\b(?:date|deadline|closing|completion|expiry|expiration|maturity)$", re.I
)
_DAY_IS: Final = re.compile(
    r"""["'\u2019\u201d]?\s*(?:[:=]|\b(?:means|is(?:\s+defined\s+as)?|shall\s+(?:mean|be))\b)"""
    r"\s*(?:the\s+date\s+of\s+)?",
    re.I,
)
_DAY_FINISH: Final = re.compile(r"[\s.;,)]*")
_ARTICLE: Final = re.compile(r"^(?:the|an?)\s+", re.I)
_JUST_BEFORE: Final = 3  # "Until the Closing, the Seller shall ...", when the duty starts at "the"
_LONGER_NAME: Final = re.compile(r"[ \t]+[A-Z][a-z]+")
_EVENT_RELATION: Final[dict[str, Relation]] = {
    "during_and_after": "during",
    "during": "during",
    "until": "during",
    "from": "after",
    "after": "after",
    "upon": "on",
}
_EVENT_LIST: Final = re.compile(  # "each of the following shall constitute an Event of Default"
    r"(?=.*\b(?:default|termination\s+events?|events?\s+of\s+termination)\b)"
    r"(?=.*\b(?:following\s+events?|occurrence|happening|occurs?|constitutes?|shall\s+be|is|are|means?)\b)"
    r"(?!.*\b(?:do|does|take|perform|provide|deliver|comply|make|pay|give|observe|undertake|send)\b"
    r"[^.;:]{0,40}\bfollowing\b[^.;:]{0,120}:\s*$)"  # these are things to do
    r".*\b(?:following|any\s+of\s+the\s+(?:following|events\s+below))\b[^.;]{0,120}:\s*$",
    re.I | re.S,
)
_LABEL: Final = re.compile(r"\s*,?\s*\((?:the\s+|an?\s+)?[\"\u201c'\u2018]", re.I)
_NAME: Final = re.compile(
    r"[A-Z0-9][\w&.'\u2019-]*(?:,?\s+(?:of|and|the|for|de|&|[A-Z0-9][\w&.'\u2019-]*))*"
    r",?\s+(?:[A-Z][\w.]*|plc)",
)
_QUOTED_ROLE: Final = (
    r"""(?:(?:the|an?)\s+)?(["'\u2018\u201c])([\w-]+(?:\s+[\w-]+){0,6})(["'\u2019\u201d])"""
)
_ROLE_LIST: Final = re.compile(
    rf"\s*,?\s*\(\s*{_QUOTED_ROLE}(?:,?\s+or\s+{_QUOTED_ROLE})?\s*\)[.,;]?", re.I
)
_PER: Final = re.compile(
    r"[ \t]+(?:(?:for\s+)?(?:each|every)|per|an?)\s+"
    r"(?:(?:full|additional|extra|calendar|part\s+of\s+a)\s+)?",
    re.I,
)
_SINGLE: Final = re.compile(
    r"(?:business[ -]day|working[ -]day|second|minute|hour|day|week|fortnight|month|quarter"
    r"|year|annum)\b",
    re.I,
)
_UP_TO: Final = re.compile(r"\b(?:up\s+to|maximum\s+of|not\s+exceed(?:ing)?)\s*$", re.I)
_BUSINESS_DAY: Final = re.compile(
    r"\b(?:per|a|each|every)\s+(?:full\s+)?(?:business|working)[ -]day\b", re.I
)
_LIABILITY_OF: Final = re.compile(
    r"^(?:the\s+)?(.{2,60}?)['\u2019]s?\s+(?:\w+\s+){0,3}liability\b", re.I
)


def graph_kinds(*, locale: str = "en", engine: Engine | None = None) -> frozenset[str]:
    """Return the kinds to request from extract() when building a contract graph.

    Use the same engine and locale for both calls. Ask for the links as well
    as their endpoints. A plug-in can declare a link on a separate linker,
    and some of the kinds this reader accepts are optional.
    """
    plan = (engine or default_engine()).plan(locale)
    kinds = {k for k in plan.returned if k in _GRAPH_INPUTS or k.startswith(_GRAPH_PREFIXES)}
    for step in plan.steps:
        kinds.update(_GRAPH_LINKS.intersection(step.spec.relations))
    for linker in plan.linkers:
        kinds.update(_GRAPH_LINKS.intersection(linker.relations))
    return frozenset(kinds)


def facts_from_result(result: ExtractionResult, *, doc: str = "contract", title: str = "") -> Facts:
    """Return the graph's input, from everything that was extracted from one document."""
    return _Reader(result).read(doc, title)


def _stated_parties(result: ExtractionResult) -> tuple[Party, ...]:
    """Names for passage search, without short forms inferred from later mentions."""
    reader = _Reader(result)
    return reader.defined_parties(tuple(reader.parties(short_names=False)))


def _confidence(found: Found) -> float:
    if found.confidence is not None:
        return found.confidence
    score = found.raw_score
    return score if score is not None and 0 <= score <= 1 else 0.7


def _role(text: str) -> str:
    return _ARTICLE.sub("", " ".join(text.split()))


def _blank_names(entries: list[Found]) -> dict[str, str]:
    """Give two unlabelled name fields distinct display names in introduction order."""
    if len(entries) != 2:
        return {}
    for item in entries:
        if (
            getattr(item.value, "name", "") is not None
            or getattr(item.value, "aliases", None)
            or getattr(item.value, "role", None)
            or not re.fullmatch(r"(?i)\[[^\[\]]*\bname\b[^\[\]]*\]", item.text)
        ):
            return {}
    first, second = sorted(entries, key=lambda i: i.start)
    return {first.id: "First party", second.id: "Second party"} if first.end <= second.start else {}


def _labelled_party(text: str, where: Range, labels: list[str]) -> Party | None:
    """Read the complete introduction, not an earlier name in a long recital."""
    start, end = where
    if end - start > _SHORT or not (name := _NAME.match(text, start, end)):
        return None
    roles = _ROLE_LIST.fullmatch(text, name.end(), end)
    full = " ".join(name[0].split())
    if (
        not roles
        or len(_role(full).split()) < 2
        or sum(c.isalpha() for c in full) < 4
        or re.search(r"^this\b|\b(?:or|nor)\b|[.!?]\s", full, re.I)
        # One body can have "and" in its name: Review and Audit Board ("the Board").
        or (re.search(r"\band\b", full, re.I) and full.split()[-1].casefold() not in labels)
    ):
        return None
    aliases = []
    for opening in (1, 4):
        if not roles[opening]:
            continue
        alias = _quoted_alias(roles[opening], _role(roles[opening + 1]), roles[opening + 2])
        if not alias:
            return None
        aliases.append(alias)
    if sorted(a.casefold() for a in aliases) != sorted(labels):
        return None
    return Party(
        id=f"party-{start}",
        start=start,
        end=name.end(),
        confidence=0.8,
        rule="graph.label",
        name=full,
        aliases=tuple(aliases),
    )


class _Ranges:
    """Look up coverage by any one of a collection of possibly nested ranges."""

    def __init__(self, ranges: Iterable[Range]) -> None:
        ordered = sorted(ranges)
        self.starts = [s for s, _ in ordered]
        self.ends = list(accumulate((e for _, e in ordered), max))

    def covers(self, place: Range) -> bool:
        """Whether one range holds this entire passage."""
        i = bisect_right(self.starts, place[0])
        return i > 0 and self.ends[i - 1] >= place[1]

    def touches(self, place: Range) -> bool:
        """Whether any range shares a character with the passage."""
        i = bisect_left(self.starts, place[1])
        return i > 0 and self.ends[i - 1] > place[0]

    def starts_near(self, end: int) -> bool:
        """Whether a duty starts just after this position."""
        i = bisect_left(self.starts, end)
        return i < len(self.starts) and self.starts[i] - end <= _JUST_BEFORE


class _Nearby:
    """Narrow a search by position without changing which of two facts comes first."""

    def __init__(self, items: list[Found]) -> None:
        self.items = items
        self.starts = [f.start for f in items]
        self.ordered = all(a <= b for a, b in pairwise(self.starts))
        self.longest = max((f.end - f.start for f in items), default=0)

    def between(self, start: int, end: int) -> list[Found]:
        """Return candidates starting in the range, or all if supplied out of order."""
        if not self.ordered:
            return self.items
        return self.items[bisect_left(self.starts, start) : bisect_left(self.starts, end)]

    def inside(self, place: Range) -> Iterator[Found]:
        """Yield the facts wholly inside a passage."""
        for item in self.between(*place):
            if place[0] <= item.start and item.end <= place[1]:
                yield item


def _inside(ordered: list[Range], place: Range) -> Iterator[Range]:
    """Yield the ranges fully inside a passage from a list in reading order."""
    first = bisect_left(ordered, (place[0], -1))
    last = bisect_left(ordered, (place[1], -1))
    return (pair for pair in ordered[first:last] if pair[1] <= place[1])


def _party_ids(parties: tuple[Party, ...]) -> Callable[[tuple[str, ...]], tuple[str, ...]]:
    """Return a function that finds parties by name. If one name is unknown, it finds nobody."""
    owners: dict[str, set[str]] = defaultdict(set)
    for party in parties:
        for name in (party.name, *party.aliases):
            owners[_full_name(name)].add(party.id)

    def find(names: tuple[str, ...]) -> tuple[str, ...]:
        ids = [owners.get(_full_name(name), set()) for name in names]
        return tuple(next(iter(i)) for i in ids) if all(len(i) == 1 for i in ids) else ()

    return find


class _Reader:
    def __init__(self, result: ExtractionResult) -> None:
        self.result = result
        self.text = result.document.text
        self.by_kind: dict[str, list[Found]] = defaultdict(list)
        for item in result:
            kind = item.kind
            while kind:
                self.by_kind[kind].append(item)
                kind = kind.rpartition(".")[0]
        self.dates = _Nearby([f for f in self.of("date") if f.value is not None])
        self.unclear_days = {
            (f.start, f.end): _DATE_NOTE for f in self.dates.items if f.alternatives
        }
        spots = ((f.start, f.end) for f in self.dates.items if f.kind == "date")
        for spot in date_choices(self.text, spots):
            self.unclear_days[spot] = _OTHER_DAY
        self.barred = {p.start for f in self.of("prohibition") for p in f.parts_of("timing")}
        self.durations = _Nearby([f for f in self.of("duration") if f.value is not None])
        self.payment_rows: set[Range] = set()
        self.sources: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.targets: dict[tuple[str, str], list[str]] = defaultdict(list)
        for relation in result.relations:
            self.sources[relation.kind, relation.target_id].append(relation.source_id)
            self.targets[relation.kind, relation.source_id].append(relation.target_id)
        self.cautions: dict[Range, str] = {}
        for period in self.of("duration"):
            words = dict(period.attributes).get("words_say")
            digits = getattr(period.value, "count", None)
            if words is not None and digits is not None:
                self.cautions[period.start, period.end] = (
                    f"Check the deadline. The words give {words} and the digits give {digits}. "
                    "The time filter uses the digits."
                )

    def read(self, doc: str, title: str) -> Facts:
        parties = self.defined_parties(tuple(self.parties()))
        terms = tuple(self.terms(parties))
        days = self.named_days(terms)
        uses = self.timed_uses(terms, days)
        norms = tuple(self.timed(self.cured(tuple(self.norms(parties))), uses))
        governments = {
            p.id for p in self.of("party") if getattr(p.value, "kind", "") == "government"
        }
        first_line = next((line.strip() for line in self.text.splitlines() if line.strip()), "")
        limits = list(self.deadlines(norms, terms, uses, days))
        limits += self.regular(norms, _Ranges(d.range for d in limits))
        facts = Facts(
            doc=doc,
            text=self.text,
            title=title or first_line[:120],
            clauses=tuple(self.clauses()),
            parties=agencies(self.text, parties, terms, norms, governments),
            terms=terms,
            references=tuple(self.references()),
            norms=norms,
            deadlines=tuple(limits),
            amounts=tuple(self.amounts()),
        )
        facts = with_appointment(facts)
        facts.check()
        return facts

    def of(self, kind: str) -> list[Found]:
        return self.by_kind[kind]

    def common(self, found: Found) -> dict[str, Any]:
        return {
            "id": found.id,
            "start": found.start,
            "end": found.end,
            "confidence": _confidence(found),
            "rule": found.provenance.extractor_id,
        }

    def ranges(self, ids: list[str]) -> tuple[Range, ...]:
        found = (self.result.get(i) for i in ids)
        return tuple(sorted({(f.start, f.end) for f in found if f is not None}))

    @staticmethod
    def parts(found: Found, *roles: str) -> tuple[Range, ...]:
        return tuple((p.start, p.end) for role in roles for p in found.parts_of(role))

    def clauses(self) -> Iterator[Clause]:
        found = self.of("clause.numbered")
        ids = {f.id for f in found}
        for item in found:
            heading = self.parts(item, "heading")
            parent = next((t for t in self.targets["clause.part_of", item.id] if t in ids), None)
            yield Clause(
                **self.common(item),
                label=str(getattr(item.value, "label", "") or item.text[:20]),
                heading=self.text[slice(*heading[0])] if heading else "",
                parent=parent,
            )

    def pronouns(self) -> dict[str, list[Range]]:
        """Return the actors such as "it" and "the other party" that stand for one party."""
        actors = {r for kind in _NORMS for f in self.of(kind) for r in self.parts(f, "actor")}
        out: dict[str, list[Range]] = defaultdict(list)
        for item in self.of("mention.reference"):
            meant = self.targets["mention.refers_to", item.id]
            if len(meant) == 1 and (item.start, item.end) in actors:
                out[meant[0]].append((item.start, item.end))
        return out

    def parties(self, *, short_names: bool = True) -> Iterator[Party]:
        pronouns = self.pronouns()
        entries = self.of("party")
        blanks = _blank_names(entries)
        for item in entries:
            value = item.value
            names = (
                *getattr(value, "aliases", ()),
                *(getattr(value, "short_names", ()) if short_names else ()),
                getattr(value, "role", None),
            )
            mentions = [
                i
                for i in self.sources["mention.refers_to", item.id]
                if (m := self.result.get(i)) is not None and m.kind == "mention.party"
            ]
            yield Party(
                **self.common(item),
                name=str(getattr(value, "name", None) or blanks.get(item.id) or item.text),
                aliases=tuple(dict.fromkeys(n for n in names if n)),
                mentions=tuple(sorted({*self.ranges(mentions), *pronouns.get(item.id, ())})),
            )

    def declarations(self) -> Iterator[tuple[Party, dict[Range, str]]]:
        """Read the quoted names of a party bound by at least one of those names."""
        labels: dict[Range, dict[Range, str]] = defaultdict(dict)
        counts: Counter[str] = Counter()
        for item in self.of("term.definition"):
            label = _role(str(getattr(item.value, "normalized", None) or item.text)).casefold()
            counts[label] += 1
            for start, end in self.parts(item, "meaning")[:1]:
                if start <= item.start < item.end <= end and _role(item.text).casefold() == label:
                    labels[start, end][item.start, item.end] = label
        if not labels:
            return
        actors = {
            _role(self.text[s:e]).casefold()
            for kind in _NORMS
            for f in self.of(kind)
            for s, e in self.parts(f, "actor")
        }
        for where, records in labels.items():
            aliases = list(records.values())
            if not actors.intersection(aliases) or any(counts[n] != 1 for n in aliases):
                continue
            if found := _labelled_party(self.text, where, aliases):
                yield found, records

    def defined_parties(self, known: tuple[Party, ...]) -> tuple[Party, ...]:
        """Keep extraction ids and mentions when filling in a name missing from a role."""
        proposals = list(self.declarations())
        if not proposals:
            return known
        owners: dict[str, set[str]] = defaultdict(set)
        for party in known:
            for name in (party.name, *party.aliases):
                owners[_full_name(name)].add(party.id)
        repeated = Counter(
            name
            for found, records in proposals
            for name in {_full_name(found.name), *records.values()}
        )
        placeholders = {i.id for i in self.of("party") if not getattr(i.value, "name", None)}
        parties = {p.id: p for p in known}
        occupied = _Ranges(p.range for p in known)
        for found, records in proposals:
            full = _full_name(found.name)
            names = {full, *records.values()}
            if any(repeated[n] != 1 for n in names):
                continue
            ids = set().union(*(owners[n] for n in names))
            if not ids:
                if not occupied.touches(found.range) and not self.result.get(found.id):
                    parties[found.id] = found
                continue
            if len(ids) != 1:
                continue
            old = parties[next(iter(ids))]
            aliases = tuple(dict.fromkeys((*old.aliases, *found.aliases)))
            if old.range == found.range and _full_name(old.name) == full:
                parties[old.id] = replace(old, aliases=aliases)
            # A role-only record must occupy this declaration's own quotes.
            # A role from another sentence could belong to another company.
            elif (
                old.id in placeholders
                and old.start > found.end
                and records.get(old.range) == _role(old.name).casefold()
                and not occupied.touches(found.range)
            ):
                parties[old.id] = replace(
                    found,
                    id=old.id,
                    aliases=aliases,
                    mentions=tuple(sorted({*old.mentions, old.range})),
                    confidence=min(found.confidence, old.confidence),
                )
        if all(parties[p.id] == p for p in known) and len(known) == len(parties):
            return known
        # "Either of the first two parties" depends on introduction order.
        return tuple(sorted(parties.values(), key=lambda p: p.start))

    def terms(self, parties: tuple[Party, ...]) -> Iterator[Term]:
        labels = {name for p in parties for name in (p.name, *p.aliases)}
        for item in self.of("term.definition"):
            places = [(item.start, item.end), *self.parts(item, "meaning")]
            common = self.common(item)
            term = str(getattr(item.value, "normalized", None) or item.text)
            if _ARTICLE.sub("", term) in labels:
                del places[1:]  # its meaning is the party, not the dates of the opening words
            common["start"], common["end"] = min(p[0] for p in places), max(p[1] for p in places)
            yield Term(
                **common,
                term=term,
                uses=self.ranges(self.sources["term.refers_to", item.id]),
            )

    def references(self) -> Iterator[Reference]:
        clauses = {f.id for f in self.of("clause.numbered")}
        for item in self.of("reference.clause"):
            common = self.common(item)
            for start, end in self.parts(item, "mention")[:1]:
                common["start"], common["end"] = min(start, item.start), max(end, item.end)
            relation = getattr(item.value, "relation", "refers_to")
            yield Reference(
                **common,
                targets=tuple(
                    t for t in self.targets["reference.points_to", item.id] if t in clauses
                ),
                relation=cast("RefRelation", relation if relation in _RELATIONS else "refers_to"),
            )

    def default_events(self) -> list[Range]:
        """Return the items of lists such as "each of these is an Event of Default: ..."."""
        items: dict[str, list[Found]] = defaultdict(list)
        for item in self.of("clause.numbered"):
            for parent in self.targets["clause.part_of", item.id]:
                items[parent].append(item)
        out: list[Range] = []
        for parent, children in items.items():
            whole = self.result.get(parent)
            first = min(c.start for c in children)
            if whole is not None and _EVENT_LIST.match(self.text[whole.start : first][-_SHORT:]):
                out += [(c.start, c.end) for c in children]
        return out

    def norms(self, parties: tuple[Party, ...] = ()) -> Iterator[Norm]:
        named = _party_ids(parties)
        events = self.default_events()
        for kind, norm_kind in _NORMS.items():
            for item in self.of(kind):
                if norm_kind == "obligation" and any(
                    a <= item.start < b or a < item.end <= b for a, b in events
                ):
                    continue  # "the Maker shall fail to pay" is an event and no duty
                actor = self.parts(item, "actor")
                action = self.parts(item, "action")
                common = self.common(item)
                if action and getattr(item.value, "label", None):
                    # An item of a list: its span starts at the words above the list.
                    common["start"] = max(common["start"], min(action[0][0], common["end"] - 1))
                yield Norm(
                    **common,
                    kind=norm_kind,
                    bearer=actor[0] if actor else self.liable(item),
                    counterparties=self.parts(item, "counterparty"),
                    action=action[0] if action else None,
                    conditions=self.parts(item, "condition"),
                    exceptions=self.parts(item, "exception"),
                    timing=self.parts(item, "timing"),
                    falls_on=named(getattr(item.value, "parties", ())),
                    owed_to=named(getattr(item.value, "owed_to", ())),
                )

    def service_times(self) -> Iterator[Range]:
        """Find guaranteed response intervals, leaving out averages and targets."""
        previous = None
        for item in self.durations.items:
            left = max(0, item.start - 100)
            lead = _SERVICE_TIME.search(self.text, left, item.start)
            if lead and (lead["firm"] or lead["cap"] or lead["promise"]):
                if lead["also"] and (
                    previous is None
                    or not left <= previous <= lead.start()
                    or self.text[previous : lead.start()].strip() not in ("", ",")
                ):
                    continue
                start = lead.start() if lead["with"] else lead.start("measure")
            elif cap := _SERVICE_CEILING.search(self.text, left, item.start):
                start = cap.start()
            else:
                continue
            if _NOT_SERVICE_LIMIT.match(self.text, item.end) or _length(item.value)[0] is None:
                continue
            yield start, item.end
            previous = item.end

    def billing_times(self, norm: Norm, first: dict[Range, int]) -> Iterator[Range]:
        """Keep 'upon shipment' as the billing event as well as the condition."""
        if not norm.conditions or norm.kind != "obligation" or not norm.action:
            return
        if not _BILLING.match(self.text, *norm.action):
            return
        for place in norm.conditions:
            if not BILLING_POINT.match(self.text, *place):
                continue
            # "Upon shipment, issue an invoice and pay within 30 days of receipt."
            # The later action inherits the condition but has its own deadline.
            if norm.timing and first.get(place, norm.action[0]) < norm.action[0]:
                continue
            if _touches(place, (*norm.timing, *norm.exceptions)) or _BILLED_ITEM.search(
                self.text, max(norm.start, place[0] - 60), place[0]
            ):
                continue
            # A date or quantity can describe the item, as in 'upon delivery
            # of the 30-day notice'. Do not make it a direct deadline.
            words = self.text[slice(*place)]
            if (
                _OTHER_BILLING_DETAIL.search(words)
                or any(self.dates.inside(place))
                or any(self.durations.inside(place))
                or read_date(words)
                or read_length(words)
            ):
                continue
            yield place

    def timed(self, norms: tuple[Norm, ...], uses: list[Range]) -> Iterator[Norm]:
        """Keep times supplied by a definition, service guarantee or billing event."""
        figures = None
        starts = []
        if ":" in self.text and (len(self.of("money")) >= 2 or len(self.of("percent")) >= 2):
            figures = Within(
                (item.start, item.end, kind)
                for kind in ("money", "percent")
                for item in self.of(kind)
            )
            starts = sorted(n.start for n in norms)
        services = sorted(set(self.service_times()))
        joined = joined_actions(norms) if uses or figures or services else {}
        first: dict[Range, int] = {}
        for norm in norms:
            if norm.action:
                for place in norm.conditions:
                    if place[1] <= norm.action[0]:
                        first[place] = min(first.get(place, norm.action[0]), norm.action[0])
        for original in norms:
            norm = original
            events: tuple[Range, ...] = ()
            if figures and norm.id not in joined:
                after = bisect_right(starts, norm.start)
                stop = starts[after] if after < len(starts) else len(self.text)
                events = payment_times(self.text, norm, figures, stop)
                if events:
                    norm = self.separate_events(norm, events)
            extra = list(self.billing_times(norm, first))
            home = joined.get(norm.id, norm.range)
            for use in _inside(uses, home):
                if norm.start == use[0] or _touches(
                    use, [*norm.timing, *norm.conditions, *norm.exceptions]
                ):
                    continue
                cue = _DATE_CUE.search(self.text, max(norm.start, use[0] - 40), use[0])
                if cue:
                    extra.append((cue.start(), use[1]))
            for due in events:
                # "Upon completion" can be the precise condition and
                # payment event. A date inside a longer condition cannot.
                conditions = [c for c in norm.conditions if c != due]
                if not _touches(due, [*norm.timing, *conditions, *norm.exceptions, *extra]):
                    extra.append(due)
            parts = (*norm.timing, *extra)
            if services:
                for place in _inside(services, home):
                    parts = self.with_service(norm, parts, place)
            timing = tuple(self.day_phrase(*p) for p in parts)
            yield replace(norm, timing=timing) if timing != norm.timing else norm

    def separate_events(self, norm: Norm, events: tuple[Range, ...]) -> Norm:
        """End an instalment's event before the price and time of the next one."""
        rows = {a: (b, following[1]) for (a, b), following in pairwise(events)}
        self.payment_rows.update(events[:-1])

        def clip(part: Range) -> Range:
            # "upon delivery, $400 at closing" can be read as a single
            # condition. Only shorten it if it spans another complete row.
            if (row := rows.get(part[0])) and part[1] >= row[1]:
                return part[0], row[0]
            return part

        return replace(
            norm,
            timing=tuple(map(clip, norm.timing)),
            conditions=tuple(map(clip, norm.conditions)),
        )

    def with_service(self, norm: Norm, parts: tuple[Range, ...], place: Range) -> tuple[Range, ...]:
        """Separate 'during the Term' from 'with a maximum response time of four hours'."""
        if not norm.action or _SERVICE_REPORT.match(self.text, *norm.action):
            return parts
        if norm.kind != "obligation" and not (
            norm.kind == "prohibition" and place[0] < norm.action[0] < place[1]
        ):
            return parts  # 'response time shall not exceed', unlike 'shall not guarantee'
        if _touches(place, [*norm.conditions, *norm.exceptions]):
            return parts
        for i, (start, end) in enumerate(parts):
            if start < place[0] and place[1] <= end and _OPERATIVE.match(self.text, start, end):
                stop = start + len(self.text[start : place[0]].rstrip().removesuffix(",").rstrip())
                return (*parts[:i], (start, stop), place, *parts[i + 1 :])
        return parts if _touches(place, parts) else tuple(sorted((*parts, place)))

    def timed_uses(self, terms: tuple[Term, ...], days: dict[str, Deadline]) -> list[Range]:
        """Return where the document uses a term whose short definition is a date or a length."""
        times = sorted(
            (f.start, f.end)
            for kind in ("deadline", "duration")
            for f in self.of(kind)
            if f.value is not None
        )
        out: list[Range] = []
        for term in terms:
            if term.end - term.start >= _SHORT:
                continue
            said = self.text[term.start : term.end]
            if (
                term.id in days
                or any(_inside(times, term.range))
                or read_length(said)
                or (not _DAY_NAME.search(term.term) and any(self.dates.inside(term.range)))
            ):
                out += [u for u in term.uses if not _touches(u, [term.range])]
        return sorted(out)

    def liable(self, item: Found) -> Range | None:
        """Return who is liable: "The Supplier's total liability" binds the Supplier."""
        for start, end in self.parts(item, "subject"):
            match = _LIABILITY_OF.search(self.text[start:end])
            if match:
                return (start + match.start(1), start + match.end(1))
        return None

    # -- time ----------------------------------------------------------------

    def typed_limits(
        self,
        terms: tuple[Term, ...],
        uses: list[Range],
        ends: dict[int, int],
        homes: _Ranges,
    ) -> Iterator[Deadline]:
        """Read typed limits unless the time comes from a definition."""
        # "Lease" inside "the Lease Commencement Date" does not name a time by itself.
        named = _Ranges(p for p in uses if not _LONGER_NAME.match(self.text, p[1]))
        periods = _Ranges(t.range for t in terms if _PERIOD.search(t.term))
        triggers = None
        for found in self.of("deadline"):
            limit = self.deadline(found, ends, homes)
            if limit is None:
                continue
            left = max(0, found.start - 100)
            if getattr(found.value, "relation", None) == "notice" and (
                receipt := _RECEIVED_NOTICE.search(self.text, left, found.start)
            ):
                # In '5 days after receipt of a 30-day notice' only the
                # outer offset counts. A standalone receipt is an event.
                if not receipt["cue"] or _BEFORE_PERIOD_END.search(
                    self.text, left, receipt.start()
                ):
                    continue
                if triggers is None:
                    triggers = _Ranges(
                        p for item in self.of("deadline") for p in self.parts(item, "trigger")
                    )
                if not triggers.covers((found.start, found.start + 1)):
                    yield self.received(receipt, found.end, found)
                continue
            if limit.value is None and limit.date is None and limit.caution is None:
                if (
                    named.touches(limit.trigger or limit.range)
                    and getattr(found.value, "limit", None) != "prompt"
                ):
                    continue  # "by the Delivery Date": the definition holds the time
                if limit.relation == "by" and _WITHIN.match(found.text):
                    limit = self.stated_window(limit, ends.get(found.start, limit.end))
            if limit.relation == "within" and periods.touches(limit.range):
                limit = replace(limit, relation="during")
            yield self.relative_use(limit)

    def relative_use(self, limit: Deadline) -> Deadline:
        """Keep a qualifying lead omitted from a counted offset."""
        if limit.value is None:
            return limit
        left = max(0, limit.start - 80)
        # 'Not before the 30th day following delivery' sets a first day.
        lead = _LIMIT_START.search(self.text, left, limit.start)
        if not lead or _BEFORE_PERIOD_END.search(self.text, left, lead.start()):
            return limit
        if lead["bar"] and lead.start() in self.barred:
            return replace(limit, start=lead.start(), relation="not_before")
        if limit.relation not in {"within", "after"} or _STRICT_DAY.match(lead[0]):
            return limit
        return replace(limit, start=lead.start(), relation=read_relation(lead[0]))

    def deadlines(
        self,
        norms: tuple[Norm, ...],
        terms: tuple[Term, ...],
        uses: list[Range],
        dates: dict[str, Deadline],
    ) -> Iterator[Deadline]:
        """Read time limits, then the dates and lengths in duties that no limit covers."""
        parts = sorted({r for n in norms for r in n.timing})
        ends = dict(parts)  # longest timing phrase at each start
        homes = _Ranges(n.range for n in norms)
        made = list(self.typed_limits(terms, uses, ends, homes))
        self.period_boundaries(made, homes)
        self.instalments(ends, made)
        days = _Ranges(u for term in terms if term.id in dates for u in term.uses)
        taken = [d.range for d in made]
        taken.extend(self.lookbacks(norms))
        taken += [
            (f.start, f.end)
            for f in self.of("deadline")
            if getattr(f.value, "role", None) in {"lookback", "cure"}
        ]
        events = list(self.event_periods(homes, _Ranges(taken), ends, days))
        trim_demands(self.text, norms, events)
        yield from made
        yield from events
        taken += [d.range for d in events]
        short = sorted({t.range for t in terms if t.end - t.start < _SHORT})
        done: set[Range] = set()
        occupied, defined = _Ranges(taken), _Ranges(uses)
        for part in parts:
            if occupied.touches(part):
                continue
            done.add(part)
            if read := self.timing_part(part, defined):
                yield read
        untyped = {d.range: d for d in dates.values() if d.rule == "graph.timing"}
        if untyped:
            used = _Ranges(done)
            for spot, day in untyped.items():
                if not occupied.touches(spot) and not used.touches(spot):
                    done.add(spot)
                    yield day
        if self.dates.items or self.durations.items:
            short_terms = _Ranges(short)
            # List items can each inherit the same opening condition.
            # A date reader may supply the day there without a deadline.
            context = _Ranges(
                {
                    place
                    for n in norms
                    for place in (*n.conditions, *n.exceptions)
                    if place[0] < n.start or place[1] > n.end
                }
            )
            # Dates have priority over durations even if the duration occurs earlier.
            for group in (self.dates, self.durations):
                yield from self.loose(group, done, occupied, short_terms, homes, context)
        elif not taken:
            for place in short:
                if not _touches(place, done):
                    read = self.from_words(place, None)
                    if read is not None and read.range not in done:
                        done.add(read.range)
                        yield read

    def regular(self, norms: tuple[Norm, ...], taken: _Ranges) -> Iterator[Deadline]:
        """Read "monthly" and the like, and the days in a list that a duty announces."""
        dates = {(f.start, f.end): f for f in self.dates.items if f.kind == "date"}
        days = sorted(dates)
        listed = {d for n in norms for d in listed_days(self.text, n, days)}
        for day in sorted(listed):
            if not taken.touches(day):
                yield self.plain(day, dates[day])
        for start, end in regular_times(self.text, (n.range for n in norms)):
            if not taken.touches((start, end)):
                yield Deadline(
                    id=f"time-{start}-{end}",
                    start=start,
                    end=end,
                    confidence=0.7,
                    rule="graph.timing",
                    relation="within",
                )

    def timing_part(self, part: Range, defined: _Ranges) -> Deadline | None:
        """Read an otherwise unaccounted timing phrase from a duty."""
        if frequency_only(self.text[slice(*part)]):
            return None  # 'twice a year' and '24 hours per day' give no time limit
        receipt = _RECEIVED_ITEM.match(self.text, *part)
        if (
            receipt
            and receipt["cue"]
            and (
                _DATED_ITEM.search(self.text, receipt.end(), part[1])
                or read_length(self.text[receipt.end() : part[1]], at=0)
            )
        ):
            return self.received(receipt, part[1])
        literal = next(self.dates.inside(part), None)
        if literal and (relative := self.relative_day(literal, part)):
            return relative
        inside = literal or next(self.durations.inside(part), None)
        if inside:
            return self.plain(part, inside)
        return self.from_words(part, part, events=not defined.touches(part))

    def received(self, receipt: re.Match[str], end: int, item: Found | None = None) -> Deadline:
        """Keep a document's date or notice length inside the event of receiving it."""
        start = receipt.start()
        common: dict[str, Any] = (
            self.common(item)
            if item
            else {"id": f"time-{start}-{end}", "confidence": 0.7, "rule": "graph.timing"}
        )
        common.update(start=start, end=end)
        return Deadline(
            **common, relation=read_relation(receipt["cue"]), trigger=(receipt.start("event"), end)
        )

    def period_phrases(self) -> Iterator[tuple[Found, re.Match[str], int]]:
        """Locate a single explicit boundary such as 'at the end of the 30-day period'."""
        for length in self.durations.items:
            left = max(0, length.start - 100)
            cue = _PERIOD_END.search(self.text, left, length.start) or _PERIOD_START.search(
                self.text, left, length.start
            )
            if not cue or not (title := _PERIOD_TITLE.match(self.text, length.end)):
                continue
            if not _ANOTHER_END.match(self.text, title.end()):
                yield length, cue, title.end()

    def period_boundaries(self, made: list[Deadline], homes: _Ranges) -> None:
        """Read the start or expiry of a stated period as one event."""
        index: Within[int] | None = None
        remove = set()
        for length, cue, stop in self.period_phrases():
            start, end = cue.start(), stop
            value, unit = _length(length.value)
            if value is None:
                continue
            if index is None:
                index = Within((d.start, d.end, i) for i, d in enumerate(made))
            # A reader can mark the full phrase and the period inside it.
            # Do not take a nested length from '5 days after the expiry of ...'.
            overlap = index.overlapping(start, end)
            outer = next((i for a, b, i in overlap if a == start and b >= end), None)
            inner = next((i for a, b, i in overlap if a == length.start and b >= end), None)
            if _BEFORE_PERIOD_END.search(self.text, max(0, start - 40), start):
                if inner is not None and any(
                    (event := made[i].trigger) and event[0] <= length.start < event[1]
                    for a, _, i in overlap
                    if a < start
                ):
                    remove.add(inner)
                continue
            if len(overlap) != (outer is not None) + (inner is not None):
                continue
            if any(
                d.minimum is not None or d.lower_open or d.upper_open or d.clear_days
                for _, _, i in overlap
                for d in (made[i],)
            ):
                continue
            if outer is not None and (
                made[outer].date or made[outer].value is not None or made[outer].caution
            ):
                continue
            if inner is not None:
                counted = made[inner]
                if counted.date or (counted.value, counted.unit) != (value, unit):
                    continue
                end = counted.end
            if outer is None and not homes.covers((start, end)):
                continue
            base = outer if outer is not None else inner
            original = made[base] if base is not None else self.plain((start, end), length)
            end = max(original.end, end)
            trigger = original.trigger
            if cue.re is _PERIOD_START:
                # 'At the start of the 30-day period' does not give the
                # party 30 days to act.
                trigger = cue.start("event"), end
                value = unit = None
            elif inner is not None and made[inner].trigger:
                trigger = made[inner].trigger
            limit = replace(
                original,
                start=start,
                end=end,
                relation=read_relation(cue[0]),
                value=value,
                unit=unit,
                trigger=trigger,
                caution=self.cautions.get((length.start, length.end), original.caution),
            )
            if base is None:
                made.append(limit)
            else:
                made[base] = limit
                if inner is not None and outer is not None:
                    remove.add(inner)
        if remove:
            made[:] = [d for i, d in enumerate(made) if i not in remove]

    def next_date(self, end: int, ends: dict[int, int]) -> bool:
        """Whether 'and again by ...' starts another dated timing phrase."""
        join = _NEXT_DATE.match(self.text, end)
        if not join or not (stop := ends.get(join.end())):
            return False
        return any(self.dates.inside((join.end(), stop)))

    def instalments(self, ends: dict[int, int], made: list[Deadline]) -> None:
        """Keep each date in 'by 1 May, 1 June and 1 July 2027' under the same cue."""
        if len(self.dates.items) < 2 or not self.dates.ordered:
            return
        # A typed deadline can span the first date or the entire list. Keep
        # its identity and do not compete with any other overlapping limit.
        at = {d.start: i for i, d in enumerate(made)}
        starts = sorted(d.start for d in made)
        stops = sorted(d.end for d in made)
        for start, end in ends.items():
            lead = _INSTALMENTS.match(self.text, start, end)
            if not lead:
                continue
            items = list(self.dates.inside((start, end)))
            if len(items) < 2 or items[0].start != lead.end() or items[-1].end != end:
                continue
            if any((item.start, item.end) in self.unclear_days for item in items):
                continue
            comma_list = items
            if _LAST_DATE.fullmatch(self.text, items[-2].end, items[-1].start):
                comma_list = items[:-1]
            elif not self.next_date(end, ends):
                continue
            if any(self.text[a.end : b.start].strip() != "," for a, b in pairwise(comma_list)):
                continue  # alternatives, date ranges or other words between the dates
            dates = _listed_dates(items)
            if not dates:
                continue
            relation = read_relation(lead[0])
            overlaps = bisect_left(starts, end) - bisect_right(stops, start)
            index = at.get(start)
            if overlaps:
                if overlaps != 1 or index is None:
                    continue
                old = made[index]
                if (
                    old.end not in {items[0].end, end}
                    or old.value is not None
                    or old.relation != relation
                ):
                    continue
            for i, (item, day) in enumerate(zip(items, dates, strict=True)):
                first = index if i == 0 else None
                base = (
                    made[first]
                    if first is not None
                    else self.plain((item.start if i else start, item.end), item)
                )
                # The conjunction and the ordered dates settle this as a schedule.
                caution = None if base.caution == _OTHER_DAY else base.caution
                if getattr(item.value, "year", None) is None:
                    caution = f"The year {day[:4]} is shared with the last date in this list."
                limit = replace(
                    base, end=item.end, trigger=None, relation=relation, date=day, caution=caution
                )
                if first is not None:
                    made[first] = limit
                else:
                    made.append(limit)

    def lookbacks(self, norms: tuple[Norm, ...]) -> Iterator[Range]:
        """Exclude measurement windows even when they contain a separate duration."""
        windows = self.of("period.lookback")
        if not windows:
            return
        # 'Inspect during the 30 days before Closing' sets a time to act.
        # 'Reimburse costs incurred during the 30 days before Closing' does not.
        active = _Ranges(
            part
            for n in norms
            for part in n.timing
            if n.action
            and _OPERATIVE.match(self.text, *part)
            and (
                part[1] <= n.action[0]
                or not _HISTORIC.search(self.text, max(n.action[0], part[0] - 100), part[0])
            )
        )
        for item in windows:
            place = item.start, item.end
            if not active.covers(place):
                yield place

    def relative_day(self, day: Found, part: Range | None = None) -> Deadline | None:
        """Keep a calendar anchor inside its relative deadline."""
        left = part[0] if part else max(0, day.start - 120)
        before = self.text[left : day.start]
        # Prefer the duration extractor, which knows about special units and
        # mismatched counts. Without it, read the length from the same words.
        length = next(
            (
                f
                for f in self.durations.inside((left, day.start))
                if _TO_DAY.fullmatch(self.text, f.end, day.start)
            ),
            None,
        )
        if length:
            start = length.start
        elif (read := read_length(before)) and _TO_DAY.fullmatch(before, read[1][1]):
            start = left + read[1][0]
        else:
            return None
        if not part:
            cue = _DATE_CUE.search(self.text, max(left, start - 40), start)
            part = (cue.start() if cue else start, day.end)
        return self.plain(part, length) if length else self.from_words(part, part)

    def loose(
        self,
        group: _Nearby,
        done: set[Range],
        taken: _Ranges,
        short: _Ranges,
        homes: _Ranges,
        context: _Ranges,
    ) -> Iterator[Deadline]:
        """Read otherwise unexplained dates or lengths, once each."""
        earlier = _Ranges(done)
        end = 0
        for found in group.items:
            spot = (found.start, found.end)
            # In reading order, each newly accepted span starts after the previous
            # one. Only its end can bar a later span. Custom results can be unsorted.
            if taken.touches(spot):
                continue
            if group.ordered:
                if found.start < end or earlier.touches(spot):
                    continue
            elif _touches(spot, done):
                continue
            if (
                group is self.dates
                and not short.covers(spot)
                and (relative := self.relative_day(found))
                and homes.covers(relative.range)
                and not taken.touches(relative.range)
                and not earlier.touches(relative.range)
            ):
                done.add(relative.range)
                yield relative
                end = found.end
                continue
            cue = _DATE_CUE.search(self.text[max(0, found.start - 40) : found.start])
            if short.covers(spot):
                yield self.plain(spot, found)
            elif cue:
                phrase = found.start - len(cue[0]), found.end
                if not (homes.covers(spot) or context.covers(phrase)):
                    continue
                yield self.plain(phrase, found)
            else:
                continue
            done.add(spot)
            end = found.end

    def day_phrase(self, start: int, end: int) -> Range:
        """Distinguish 'before' from 'on or before' and 'not before' an absolute date."""
        if _STRICT_DAY.match(self.text, start, end):
            lead = _DAY_MODIFIER.search(self.text, max(0, start - 20), start)
            if lead:
                return lead.start(), end
        return start, end

    def calendar(
        self, found: Found, ends: dict[int, int], homes: _Ranges
    ) -> tuple[int, str | None, Range | None, str | None]:
        """Read an absolute deadline or event, taking the clock and date together."""
        start, end = found.start, found.end
        stop = ends.get(start, end)
        # The date reader can stop at 'by 5:00 p.m.' or run into the next
        # obligation or instalment. Use the timing span to resolve the boundary.
        if (
            stop > end
            and _CLOCK_CONTINUES.match(self.text, end, stop)
            and CLOCK.search(self.text, start, stop)
        ) or (
            stop < end
            and (
                (_CLOCK_STOP.search(self.text, start, stop) and homes.starts_near(stop))
                or self.next_date(stop, ends)
                or (start, stop) in self.payment_rows
            )
        ):
            end = stop
        trigger = next(iter(self.parts(found, "trigger")), None)
        if trigger and trigger[1] > end:
            trigger = (trigger[0], end) if trigger[0] < end else None

        if getattr(found.value, "event", None) == "choice" or _EVENT_CHOICE.search(
            self.text, start, end
        ):
            return end, None, trigger, _OTHER_DAY

        def names_day(at: int) -> bool:
            # 'upon receipt of the invoice dated 1 May' runs from receipt.
            return (
                trigger is None
                or at <= trigger[0]
                or bool(_DAY_LEAD.fullmatch(self.text, trigger[0], at))
                or bool(trigger[0] == start and _DATE_CUE.fullmatch(self.text, start, at))
                or bool(CLOCK.search(self.text, trigger[0], at))
            )

        day = None
        for item in self.dates.between(start - self.dates.longest, end + 2):
            if item.start >= end + 2 or item.end <= start:
                continue
            if day is None and not names_day(item.start):
                continue
            end = max(end, item.end)
            spot = item.start, item.end
            if warning := self.unclear_days.get(spot):
                return end, None, trigger or spot, warning
            value = _iso(item.value)
            if day and value and day != value:
                return end, None, trigger, _OTHER_DAY
            day = value or day
        if day is not None:
            return end, day, None, None
        day, place, warning = _written_day(self.text[start:end])
        if warning:
            return end, None, trigger, warning
        if day and place and names_day(start + place[0]):
            return end, day, None, None
        return end, None, trigger, None

    def named_days(self, terms: tuple[Term, ...]) -> dict[str, Deadline]:
        """Match a day to its name, excluding dates in events or alternative dates."""
        days = {}
        for term in terms:
            if term.end - term.start >= _SHORT or not _DAY_NAME.search(term.term):
                continue
            name = self.result.get(term.id)
            if name is None:
                continue
            candidates = [self.plain((f.start, f.end), f) for f in self.dates.inside(term.range)]
            if not candidates and (raw := self.from_words(term.range, None)) and raw.date:
                candidates.append(replace(raw, relation="on"))
            for day in candidates:
                if not day.date or not is_time_of_term(self.text, term, day):
                    continue
                if _LABEL.fullmatch(self.text, day.end, name.start) or (
                    _DAY_IS.fullmatch(self.text, name.end, day.start)
                    and _DAY_FINISH.fullmatch(self.text, day.end, term.end)
                ):
                    days[term.id] = day
                    break
        return days

    def event_periods(
        self, homes: _Ranges, taken: _Ranges, ends: dict[int, int], days: _Ranges
    ) -> Iterator[Deadline]:
        """Return times in duties that an event alone sets: "until the Closing"."""
        for found in self.of("period.event"):
            relation = _EVENT_RELATION.get(str(getattr(found.value, "relation", "")))
            place = found.start, found.end
            if relation is None or taken.touches(place):
                continue
            if not homes.covers(place) and not homes.starts_near(found.end):
                continue
            common = self.common(found)
            common["end"], day, trigger, caution = self.calendar(found, ends, homes)
            if day is not None:
                relation, day, caution = self._date_conditions(
                    (found.start, common["end"]), day, relation
                )
            if (
                trigger
                and not caution
                and relation in ("after", "on")
                and (lead := _PROMPT_LEAD.search(self.text, max(0, found.start - 80), found.start))
                and ends.get(lead.start(), 0) >= common["end"]
            ):
                # 'As soon as feasible after delivery' requires a prompt response.
                common["start"] = lead.start()
                relation = "within"
            elif trigger and not caution and days.touches(trigger):
                # Prefer the definition of 'Closing Date' to a literal event. A
                # term merely mentioned in 'termination of this Agreement' does
                # not set the date of termination.
                a, b = trigger
                article = _ARTICLE.match(self.text[a:b])
                if days.covers((a + (article.end() if article else 0), b)):
                    continue
            yield Deadline(
                **common,
                relation=relation,
                trigger=trigger,
                date=day,
                caution=caution,
            )

    def _duration_caution(self, found: Found) -> str | None:
        """Keep a warning even when the offset includes words before the disputed number."""
        if self.cautions:
            for part in self.parts(found, "offset"):
                for item in self.durations.inside(part):
                    if warning := self.cautions.get((item.start, item.end)):
                        return warning
        return None

    def stated_window(self, limit: Deadline, stop: int) -> Deadline:
        """Read 'within the time provided in the rules' like any other stated period."""
        trigger, end = limit.trigger, limit.end
        if (
            trigger
            and trigger[1] == end
            and (trigger[0] < stop < end or _PROVIDED_BY.match(self.text, end, stop))
        ):
            trigger, end = (trigger[0], stop), stop
        return replace(limit, relation="within", trigger=trigger, end=end)

    def _date_conditions(
        self, place: Range, day: str, relation: Relation
    ) -> tuple[Relation, str | None, str | None]:
        """Preserve a first allowed day and flag a time of day that needs checking."""
        if _FIRST_DAY.match(self.text, *place) or (
            relation == "before" and place[0] in self.barred
        ):
            relation = "not_before"
        if CLOCK.search(self.text, *place) or _AT_CLOCK.match(self.text, place[1]):
            # Before 4 pm on Friday still allows part of Friday.
            return relation, None if relation == "before" else day, CHECK_CLOCK
        return relation, day, None

    def deadline(self, found: Found, ends: dict[int, int], homes: _Ranges) -> Deadline | None:
        """Return a limit from its typed value. ``None`` for a period that only measures."""
        rule = found.value
        role = getattr(rule, "role", "performance")
        if role == "lookback":
            return None
        way, limit = getattr(rule, "relation", None), getattr(rule, "limit", "max")
        offset = getattr(rule, "offset", None)
        value, unit = _length(offset)
        minimum, low_unit = _length(getattr(rule, "offset_min", None))
        attributes = dict(found.attributes)
        common = self.common(found)
        trigger = next(iter(self.parts(found, "trigger")), None)
        caution = self._duration_caution(found)
        if limit == "range" and (minimum is None or value is None or low_unit != unit):
            # The date in a disputed window is the event to count from.
            value, minimum, unit = None, None, None
            caution = "Check both limits of the deadline. The time filter leaves it out."
        elif offset is None and way in ("after", "before", "notice") and limit != "prompt":
            caution = "Check the deadline. The time filter needs a single length to count."
        relation: Relation
        if way == "notice":
            # No more than 30 days' notice sets an opening, not a minimum.
            relation = "before" if limit == "max" and minimum is None else "at_least_before"
            trigger = None
        elif way == "before":
            relation = "at_least_before" if limit == "min" or minimum is not None else "before"
        elif way == "by":
            if limit in ("min", "exact"):
                relation = "not_before" if limit == "min" else "on"
            else:
                relation = "before" if _STRICT_DAY.match(found.text) else "by"
        elif limit == "min":
            relation = "after"
        elif role == "survival":
            relation = "during"
        elif way is None:
            relation = read_relation(found.text)
        else:
            relation = "within"
        day = None
        if offset is None and way in (None, "by") and limit != "range":
            common["end"], day, trigger, warning = self.calendar(found, ends, homes)
            if _STRICT_DAY.match(found.text):
                common["start"], _ = self.day_phrase(found.start, common["end"])
                if common["start"] < found.start:
                    relation = read_relation(self.text[common["start"] : common["end"]])
            if day is not None:
                place = common["start"], common["end"]
                relation, day, warning = self._date_conditions(place, day, relation)
            caution = warning or caution
        return Deadline(
            **common,
            relation=relation,
            value=value,
            unit=unit,
            trigger=trigger,
            date=day,
            caution=caution,
            minimum=minimum,
            lower_open=attributes.get("lower_open") is True,
            upper_open=attributes.get("upper_open") is True,
            clear_days=attributes.get("clear_days") is True,
        )

    def plain(self, place: Range, found: Found) -> Deadline:
        """Return a limit for a bare date or length, going by the words before it."""
        common: dict[str, Any] = {**self.common(found), "start": place[0], "end": place[1]}
        common["id"] = f"time-{found.id}-{place[0]}-{place[1]}"  # two duties may share one date
        value, unit = _length(found.value)
        date = _iso(found.value)
        said = self.text[place[0] : place[1]]
        relation = read_relation(said)
        spot = (found.start, found.end)
        if date and place == spot:
            relation = "on"
        elif not date and place == spot:
            relation = "during"
        trigger = self.after_offset(found.end, place[1]) if value is not None else None
        caution = self.cautions.get(spot)
        if spot in self.unclear_days:
            date, trigger, caution = None, spot, self.unclear_days[spot]
        elif date:
            relation, date, caution = self._date_conditions(place, date, relation)
        return Deadline(
            **common,
            relation=relation,
            value=value,
            unit=unit,
            date=date,
            trigger=trigger,
            caution=caution,
        )

    def after_offset(self, start: int, end: int) -> Range | None:
        """Keep the event in 'within 30 days of delivery' if only the duration was read."""
        link = _OFFSET_FROM.match(self.text, start, end)
        return (link.end(), end) if link else None

    def from_words(
        self, place: Range, whole: Range | None, *, events: bool = False
    ) -> Deadline | None:
        """Read a limit from the text itself, for when no extractor read it."""
        said = self.text[place[0] : place[1]]
        length = read_length(said)
        day, where, caution = (None, length[1], None) if length else _written_day(said)
        trigger = None
        relation: Relation | None = None
        if where is None:
            if (
                whole
                and (notice := _PROMPT_NOTICE.match(self.text, place[0]))
                and notice.end() == place[1]
            ):
                relation = "within"
            elif whole and (soon := _SOON.match(said)):
                if link := _PROMPT_EVENT.match(said, soon.end()):
                    trigger = place[0] + link.end(), place[1]
                    relation = "before" if link["before"] else "within"
                elif soon.end() == len(said.rstrip()):
                    relation = "within"
                elif soon["noun"]:
                    return None  # 'with reasonable dispatch fees'
            elif events and (anchor := event_trigger(said)):
                trigger = place[0] + anchor[0], place[0] + anchor[1]
            else:
                return None
        spot = whole or (place[0] + where[0], place[0] + where[1]) if where else place
        relation = relation or read_relation(self.text[spot[0] : spot[1]])
        if day:
            relation, day, caution = self._date_conditions(spot, day, relation)
        return Deadline(
            id=f"time-{spot[0]}-{spot[1]}",  # a list and its first item start together
            start=spot[0],
            end=spot[1],
            confidence=0.7,
            rule="graph.timing",
            relation=relation,
            value=length[0].value if length else None,
            unit=length[0].unit if length else None,
            date=day,
            caution=caution,
            trigger=self.after_offset(place[0] + length[1][1], spot[1]) if length else trigger,
        )

    def cured(self, norms: tuple[Norm, ...]) -> tuple[Norm, ...]:
        """Turn "breach not cured within 30 days" in a right to terminate into its condition."""
        cures = _Nearby(
            [f for f in self.of("deadline") if getattr(f.value, "role", None) == "cure"]
        )
        if not cures.items:
            return norms
        out = []
        for original in norms:
            norm = original
            for cure in cures.inside(norm.range):
                place = (cure.start, cure.end)
                if any(s <= place[0] and place[1] <= e for s, e in norm.conditions):
                    continue
                left = norm.action[0] if norm.action else norm.start
                cue = _NOT_FIXED.search(self.text, left, max(left, place[0]))
                if cue is None:
                    continue
                norm = replace(
                    norm,
                    conditions=(*norm.conditions, (cue.start(), place[1])),
                    timing=tuple(t for t in norm.timing if not _touches(t, [place])),
                )
            out.append(norm)
        return tuple(out)

    # -- money ---------------------------------------------------------------

    def amounts(self) -> Iterator[Amount]:
        """Read what each sum means, then the bare figures that nothing explains."""
        found: list[Amount] = []
        explained = []
        for item in (*self.of("payment"), *self.of("measure")):
            formula = getattr(item.value, "formula", None)
            if formula is None:
                continue
            # A figure inside an unresolved branch is not an independent fixed charge.
            explained.append((item.start, item.end))
            found += self.meant(item, formula, getattr(item.value, "bound", "exact"))
        found.sort(key=lambda a: (a.start, -a.end))
        out: list[Amount] = []
        for amount in found:
            last = out[-1] if out else None
            if last and last.start <= amount.start and amount.end <= last.end:
                continue
            if (
                last
                and last.kind == "rate"
                and last.per
                and last.cap is None
                and amount.kind == "cap"
                and 0 < amount.start - last.end <= 120
                and _joins_cap(self.text[last.end : amount.start])
            ):
                if amount.value is not None and not amount.per:
                    out[-1] = _capped(last, amount, self.text)
                    continue
                note = _CHECK_LIMIT if amount.per else "Check the missing value of the limit."
                out[-1] = replace(last, caution=last.caution or note)
            out.append(amount)
        yield from out
        taken = _Ranges(explained)
        for name in ("money", "percent"):
            for item in self.of(name):
                if item.kind == name and not taken.touches((item.start, item.end)):
                    bare = self.bare(item)
                    if bare is not None:
                        yield bare

    def meant(self, item: Found, formula: object, bound: str) -> Iterator[Amount]:
        limit = cast("AmountKind | None", {"at_most": "cap", "at_least": "floor"}.get(bound))
        name = type(formula).__name__
        if _has_blank(formula):
            if name == "Var":
                figure = next(
                    (
                        f
                        for f in self.result.within(item.start, item.end)
                        if f.kind in _FIGURES and dict(f.attributes).get("blank") is True
                    ),
                    None,
                )
                yield self.blank(item, limit, figure, getattr(formula, "unit", None))
            else:
                # "The higher of $___ and $75" must not leave $75 as the
                # only quoted candidate, even when the caller omitted money.
                unresolved = self.amount(item, _Sum(), limit)
                note = "Part of the formula is blank or redacted. Check the complete wording."
                yield replace(unresolved, caution=_with_note(unresolved.caution, note))
            return
        branches = getattr(formula, "items", ()) if name in {"Max", "Min"} else ()
        sums = [_read_sum(b) for b in branches]
        if name == "Min" and len(sums) == 2:
            rate, cap = sums if sums[0].rate else reversed(sums)
            if rate.rate and not cap.rate and cap.value is not None:
                charge = self.amount(item, rate, limit)
                ceiling = self.amount(item, cap, "cap")
                # "£10 a day and a maximum of £50 in costs" gives a second
                # allowance. "A maximum of £50 in total" limits the first.
                if (
                    rate is sums[0]
                    and (join := _AND_LIMIT.search(item.text))
                    and 0 < join.start() < join.end() < len(item.text)
                    and _LIMIT_FOR.match(self.text, item.end)
                ):
                    yield replace(charge, end=item.start + join.start())
                    yield replace(ceiling, id=f"{item.id}/cap", start=item.start + join.end())
                    return
                yield _capped(charge, ceiling, self.text)
                return
        if branches:
            # "The greater of X and Y": each is stated, and each may be what applies.
            figures = [f for f in self.result.within(item.start, item.end) if f.kind in _FIGURES]
            made = 0
            for one in sums:
                spot = next(
                    (f for f in figures if _figure(f.value) == (one.value, one.currency)), None
                )
                if spot is not None and one.value is not None:
                    figures.remove(spot)
                    made += 1
                    amount = self.amount(item, one, limit)
                    yield replace(
                        amount,
                        id=f"{item.id}/{made}", start=spot.start, end=spot.end,
                        caution=amount.caution or "Check which alternative sets the amount.",
                    )  # fmt: skip
            if made:
                return
        amount = self.amount(item, _Sum() if branches else _read_sum(formula), limit)
        yield self.rate_after(amount)

    def amount(self, item: Found, said: _Sum, limit: AmountKind | None) -> Amount:
        kind: AmountKind = "fixed" if said.currency else "percent"
        if said.value is None:
            kind = "formula"
        elif said.rate:
            kind = "rate"
        base = (
            said.base if said.base and 0 <= said.base[0] < said.base[1] <= len(self.text) else None
        )
        per = said.per
        if per == "day" and _BUSINESS_DAY.search(item.text):
            per = "business_day"
        caution = _check_amount(item.value)
        if limit and said.rate and not per:
            caution = caution or _CHECK_LIMIT
        if said.base and not base:
            caution = caution or "Check the sum the percentage applies to."
        return Amount(
            **self.common(item),
            kind=limit or kind,
            value=said.value,
            currency=said.currency,
            per=per,
            base=base,
            caution=caution,
        )

    def bare(self, item: Found) -> Amount | None:
        """Return a figure on its own, judged by the words beside it."""
        before = self.text[max(0, item.start - 30) : item.start]
        if item.value is None and dict(item.attributes).get("blank") is True:
            return self.blank(item, "cap" if _UP_TO.search(before) else None, item)
        value, currency = _figure(item.value)
        if value is None:
            return None
        kind: AmountKind = "fixed" if currency else "percent"
        if _UP_TO.search(before):
            kind = "cap"
        amount = Amount(**self.common(item), kind=kind, value=value, currency=currency)
        return self.rate_after(amount)

    def blank(
        self, item: Found, limit: AmountKind | None, figure: Found | None, unit: object = None
    ) -> Amount:
        """Keep a printed unit, with a warning where the currency was inferred."""
        attrs = dict(figure.attributes) if figure else {}
        named = "%" if figure and figure.kind == "percent" else attrs.get("currency")
        unit = named if unit is None else unit
        note = "The figure is blank or redacted."
        kind: AmountKind = "formula"
        currency = None
        if named and unit != named:
            note += " The units disagree."
        elif unit == "%":
            kind = "percent"
        elif isinstance(unit, str) and re.fullmatch("[A-Z]{3}", unit):
            currency, kind = unit, "fixed"
            basis = attrs.get("currency_basis")
            if basis == "assumed":
                note += f" Check the assumed currency ({currency})."
            elif basis == "country":
                note += f" The locale supplies the currency ({currency})."
            elif basis != "stated":
                note += f" Check the currency ({currency})."
        amount = Amount(
            **self.common(item),
            kind=limit or kind,
            currency=currency,
            caution=_with_note(_check_amount(item.value), note),
        )
        return self.rate_after(amount)

    def rate_after(self, amount: Amount) -> Amount:
        """Look for a unit if the reader stopped at the number in '£20 for each extra week'."""
        if amount.kind not in {"fixed", "percent"}:
            return amount
        after = self.text[amount.end : amount.end + 80].partition("\n")[0]
        intro = _PER.match(after)
        if intro is None:
            return amount
        if unit := _SINGLE.match(after, intro.end()):
            per = _per(unit[0].replace("-", " "))
            end = unit.end()
        elif read := read_length(after, at=intro.end()):
            # "Every two weeks" cannot be expressed as an amount per single week.
            length, (_, end) = read
            per = length.unit if length.value == 1 else None
        else:
            return amount
        return replace(amount, kind="rate", per=per, end=amount.end + end)


@dataclass(frozen=True, slots=True)
class _Sum:
    """What one branch of a formula says, in the graph's terms."""

    value: str | None = None
    currency: str | None = None
    per: Unit | None = None
    base: Range | None = None
    rate: bool = False
    """Whether it is so much for each of something, also where ``per`` cannot say of what."""


def _touches(place: Range, others: Iterable[Range]) -> bool:
    return any(s < place[1] and place[0] < e for s, e in others)


def _joins_cap(between: str) -> bool:
    if "\n" in between:
        return False
    gap = " ".join(between.casefold().replace(",", " ").split())
    return bool(_THEN_CAP.fullmatch(gap))


def _capped(rate: Amount, cap: Amount, text: str) -> Amount:
    caution = rate.caution or cap.caution
    if not caution and _RESET.match(text, cap.end):
        caution = _CHECK_LIMIT
    return replace(
        rate,
        end=max(rate.end, cap.end),
        cap=cap.value,
        cap_unit="currency" if cap.currency else "percent",
        cap_currency=cap.currency,
        cap_base=cap.base,
        caution=caution,
    )


def _has_blank(formula: object) -> bool:
    """Read only formula operands. A caller may have asked for payment terms alone."""
    pending = [formula]
    while pending:
        part = pending.pop()
        match type(part).__name__:
            case "Var":
                if getattr(part, "hint", None) == "blank":
                    return True
            case "Mul" | "Add" | "Max" | "Min" | "Avg":
                pending.extend(getattr(part, "items", ()))
            case "Sub" | "Div":
                pending.extend((getattr(part, "left", None), getattr(part, "right", None)))
            case "Tiered":
                pending.append(getattr(part, "base", None))
                pending.extend(getattr(row, "rate", None) for row in getattr(part, "brackets", ()))
    return False


def _with_note(caution: str | None, note: str) -> str:
    return f"{caution} {note}" if caution else note


def _check_amount(term: object) -> str | None:
    """Keep the reader's reservations with the number, including in a saved graph."""
    issues = getattr(term, "issues", ())
    if "words_and_figures_differ" in issues:
        return "Check the amount. The words and figures disagree."
    if "currencies_differ" in issues:
        return "Check the amount. The currencies disagree."
    if issues:
        return "Check the amount (" + ", ".join(i.replace("_", " ") for i in issues) + ")."
    if getattr(term, "bound", "exact") not in {"exact", "at_least", "at_most"}:
        return "Check the amount. The wording does not set an exact sum."
    return None


def _number(value: Decimal) -> str:
    # Decimal.normalize() first rounds to the caller's precision.
    written = format(value, "f")
    return written.rstrip("0").rstrip(".") if "." in written else written


def _figure(value: object) -> tuple[str | None, str | None]:
    """Return the number and currency of a money or percentage value."""
    number = getattr(value, "amount", getattr(value, "percent", None))
    if not isinstance(number, Decimal):
        return None, None
    return _number(number), getattr(value, "currency", None)


def _length(value: object) -> tuple[float | None, Unit | None]:
    count, unit = getattr(value, "count", None), getattr(value, "unit", None)
    if not isinstance(count, Decimal) or unit not in _UNITS:
        return None, None
    if unit == "day" and getattr(value, "business", False):
        return float(count), "business_day"
    name, times = _UNITS[unit]
    return float(count) * times, name


def _written_day(words: str) -> tuple[str | None, Range | None, str | None]:
    """Read a day without a date extractor, keeping any choice open."""
    if not (found := read_date(words)):
        return None, None, None
    day, place = found
    if _EVENT_CHOICE.search(words) or read_date(words[place[1] :]):
        return None, (0, len(words)), _OTHER_DAY
    return day.isoformat(), place, None


def _listed_dates(items: list[Found]) -> list[str]:
    """Share a final year only within one increasing list, never over a year boundary."""
    years = [getattr(item.value, "year", None) for item in items]
    shared = years[-1] if all(y is None for y in years[:-1]) else None
    dates = [day for item in items if (day := _iso(item.value, shared))]
    if len(set(dates)) != len(items) or (shared and dates != sorted(dates)):
        return []
    return dates


def _iso(value: object, shared_year: int | None = None) -> str | None:
    """Return a full date as ISO 8601 only when all three parts are supplied."""
    year, month, day = (getattr(value, name, None) for name in ("year", "month", "day"))
    if year is None:
        year = shared_year
    if not (isinstance(year, int) and isinstance(month, int) and isinstance(day, int)):
        return None
    try:
        return calendar_date(year, month, day).isoformat()
    except (OverflowError, ValueError):
        return None  # e.g. 29 February sharing a non-leap year


def _per(name: object) -> Unit | None:
    """Return the unit of a rate. A rate per quarter or minute has no unit here, so it has none."""
    key = str(name or "").lower().replace(" ", "_").replace("working_", "business_")
    unit, times = _UNITS.get(key, (None, 1))
    return unit if times == 1 else None


def _read_sum(formula: object) -> _Sum:
    """Read the parts of a formula tree by their names, so that no extractor is imported."""
    kind = type(formula).__name__
    if kind == "Const":
        quantity = getattr(formula, "quantity", None)
        number = getattr(quantity, "value", None)
        if not isinstance(number, Decimal) or not number.is_finite():
            return _Sum()
        currency = getattr(quantity, "currency", None)
        percent = getattr(quantity, "form", "") in {"percent", "bps"}
        if percent:
            sign, digits, exponent = number.as_tuple()
            number = Decimal((sign, digits, cast("int", exponent) + 2))
        if not percent and not currency:
            return _Sum()
        each = getattr(quantity, "per", None)
        return _Sum(_number(number), currency, _per(each), rate=bool(each))
    # Only a simple product can be represented by the graph's value, unit and
    # base. Dropping any other operand (e.g. VAT in "£50 plus VAT") changes it.
    if kind != "Mul":
        return _Sum()
    items = getattr(formula, "items", ())
    constants = [i for i in items if type(i).__name__ == "Const"]
    if len(constants) != 1:
        return _Sum()
    out = _read_sum(constants[0])
    if out.value is None:
        return out
    counted = False
    for item in items:
        if item is constants[0]:
            continue
        if type(item).__name__ != "Var":
            return _Sum()
        counts = getattr(item, "counts", None)
        if counts:
            unit = _per(counts)
            if counted or (out.rate and out.per != unit):
                return _Sum()
            counted = True
            out = replace(out, per=unit, rate=True)
        elif (
            not out.currency
            and out.base is None
            and getattr(item, "end", None)
            and getattr(item, "hint", None) not in {"blank", "rate", "percentage"}
        ):
            out = replace(out, base=(item.start, item.end))
        else:
            return _Sum()
    return out
