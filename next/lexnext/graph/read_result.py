# SPDX-License-Identifier: MIT
"""Turn the core's extraction result into the facts the graph links.

It goes by kind names, parts and relations, and by the few fields it needs from
each value. It imports no extractor, so it works with whichever are installed,
and a kind that nobody extracted is simply missing from the graph.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import accumulate, pairwise
from typing import Any, Final, cast

from lexnext import Extraction, ExtractionResult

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
)
from .timing import UNITS as _UNITS
from .timing import read_date, read_length, read_relation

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
_FIXES: Final = r"(?:un)?(?:cur|remed|rectif|correct)\w*"
_NOT_FIXED: Final = re.compile(
    rf"\b(?:if|unless|where|when)\b|\b(?:not|never|without)\b.*\b{_FIXES}|\bfail\w*\b|\buncured\b"
    r"|\bunremedied\b",
    re.I | re.S,
)
_DATE_CUE: Final = re.compile(
    r"\b(?:on\s+or\s+before|on\s+or\s+after|not\s+before|not?\s+(?:later|earlier)\s+than"
    r"|by|on|until|before|after|from"
    r"|within|for|during|starting\s+on|(?:at\s+least|not\s+less\s+than))"
    r"\s+(?:(?:a|the)\s+)?(?:period\s+of\s+)?$",
    re.I,
)
_FIRST_DAY: Final = re.compile(r"(?:on\s+or\s+after|not\s+before|not?\s+earlier\s+than)\b", re.I)
_BEFORE_DAY: Final = re.compile(r"(?:before|prior\s+to)\b", re.I)
_OR_DAY: Final = re.compile(
    r"(?:\s*+,)?\s++or\s+(?:(?:by|on|before|prior\s+to|no\s+later\s+than)\s+)?", re.I
)
_OTHER_DAY: Final = "Check which date applies. The contract gives more than one possibility."
_EVENT_CHOICE: Final = re.compile(r"\b(?:earlier|later)\s+of\b", re.I)
_CLOCK: Final = re.compile(
    r"\b(?:noon|midnight|close\s+of\s+business|\d{1,2}(?::\d{2}|(?:[:.]\d{2})?\s*[ap]\.?m))\b",
    re.I,
)
_AT_CLOCK: Final = re.compile(rf"(?:\s*+,)?\s++at\s+{_CLOCK.pattern}", re.I)
_CHECK_CLOCK: Final = "Check the time and time zone. A date alone cannot describe this cutoff."
_THEN_CAP: Final = re.compile(
    r"[^.;\n]{0,60}\b(?:up\s+to|maximum|exceed(?:ing)?|capped|cap\s+of)\b[^.;\n]{0,20}", re.I
)
_SOON: Final = re.compile(
    r"\s*(?:before|prior\s+to|by|immediately|promptly|forthwith|at\s+once|as\s+soon\s+as"
    r"|(?:no|not)\s+later\s+than|without\s+(?:undue\s+)?delay)\b",
    re.I,
)
"""Limits that give no number. "Monthly" and "in advance" say when, but set no limit."""
_PERIOD: Final = re.compile(r"\b(?:period|term|duration|life)\b", re.I)
_ARTICLE: Final = re.compile(r"^(?:the|an?)\s+", re.I)
_JUST_BEFORE: Final = 3  # "Until the Closing, the Seller shall ...", when the duty starts at "the"
_LONGER_NAME: Final = re.compile(r"[ \t]+[A-Z][a-z]+")
_EVENT_RELATION: Final[dict[str, Relation]] = {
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
    r"\s+[A-Z][\w.]*",
)
_PER: Final = re.compile(
    r"^\W{0,3}(?:\w+\W+){0,8}?(?:per|a|an|each|every)\s+(?:full\s+|calendar\s+|part\s+of\s+a\s+)?"
    r"(hour|day|week|month|year|annum)\b",
    re.I,
)
_UP_TO: Final = re.compile(r"\b(?:up\s+to|maximum\s+of|not\s+exceed(?:ing)?)\b", re.I)
_LIABILITY_OF: Final = re.compile(
    r"^(?:the\s+)?(.{2,60}?)['\u2019]s?\s+(?:\w+\s+){0,3}liability\b", re.I
)


def facts_from_result(result: ExtractionResult, *, doc: str = "contract", title: str = "") -> Facts:
    """Return the graph's input, from everything that was extracted from one document."""
    return _Reader(result).read(doc, title)


def _confidence(found: Found) -> float:
    if found.confidence is not None:
        return found.confidence
    score = found.raw_score
    return score if score is not None and 0 <= score <= 1 else 0.7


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
        # Older extractors can give separate deadlines for "by May 3 or by May 6".
        self.date_choices = {
            (day.start, day.end)
            for a, b in pairwise(self.dates.items)
            if a.kind == b.kind == "date" and _OR_DAY.fullmatch(self.text, a.end, b.start)
            for day in (a, b)
        }
        self.barred = {p.start for f in self.of("prohibition") for p in f.parts_of("timing")}
        self.durations = _Nearby([f for f in self.of("duration") if f.value is not None])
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
        parties = tuple(self.parties())
        parties = (*parties, *self.defined_parties(parties))
        terms = tuple(self.terms(parties))
        uses = self.timed_uses(terms)
        norms = tuple(self.timed(self.cured(tuple(self.norms())), uses))
        first_line = next((line.strip() for line in self.text.splitlines() if line.strip()), "")
        facts = Facts(
            doc=doc,
            text=self.text,
            title=title or first_line[:120],
            clauses=tuple(self.clauses()),
            parties=parties,
            terms=terms,
            references=tuple(self.references()),
            norms=norms,
            deadlines=tuple(self.deadlines(norms, terms, uses)),
            amounts=tuple(self.amounts()),
        )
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

    def parties(self) -> Iterator[Party]:
        pronouns = self.pronouns()
        for item in self.of("party"):
            value = item.value
            names = (
                *getattr(value, "aliases", ()),
                *getattr(value, "short_names", ()),
                getattr(value, "role", None),
            )
            mentions = [
                i
                for i in self.sources["mention.refers_to", item.id]
                if (m := self.result.get(i)) is not None and m.kind == "mention.party"
            ]
            yield Party(
                **self.common(item),
                name=str(getattr(value, "name", None) or item.text),
                aliases=tuple(dict.fromkeys(n for n in names if n)),
                mentions=tuple(sorted({*self.ranges(mentions), *pronouns.get(item.id, ())})),
            )

    def defined_parties(self, known: tuple[Party, ...]) -> Iterator[Party]:
        """Return parties that only a label shows: 'Acme Ltd ("the Supplier") wants to buy'.

        The label must stand for a name, and something must bind it by that label.
        """
        names = {n.lower() for p in known for n in (p.name, *p.aliases)}
        actors = [r for kind in _NORMS for f in self.of(kind) for r in self.parts(f, "actor")]
        said = {_ARTICLE.sub("", " ".join(self.text[s:e].split())).lower() for s, e in actors}
        labels: dict[Range, list[Found]] = defaultdict(list)
        for item in self.of("term.definition"):
            for start, end in self.parts(item, "meaning")[:1]:
                name = _NAME.match(self.text, start, end)
                if name and _LABEL.match(self.text, name.end()):
                    labels[name.span()].append(item)
        for (start, end), items in sorted(labels.items()):
            aliases = [  # "the Trust" and "Trust" are one label
                _ARTICLE.sub("", str(getattr(i.value, "normalized", None) or i.text)) for i in items
            ]
            full = " ".join(self.text[start:end].split())
            if names & {full.lower(), *map(str.lower, aliases)}:
                continue
            if not said & set(map(str.lower, aliases)):
                continue
            yield Party(
                id=f"party-{start}",
                start=start,
                end=end,
                confidence=0.8,
                rule="graph.label",
                name=full,
                aliases=tuple(dict.fromkeys(aliases)),
            )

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

    def norms(self) -> Iterator[Norm]:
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
                )

    def timed(self, norms: tuple[Norm, ...], uses: list[Range]) -> Iterator[Norm]:
        """Add "from the Start Date" to a duty's timing, when the term is defined as a time."""
        for norm in norms:
            extra = []
            for use in _inside(uses, norm.range):
                if norm.start == use[0] or _touches(
                    use, [*norm.timing, *norm.conditions, *norm.exceptions]
                ):
                    continue
                cue = _DATE_CUE.search(self.text, max(norm.start, use[0] - 40), use[0])
                if cue:
                    extra.append((cue.start(), use[1]))
            yield replace(norm, timing=(*norm.timing, *extra)) if extra else norm

    def timed_uses(self, terms: tuple[Term, ...]) -> list[Range]:
        """Return where the document uses a term whose short definition is a date or a length."""
        times = sorted(
            (f.start, f.end)
            for kind in ("deadline", "date", "duration")
            for f in self.of(kind)
            if f.value is not None
        )
        out: list[Range] = []
        for term in terms:
            if term.end - term.start >= _SHORT:
                continue
            said = self.text[term.start : term.end]
            if any(_inside(times, term.range)) or read_length(said):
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

    def deadlines(
        self, norms: tuple[Norm, ...], terms: tuple[Term, ...], uses: list[Range]
    ) -> Iterator[Deadline]:
        """Read time limits, then the dates and lengths in duties that no limit covers."""
        # "Lease" inside "the Lease Commencement Date" does not name a time by itself.
        named = _Ranges(p for p in uses if not _LONGER_NAME.match(self.text, p[1]))
        periods = _Ranges(t.range for t in terms if _PERIOD.search(t.term))
        made = []
        for found in self.of("deadline"):
            limit = self.deadline(found)
            if limit is None:
                continue
            if (
                limit.value is None
                and limit.date is None
                and limit.caution is None
                and named.touches(limit.trigger or limit.range)
            ):
                continue  # "by the Delivery Date": the definition holds the time
            if limit.relation == "within" and periods.touches(limit.range):
                limit = replace(limit, relation="during")
            made.append(limit)
        homes = _Ranges(n.range for n in norms)
        made += self.event_periods(homes, _Ranges(d.range for d in made))
        yield from made
        taken = [d.range for d in made]
        taken += [
            (f.start, f.end)
            for f in self.of("deadline")
            if getattr(f.value, "role", None) in {"lookback", "cure"}
        ]
        parts = sorted({r for n in norms for r in n.timing})
        short = sorted({t.range for t in terms if t.end - t.start < _SHORT})
        done: set[Range] = set()
        occupied, defined = _Ranges(taken), _Ranges(uses)
        for part in parts:
            if occupied.touches(part):
                continue
            done.add(part)
            inside = next(self.dates.inside(part), None) or next(self.durations.inside(part), None)
            if inside:
                yield self.plain(part, inside)
            elif (read := self.from_words(part, part)) is not None:
                yield read
            elif not defined.touches(part) and _SOON.match(self.text, *part):
                yield self.from_words(part, part, always=True)  # type: ignore[misc]
        if self.dates.items or self.durations.items:
            short_terms = _Ranges(short)
            # Dates have priority over durations even if the duration occurs earlier.
            for group in (self.dates, self.durations):
                yield from self.loose(group, done, occupied, short_terms, homes)
        elif not taken:
            for place in short:
                if not _touches(place, done):
                    read = self.from_words(place, None)
                    if read is not None and read.range not in done:
                        done.add(read.range)
                        yield read

    def loose(
        self,
        group: _Nearby,
        done: set[Range],
        taken: _Ranges,
        short: _Ranges,
        homes: _Ranges,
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
            cue = _DATE_CUE.search(self.text[max(0, found.start - 40) : found.start])
            if short.covers(spot):
                yield self.plain(spot, found)
            elif cue and homes.covers(spot):
                yield self.plain((found.start - len(cue[0]), found.end), found)
            else:
                continue
            done.add(spot)
            end = found.end

    def event_periods(self, homes: _Ranges, taken: _Ranges) -> Iterator[Deadline]:
        """Return times in duties that an event alone sets: "until the Closing"."""
        for found in self.of("period.event"):
            relation = _EVENT_RELATION.get(str(getattr(found.value, "relation", "")))
            place = found.start, found.end
            if relation is None or taken.touches(place):
                continue
            if not homes.covers(place) and not homes.starts_near(found.end):
                continue
            trigger = self.parts(found, "trigger")
            yield Deadline(
                **self.common(found),
                relation=relation,
                trigger=trigger[0] if trigger else None,
            )

    def _duration_caution(self, found: Found) -> str | None:
        """Keep a warning even when the offset includes words before the disputed number."""
        if self.cautions:
            for part in self.parts(found, "offset"):
                for item in self.durations.inside(part):
                    if warning := self.cautions.get((item.start, item.end)):
                        return warning
        return None

    def _direct_date(self, found: Found) -> tuple[str | None, int, str | None]:
        """Keep the written day, unless choosing it would settle an unresolved question."""
        if getattr(found.value, "event", None) == "choice" or _EVENT_CHOICE.search(found.text):
            return None, found.end, _OTHER_DAY
        day = None
        end = found.end
        for item in self.dates.between(found.start - self.dates.longest, found.end + 2):
            if item.start >= found.end + 2 or item.end <= found.start:
                continue
            end = max(end, item.end)  # a cue may include only the first word of the date
            value = _iso(item.value)
            if (
                item.alternatives
                or (item.start, item.end) in self.date_choices
                or (day and value and day != value)
            ):
                return None, end, _OTHER_DAY
            day = value or day
        if day is None:
            day, _, caution = _written_day(found.text)
            return day, end, caution
        return day, end, None

    def _date_conditions(
        self, place: Range, day: str, relation: Relation
    ) -> tuple[Relation, str | None, str | None]:
        """Preserve a first allowed day and flag a time of day that needs checking."""
        if _FIRST_DAY.match(self.text, *place) or (
            relation == "before" and place[0] in self.barred
        ):
            relation = "not_before"
        if _CLOCK.search(self.text, *place) or _AT_CLOCK.match(self.text, place[1]):
            # Before 4 pm on Friday still allows part of Friday.
            return relation, None if relation == "before" else day, _CHECK_CLOCK
        return relation, day, None

    def deadline(self, found: Found) -> Deadline | None:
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
        trigger = self.parts(found, "trigger")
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
            trigger = ()
        elif way == "before":
            relation = "at_least_before" if limit == "min" or minimum is not None else "before"
        elif way == "by":
            if limit == "min":
                relation = "not_before"
            elif limit == "exact":
                relation = "on"
            elif _BEFORE_DAY.match(found.text):
                relation = "before"
            else:
                relation = "by"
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
            day, common["end"], warning = self._direct_date(found)
            if day is not None:
                place = found.start, common["end"]
                relation, day, warning = self._date_conditions(place, day, relation)
                if day is not None:
                    trigger = ()
            caution = warning or caution
        return Deadline(
            **common,
            relation=relation,
            value=value,
            unit=unit,
            trigger=trigger[0] if trigger else None,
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
        caution = self.cautions.get((found.start, found.end))
        if date:
            if place == (found.start, found.end):
                relation = "on"
            if found.alternatives or (found.start, found.end) in self.date_choices:
                date, caution = None, _OTHER_DAY
            else:
                relation, date, caution = self._date_conditions(place, date, relation)
        elif place == (found.start, found.end):
            relation = "during"
        return Deadline(
            **common,
            relation=relation,
            value=value,
            unit=unit,
            date=date,
            caution=caution,
        )

    def from_words(
        self, place: Range, whole: Range | None, *, always: bool = False
    ) -> Deadline | None:
        """Read a limit from the text itself, for when no extractor read it."""
        said = self.text[place[0] : place[1]]
        length = read_length(said)
        day, where, caution = (None, length[1], None) if length else _written_day(said)
        if where is None and not always:
            return None
        spot = whole or (place[0] + where[0], place[0] + where[1]) if where else place
        relation = read_relation(self.text[spot[0] : spot[1]])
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
        for item in (*self.of("payment"), *self.of("measure")):
            formula = getattr(item.value, "formula", None)
            if formula is None:
                continue
            found += self.meant(item, formula, getattr(item.value, "bound", "exact"))
        found.sort(key=lambda a: (a.start, -a.end))
        out: list[Amount] = []
        for amount in found:
            last = out[-1] if out else None
            if last and last.start <= amount.start and amount.end <= last.end:
                continue
            if last and last.per and last.cap is None and amount.kind == "cap" and amount.value:
                between = self.text[last.end : amount.start]
                if _THEN_CAP.fullmatch(between):
                    out[-1] = _capped(last, amount)
                    continue
            out.append(amount)
        yield from out
        taken = _Ranges(a.range for a in out)
        for name in ("money", "percent"):
            for item in self.of(name):
                if item.kind == name and not taken.touches((item.start, item.end)):
                    bare = self.bare(item)
                    if bare is not None:
                        yield bare

    def meant(self, item: Found, formula: object, bound: str) -> Iterator[Amount]:
        limit = cast("AmountKind | None", {"at_most": "cap", "at_least": "floor"}.get(bound))
        name = type(formula).__name__
        branches = getattr(formula, "items", ()) if name in {"Max", "Min"} else ()
        sums = [_read_sum(b) for b in branches]
        if name == "Min" and len(sums) == 2:
            rate, cap = sums if sums[0].rate else reversed(sums)
            if rate.rate and not cap.rate and cap.value is not None:
                yield _capped(self.amount(item, rate, limit), self.amount(item, cap, "cap"))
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
                    yield replace(
                        self.amount(item, one, limit),
                        id=f"{item.id}/{made}", start=spot.start, end=spot.end,
                    )  # fmt: skip
            if made:
                return
        yield self.amount(item, _Sum() if branches else _read_sum(formula), limit)

    def amount(self, item: Found, said: _Sum, limit: AmountKind | None) -> Amount:
        kind: AmountKind = "fixed" if said.currency else "percent"
        if said.value is None:
            kind = "formula"
        elif said.rate:
            kind = "rate"
        base = (
            said.base if said.base and 0 <= said.base[0] < said.base[1] <= len(self.text) else None
        )
        return Amount(
            **self.common(item),
            kind=limit or kind,
            value=said.value,
            currency=said.currency,
            per=said.per,
            base=base,
        )

    def bare(self, item: Found) -> Amount | None:
        """Return a figure on its own, judged by the words beside it."""
        value, currency = _figure(item.value)
        if value is None:
            return None
        after = self.text[item.end : item.end + 80].split("\n")[0]
        before = self.text[max(0, item.start - 30) : item.start]
        per = _PER.search(after)
        kind: AmountKind = "fixed" if currency else "percent"
        if per:
            kind = "rate"
        elif _UP_TO.search(before):
            kind = "cap"
        return Amount(
            **self.common(item),
            kind=kind,
            value=value,
            currency=currency,
            per=_per(per[1]) if per else None,
        )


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


def _capped(rate: Amount, cap: Amount) -> Amount:
    return replace(
        rate,
        end=max(rate.end, cap.end),
        cap=cap.value,
        cap_unit="currency" if cap.currency else "percent",
        cap_currency=cap.currency,
        cap_base=cap.base,
    )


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


def _iso(value: object) -> str | None:
    """Return a full date as ISO 8601. A date without its year or day is not one."""
    year, month, day = (getattr(value, name, None) for name in ("year", "month", "day"))
    if not (isinstance(year, int) and isinstance(month, int) and isinstance(day, int)):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def _per(name: object) -> Unit | None:
    """Return the unit of a rate. A rate per quarter or minute has no unit here, so it has none."""
    key = str(name or "").lower().replace(" ", "_").replace("working_", "business_")
    unit, times = _UNITS.get(key, (None, 1))
    return unit if times == 1 else None


def _known(name: object) -> bool:
    """Whether this is the name of a unit of time."""
    return str(name or "").lower().replace(" ", "_").replace("working_", "business_") in _UNITS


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
        return _Sum(_number(number), currency, _per(each), rate=_known(each))
    if kind not in {"Mul", "Add"}:
        return _Sum()
    items = getattr(formula, "items", ())
    stated = [s for i in items if (s := _read_sum(i)).value is not None]
    if len(stated) != 1:
        return _Sum()
    out = stated[0]
    for item in items:
        if type(item).__name__ != "Var" or kind == "Add":
            continue
        counts = getattr(item, "counts", None)
        if _known(counts):
            out = replace(out, per=out.per or _per(counts), rate=True)
        elif out.currency is None and out.base is None and getattr(item, "end", None):
            out = replace(out, base=(item.start, item.end))
    return out
