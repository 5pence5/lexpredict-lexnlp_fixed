"""A readable overview of one contract, made from what the extractors found.

It adds nothing of its own: every line stands for one extraction, or for one point of
the review, and keeps it.
"""

from __future__ import annotations

import re
import textwrap
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Final

from lexnext._durations import duration_text, notice_text, renewal_limit_text
from lexnext.core.model import Extraction
from lexnext.core.result import ExtractionResult
from lexnext.core.values import DateValue, DurationValue
from lexnext.structure.outline import is_one_of, outline
from lexnext.structure.sentences import sentences

if TYPE_CHECKING:
    from lexnext.review.model import Point, Review

_DATES: Final = {
    "date.agreement": "date of the contract",
    "date.effective": "takes effect",
    "date.expiry": "ends",
    "date.signature": "signed",
}
_DUTIES: Final = (
    ("Must", "obligation"),
    ("Must not", "prohibition"),
    ("May", "permission"),
    ("Not obliged, or liability limited", "exemption"),
)
_EXPECTED: Final = ("Parties", "Dates", "Money", "Time limits", "Must")
_ANSWERS: Final = (("contract.law", "Governing law"), ("contract.end", "When it ends"))
_MONTHS: Final = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_LAWS: Final = ("citation.legislation", "citation.case", "citation.rule", "citation.treaty")
# Without any of these a review would call things missing that were never looked for.
_REVIEW_NEEDS: Final = (("clauses",), ("terms",), ("parties", "facts"), ("deadlines", "facts"))
_REVIEW_NOTE: Final = (
    "Rules found these, and some will be wrong. It is no legal advice, and a short list "
    "does not mean that the contract is fine."
)
_LIMITS: Final = ("condition", "exception", "timing")
_GLANCE: Final = "At a glance"
_CLOSER: Final = "Worth a closer look"
_WHOLE: Final = frozenset({_GLANCE, _CLOSER})
"""Sections whose lines are wrapped and not cut, because half of one would mislead."""
_LONG: Final = 160  # characters of a duty that is still shown whole
_QUOTE: Final = 220  # characters of the contract's own words below a line
_QUOTED: Final = frozenset({"contract.end", "contract.renewal", "contract.renewal_notice"})
_ABOUT_TERM: Final = re.compile(
    r"\b(?:renew|exten[ds]|continu|expir|terminat|remain)\w*", re.IGNORECASE
)
_NAME: Final = 60  # characters of the words for one side
_NO_NAME: Final = re.compile(
    r"(?:it|they|he|she|this|these|such|which|who|that|its|their|his|her|any|each|no|there)\b",
    re.IGNORECASE,
)
_ENDS: Final = re.compile(r"(?:\w+\s+){0,2}(?:terminat|cancel|end\b)", re.IGNORECASE)
_WIDTH: Final = 300  # characters of one line in ``str(summary)``


@dataclass(frozen=True, slots=True)
class SummaryLine:
    """One line of a summary, and what it stands for."""

    text: str
    clause: str | None
    """The number of the clause it stands in, such as "5.2"."""
    source: Extraction[object] | Point
    """An extraction, or a :class:`~lexnext.review.Point` under "Worth a closer look"."""
    quote: str = ""
    """The contract's own words, for the lines that matter most if they are wrong: when the
    contract ends, whether it renews and when notice is due. ``to_text`` writes it below."""


@dataclass(frozen=True, slots=True)
class SummarySection:
    """Lines on one subject, in the order of the contract."""

    title: str
    lines: tuple[SummaryLine, ...]
    note: str = ""
    """What to know about these lines. ``to_text`` writes it below them."""


@dataclass(frozen=True, slots=True)
class Summary:
    """What :func:`summarize` returns. ``print(summary)`` shows it."""

    sections: tuple[SummarySection, ...]
    """Only subjects on which something was found."""
    not_found: tuple[str, ...] = ()
    """Subjects that most contracts deal with, and that the results hold nothing on."""

    def section(self, title: str) -> SummarySection | None:
        """Return the section with this title, if anything was found for it."""
        return next((s for s in self.sections if s.title == title), None)

    def to_text(self, *, limit: int | None = 10, width: int = _WIDTH) -> str:
        """Write the summary as plain text.

        Args:
            limit: The most lines for each section, and twice as many for
                "At a glance". ``None`` shows all.
            width: Longer lines are cut to this many characters, and wrapped where half of
                a line would mislead.

        """
        if not self.sections:
            return "Nothing was found. That does not mean that the contract is empty of it."
        text = "\n\n".join("\n".join(_written(s, limit, width)) for s in self.sections)
        if self.not_found:
            missing = f"Nothing found, so look for yourself: {', '.join(self.not_found)}"
            text += "\n\n" + "\n".join(textwrap.wrap(missing, max(20, width)))
        return text

    def __str__(self) -> str:
        return self.to_text()


def _written(section: SummarySection, limit: int | None, width: int) -> Iterator[str]:
    yield section.title
    if limit is not None and section.title == _GLANCE:
        limit *= 2  # each line answers another question
    shown = section.lines if limit is None else section.lines[:limit]
    margin = max(len(line.clause or "") for line in shown)
    for line in shown:
        start = f"  {line.clause or '':<{margin}}  " if margin else "  "
        room = max(20, width - len(start))
        if section.title in _WHOLE:
            yield from _wrapped(line.text, start, room)
            if line.quote:
                yield from _wrapped(f"“{line.quote}”", " " * (len(start) + 2), max(20, room - 2))
            continue
        text = line.text if len(line.text) <= room else line.text[: room - 1].rstrip() + "…"
        yield start + text
    if more := len(section.lines) - len(shown):
        yield f"  … and {more} more"
    if section.note:
        yield from _wrapped(section.note, "  ", max(20, width - 2))


def _wrapped(text: str, start: str, room: int) -> Iterator[str]:
    for number, piece in enumerate(textwrap.wrap(text, room)):
        yield (" " * len(start) if number else start) + piece


def summarize(result: ExtractionResult) -> Summary:
    """Sort the main results of one contract into a short, readable overview.

    Run ``extract()`` without ``kinds`` first: a subject that was not asked for is
    missing here too. A missing section never means that the contract is silent.
    """
    clause = _clause_finder(result)

    text = result.document.text

    def lines(
        found: Iterable[Extraction[object]],
        write: Callable[[Extraction[object]], str],
        place: Callable[[Extraction[object]], int] = lambda e: e.start,
    ) -> tuple[SummaryLine, ...]:
        return tuple(SummaryLine(_flat(write(e)), clause(place(e)), e) for e in found)

    def norm(e: Extraction[object]) -> str:
        return _norm(e, text, crowded)

    limits = result.of_kind("deadline")
    laws = _once(e for kind in _LAWS for e in result.of_kind(kind))
    # "..., which shall not be unreasonably withheld" says nothing without what it is about.
    norms = [
        e
        for _, kind in _DUTIES
        for e in result.of_kind(kind)
        if not e.text.lower().startswith(("which ", "that ", "who "))
    ]
    norms.sort(key=_norm_place)
    crowded = _crowded(norms)
    lengths = [
        e
        for e in result.of_kind("duration")
        if not any(o.start <= e.start and e.end <= o.end for o in limits)
    ]
    glance: dict[str, SummaryLine] = {}  # two rules that read alike are shown once
    sides = _Sides(norms, text)
    facts = [pair for write in (_title, _law, _end, _renewal, _notice) for pair in write(result)]
    facts += [pair for write in _RULES for pair in write(result, sides)]
    quoted: set[str] = set()
    for e, words in facts:
        quote = _excerpt(e) if e.kind in _QUOTED else ""
        if quote in quoted or quote[:40] in _flat(words):
            quote = ""  # the line above has shown it, or this one is made of it
        quoted.add(quote)
        glance.setdefault(_flat(words), SummaryLine(_flat(words), clause(e.start), e, quote))
    sections = [
        SummarySection(_GLANCE, tuple(glance.values())),
        SummarySection("Parties", lines(_parties(result), _party)),
        SummarySection("Dates", lines(_dates(result), _date)),
        SummarySection("Money", lines(_money(result), _amount)),
        SummarySection("Time limits", lines(limits, lambda e: _time_limit(e, norms, norm))),
        SummarySection("Other lengths of time", lines(lengths, _with_its_sentence(result))),
        *(
            SummarySection(title, lines([e for e in norms if e.kind == kind], norm, _norm_place))
            for title, kind in _DUTIES
        ),
        SummarySection("Laws and cases named", lines(laws, _words)),
        *_to_check(result, clause),
    ]
    missing = [s.title for s in sections if not s.lines and s.title in _EXPECTED]
    missing += [name for kind, name in _ANSWERS if not result.of_kind(kind)]
    return Summary(tuple(s for s in sections if s.lines), tuple(missing))


def _clause_finder(result: ExtractionResult) -> Callable[[int], str | None]:
    """Return a function that gives the number of the innermost clause at a position."""
    clauses = sorted(
        (b.start, -b.end, b.label.full or b.label.text)
        for b in outline(result.document).blocks
        if b.label is not None and is_one_of(b.kind, ("clause", "attachment"))
    )

    def find(position: int) -> str | None:
        number = None
        for start, end, label in clauses:
            if start > position:
                break
            if position < -end:
                number = label  # sorted, so a later one that fits lies further inside
        return number

    return find


def _flat(text: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def _words(e: Extraction[object]) -> str:
    return e.text


def _crowded(norms: Sequence[Extraction[object]]) -> frozenset[str]:
    """Return the ids of duties whose words hold another duty's as well."""
    triggers = sorted((p.start, e.id) for e in norms for p in e.parts if p.role == "trigger")
    found = set()
    for e in norms:
        first = bisect_left(triggers, (e.start, ""))
        inside = triggers[first : bisect_left(triggers, (e.end, ""))]
        if any(other != e.id for _, other in inside):
            found.add(e.id)
    return frozenset(found)


def _norm(e: Extraction[object], text: str, crowded: frozenset[str]) -> str:
    """Return a short duty whole, and of others who it binds, the act and its limits.

    The words of a list, or of "A shall pay and B shall deliver", hold other duties
    too. What stands between the pieces is left out with any "not" in it, so the
    line needs the section's title.
    """
    act = next((p for p in e.parts if p.role == "action"), None)
    if act is None or (len(e.text) <= _LONG and e.id not in crowded):
        return e.text
    who = next((text[p.start : p.end] for p in e.parts if p.role == "actor"), None)
    limits = [
        text[p.start : p.end]
        for p in sorted(e.parts, key=lambda p: p.start)
        if p.role in _LIMITS and not (p.start < act.end and act.start < p.end)
    ]
    line = f"{who}: " if who else ""
    line += text[act.start : act.end]
    return f"{line} ({'; '.join(limits)})" if limits else line


def _norm_place(e: Extraction[object]) -> int:
    """Return where the act itself stands: the right item of a list, not its first line."""
    return next((p.start for p in e.parts if p.role == "action"), e.start)


def _once(found: Iterable[Extraction[object]]) -> list[Extraction[object]]:
    """Keep the first of several with the same words, in the order of the contract."""
    first: dict[str, Extraction[object]] = {}
    for e in sorted(found, key=lambda e: e.start):
        first.setdefault(_flat(e.text), e)
    return list(first.values())


# Plug-in values are read by attribute, because a plug-in may be missing or replaced.


def _parties(result: ExtractionResult) -> list[Extraction[object]]:
    """Leave out what names no other party: "CLIENT" beside "Alder Ltd (Client)"."""
    parties = result.of_kind("party")
    roles = {str(role).casefold() for e in parties if (role := getattr(e.value, "role", None))}
    best: dict[str, Extraction[object]] = {}
    for e in sorted(parties, key=lambda e: getattr(e.value, "role", None) is None):
        name = str(getattr(e.value, "name", None) or e.text).casefold()
        if name not in roles or getattr(e.value, "role", None):
            best.setdefault(name, e)
    return sorted(best.values(), key=lambda e: e.start)


def _party(e: Extraction[object]) -> str:
    name = getattr(e.value, "name", None) or e.text
    role = getattr(e.value, "role", None)
    number = getattr(e.value, "registration_number", None)
    line = f"{name} ({role})" if role and role != name else str(name)
    return f"{line}, number {number}" if number else line


def _dates(result: ExtractionResult) -> list[Extraction[object]]:
    """Return the dates whose purpose is known, then the others."""
    return sorted(result.of_kind("date"), key=lambda e: e.kind not in _DATES)


def _date(e: Extraction[object]) -> str:
    what = _DATES.get(e.kind)
    line = f"{e.text}: {what}" if what else e.text
    if e.alternatives:  # 1/2/2027
        readings = [_day(value) for value in (e.value, *e.alternatives)]
        line += f" (read as {readings[0]}, but could be {' or '.join(readings[1:])})"
    return line


def _day(value: object) -> str:
    if not isinstance(value, DateValue):
        return str(value)
    parts = (value.day, _MONTHS[value.month - 1] if value.month else None, value.year)
    return " ".join(str(part) for part in parts if part is not None)


def _money(result: ExtractionResult) -> list[Extraction[object]]:
    """Return sums with a meaning, and plain amounts that none of these covers."""
    terms = [
        e for e in result.of_kind("payment") if e.kind != "payment.schedule" and e.value is not None
    ]
    alone = [
        e
        for e in result.of_kind("money")
        if not any(t.start <= e.start and e.end <= t.end for t in terms)
    ]
    # An amount can be a term and also a cap. The more exact kind says more.
    best: dict[tuple[int, int], Extraction[object]] = {}
    for e in sorted((*terms, *alone), key=lambda e: e.kind == "payment.term"):
        best.setdefault((e.start, e.end), e)
    return sorted(best.values(), key=lambda e: (e.start, e.end))


def _amount(e: Extraction[object]) -> str:
    purpose = getattr(e.value, "purpose", None)
    limit = {"payment.cap": "at most", "payment.floor": "at least"}.get(e.kind)
    about = [str(purpose).replace("_", " ")] if purpose and purpose != "other" else []
    if limit:
        about.append(limit)
    return f"{e.text}: {', '.join(about)}" if about else e.text


def _with_its_sentence(result: ExtractionResult) -> Callable[[Extraction[object]], str]:
    spans = sentences(result.document)
    text = result.document.text

    def write(e: Extraction[object]) -> str:
        around = next((s for s in spans if s.start <= e.start and e.end <= s.end), None)
        return f"{e.text}: {text[around.start : around.end]}" if around else e.text

    return write


def _time_limit(
    e: Extraction[object],
    norms: list[Extraction[object]],
    write: Callable[[Extraction[object]], str],
) -> str:
    """Return the limit with the duty it belongs to, if it stands in one."""
    own = [n for n in norms if any(p.start <= e.start and e.end <= p.end for p in n.parts)]
    if not own:
        return e.text
    norm = min(own, key=lambda n: n.end - n.start)
    if len(norm.text) <= _LONG:
        return f"{e.text}: {norm.text}"
    title = next((title for title, kind in _DUTIES if norm.kind == kind), norm.kind)
    return f"{e.text} ({title.lower()}): {write(norm)}"


type _Written = Iterator[tuple[Extraction[object], str]]


def _title(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.title"):
        yield e, f"Title: {e.text}"


def _law(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.law"):
        yield e, f"Governing law: {getattr(e.value, 'name', None) or 'left blank'}"


def _end(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.end"):
        until, length = getattr(e.value, "date", None), getattr(e.value, "length", None)
        if e.alternatives:
            days = [
                _day(day)
                for v in (e.value, *e.alternatives)
                if (day := getattr(v, "date", None)) is not None
            ]
            if len(days) > 1:
                why = e.attribute("doubt") if length else "check the date order"
                yield e, f"Ends: {' or '.join(days)} ({why})"
            else:
                yield e, f"Ends: check the date order ({e.attribute('doubt')})"
            continue
        match getattr(e.value, "outcome", None):
            case "date" if until is not None:
                line = _day(until)
                if e.attribute("worked_out"):
                    start = getattr(e.value, "start", None)
                    line += f", counted as {_long(length)} from {_day(start)}"
                if made := _made_later(result, until):
                    line += f" (but the contract is dated {_day(made)}, so check this)"
                elif doubt := e.attribute("doubt"):
                    line += f" ({doubt})"
            case "open":
                line = "runs until somebody ends it"
            case "length" if length is not None:
                if doubt := e.attribute("doubt"):
                    line = f"check the term length ({doubt})"
                elif getattr(e.value, "start", None):
                    line = f"check the end date after {_long(length)}"
                else:
                    line = f"after {_long(length)}, but the day it starts was not found"
            case "blank":
                line = "left blank"
            case _:
                line = textwrap.shorten(e.text, _LONG, placeholder="…")
        yield e, f"Ends: {line}"


def _made_later(result: ExtractionResult, end: DateValue) -> DateValue | None:
    """Return the date of the contract, if it is later than the day found for its end."""
    last = _whole(end)
    made = [e.value for e in result.of_kind("date.agreement") if isinstance(e.value, DateValue)]
    days = [day for value in made if (day := _whole(value))]
    if last is None or not days or min(days) <= last:
        return None
    return next(value for value in made if _whole(value) == min(days))


def _whole(value: DateValue) -> date | None:
    if value.year is None or value.month is None or value.day is None:
        return None
    return date(value.year, value.month, value.day)


def _how(result: ExtractionResult) -> str | None:
    return next((getattr(e.value, "how", None) for e in result.of_kind("contract.renewal")), None)


def _renewal(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.renewal"):
        length = getattr(e.value, "length", None)
        how = {
            "automatic": "by itself, unless somebody stops it",
            "optional": "if a party chooses to",
            "agreed": "only if both sides agree",
            "none": "no",
        }.get(getattr(e.value, "how", ""), e.text)
        if limit := renewal_limit_text(e):
            how += f", {limit}"
        if length is not None:
            how += f", for {_long(length)}"
            how += " each time" if getattr(e.value, "repeats", False) else ""
        if doubt := e.attribute("doubt"):
            how += f", check the renewal period ({doubt})"
        yield e, f"Renews: {how}"


def _notice(result: ExtractionResult) -> _Written:
    """Say how long before the end to act: to stop a renewal, or to ask for one."""
    asked = _how(result) in ("optional", "agreed")
    ends = [getattr(e.value, "date", None) for e in result.of_kind("contract.end")]
    doubted = any(isinstance(day, DateValue) and _made_later(result, day) for day in ends)
    for e in result.of_kind("contract.renewal_notice"):
        what = "Notice to renew" if asked else "Notice against renewal"
        if doubt := e.attribute("doubt"):
            yield e, f"{what}: check the period ({doubt})"
            continue
        line = f"{what}: {notice_text(e)} before the end"
        if e.attribute("date_doubt"):
            line += " (check the date order first)"
        first = e.attribute("first_day_to_renew" if asked else "first_day")
        last = e.attribute("last_day_to_renew" if asked else "last_day")
        if isinstance(last, str) and not doubted:
            if isinstance(first, str):
                line += f", from {_notice_day(first)} through {_notice_day(last)}"
            else:
                line += f", so by {_notice_day(last)}"
            line += " (check how it is given)"
        yield e, line


def _notice_day(iso: str) -> str:
    day = date.fromisoformat(iso)
    return f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def _excerpt(e: Extraction[object]) -> str:
    """Return the words around what a line says, whole if the sentence is short."""
    text = e.text
    part = next((p for p in e.parts if p.role == "time"), None)
    if part is not None:
        start, end = part.start - e.start, part.end - e.start
    else:
        about = _ABOUT_TERM.search(text)
        start, end = about.span() if about else (0, 0)
    if len(text) > _QUOTE:
        first = max(0, min(start - (_QUOTE - (end - start)) // 2, len(text) - _QUOTE))
        last = max(end, first + _QUOTE)
        before, after = first > 0, last < len(text)
        text = text[first:last]
        if before:
            text = "…" + text.partition(" ")[2]
        if after:
            text = text.rpartition(" ")[0] + "…"
    return _flat(text)


class _Sides:
    """Tells whom a rule for one side names, from the duty that stands in the same words."""

    def __init__(self, norms: Iterable[Extraction[object]], text: str) -> None:
        self._norms = sorted(norms, key=lambda e: e.start)
        self._starts = [e.start for e in self._norms]
        self._text = text

    def named(
        self, e: Extraction[object], *kinds: str, about: re.Pattern[str] | None = None
    ) -> tuple[str, str] | None:
        """Return the kind of the duty and the words for its side.

        ``about`` is what the duty must speak of, for a kind that does not mark its act.
        """
        what = next((p for p in e.parts if p.role in ("action", "losses")), None)
        first, last = (bisect_left(self._starts, at) for at in (e.start, e.end))
        for norm in self._norms[first:last]:
            act = next((p for p in norm.parts if p.role == "action"), None)
            who = next((p for p in norm.parts if p.role == "actor"), None)
            if norm.kind not in kinds or act is None or who is None:
                continue
            if what and not (act.start < what.end and what.start < act.end):
                continue
            if about and not about.match(self._text, act.start):
                continue
            name = _flat(self._text[who.start : who.end])
            if len(name) <= _NAME and not _NO_NAME.match(name):
                return norm.kind, _plain(name)
        return None


def _plain(name: str) -> str:
    """Return the words for a side as they read inside a sentence."""
    if pair := re.match(r"(?i)(?:neither (.+) nor|either (.+) or) (.+)", name):
        return f"{pair[1] or pair[2]} {'and' if pair[1] else 'or'} {pair[3]}"
    return re.sub(r"^(?:The|THE)\b", "the", name)


type _Ruled = Callable[[ExtractionResult, _Sides], _Written]


def _one(e: Extraction[object]) -> bool:
    return getattr(e.value, "scope", None) == "one"


def _ending(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("contract.termination"):
        notice = getattr(e.value, "notice", None)
        whom = "any side"
        if _one(e):
            found = sides.named(e, "permission", about=_ENDS)
            whom = found[1] if found else "one side"
        line = f"Ending it without a reason: {whom} may"
        yield e, line + (f", with {_long(notice)} of notice" if notice is not None else "")


def _transfer(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("contract.assignment"):
        rule = {"consent": "only with consent", "free": "allowed", "barred": "not allowed"}.get(
            getattr(e.value, "rule", ""), e.text
        )
        found = sides.named(e, "prohibition", "permission")
        whom = "for every side"
        # "Neither the Company nor the Consultant" binds both, and there may be more sides
        if _one(e) or (found and " and " in found[1]):
            whom = f"for {found[1]}" if found else "in a rule for one side"
        line = f"Passing it on: {rule}, {whom}"
        change = {
            "allowed": "a sale of the business is an exception",
            "counts": "a change of control counts too",
        }.get(getattr(e.value, "change_of_control", None) or "")
        yield e, f"{line} ({change})" if change else line


def _only(result: ExtractionResult, _: _Sides) -> _Written:
    for e in result.of_kind("contract.exclusivity"):
        what = {
            "rights": "somebody gets an exclusive right or role",
            "purchase": "something must come from one source",
            "others": "no dealing with anybody else",
        }.get(getattr(e.value, "form", ""), e.text)
        yield e, f"Exclusive: {what}"


def _bound(e: Extraction[object], sides: _Sides) -> str:
    """Say whom a ban binds, how long, and whether it outlives the contract."""
    whom = "every side"
    if _one(e):
        found = sides.named(e, "prohibition")
        whom = found[1] if found else "one side"
    line = f"binds {whom}"
    length = getattr(e.value, "length", None)
    if length is not None:
        line += f", for {_long(length)}"
    if getattr(e.value, "after_end", False):
        line += " after the end" if length is not None else ", also after the end"
    return line


def _rival(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("contract.non_compete"):
        yield e, f"Ban on competing: {_bound(e, sides)}"


def _audit(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("contract.audit"):
        covers = " and ".join(getattr(e.value, "covers", ())) or "not said what"
        whom = "for every side"
        if _one(e):
            found = sides.named(e, "permission", "obligation")
            whom = "for one side"
            if found:
                allows = found[0] == "obligation"
                whom = f"{found[1]} must allow it" if allows else f"for {found[1]}"
        line = f"Right to inspect: {covers}, {whom}"
        if (notice := getattr(e.value, "notice", None)) is not None:
            line += f", with {_long(notice)} of notice"
        if times := getattr(e.value, "per_year", None):
            line += ", once a year" if times == 1 else f", {times} times a year"
        yield e, line


def _lost(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("liability.exclusion"):
        losses = [str(loss).replace("_", " ") for loss in getattr(e.value, "losses", ())]
        whom = "for every side"
        if _one(e):
            found = sides.named(e, "exemption")
            whom = f"protects {found[1]}" if found else "protects one side"
        yield e, f"Losses that cannot be claimed: {', '.join(losses) or e.text} ({whom})"


def _insured(result: ExtractionResult, sides: _Sides) -> _Written:
    """Write one line for each side. Contracts spend many sentences on one policy."""
    groups: dict[str, list[Extraction[object]]] = {}
    for e in result.of_kind("contract.insurance"):
        whom = "for every side"
        if _one(e):
            found = sides.named(e, "obligation")
            whom = f"for {re.sub(r'^the ', '', found[1])}" if found else "for one side"
        groups.setdefault(whom, []).append(e)
    for whom, found_here in groups.items():
        covers = dict.fromkeys(c for e in found_here for c in getattr(e.value, "covers", ()))
        if not covers and whom == "for one side" and len(groups) > 1:
            continue
        first = next((e for e in found_here if getattr(e.value, "covers", ())), found_here[0])
        types = ", ".join(str(c).replace("_", " ") for c in covers) or "type not said"
        yield first, f"Insurance to hold: {types}, {whom}"


def _made(result: ExtractionResult, _: _Sides) -> _Written:
    for e in result.of_kind("contract.ip_ownership"):
        how = {
            "assigned": "handed over by this contract",
            "promised": "must be handed over later",
            "for_hire": "counts as work made for hire",
            "owned": "the contract says whose it is",
        }.get(getattr(e.value, "how", ""), e.text)
        yield e, f"Rights in what is made: {how}"


def _peace(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("contract.no_challenge"):
        what = {
            "contest": "not to dispute somebody's rights",
            "sue": "not to sue",
            "release": "claims are given up",
        }.get(getattr(e.value, "form", ""), e.text)
        whom = "every side"
        if _one(e):
            found = sides.named(e, "prohibition", "obligation")
            whom = found[1] if found else "one side"
        after = ", also after the end" if getattr(e.value, "after_end", False) else ""
        yield e, f"Claims and disputes: {what}, binds {whom}{after}"


def _first(result: ExtractionResult, _: _Sides) -> _Written:
    for e in result.of_kind("contract.first_refusal"):
        what = {
            "refusal": "a right of first refusal",
            "offer": "something must be offered to somebody first",
            "negotiation": "a right to negotiate first",
            "match": "a right to match another offer",
        }.get(getattr(e.value, "form", ""), e.text)
        length = getattr(e.value, "length", None)
        yield e, f"First in line: {what}" + (f" ({_long(length)})" if length is not None else "")


def _poach(result: ExtractionResult, sides: _Sides) -> _Written:
    for e in result.of_kind("contract.non_solicit"):
        what = " or ".join(getattr(e.value, "whom", ())) or "people"
        yield e, f"Ban on winning over {what}: {_bound(e, sides)}"


def _warranty(result: ExtractionResult, _: _Sides) -> _Written:
    for e in result.of_kind("contract.warranty_period"):
        yield e, f"Warranty lasts: {_long(e.value)}"


# contract.change_of_control is left out: too many of its finds say nothing on the contract.
_RULES: Final[tuple[_Ruled, ...]] = (
    _ending,
    _transfer,
    _only,
    _first,
    _rival,
    _poach,
    _peace,
    _made,
    _audit,
    _insured,
    _warranty,
    _lost,
)


def _long(value: object) -> str:
    return duration_text(value) if isinstance(value, DurationValue) else str(value)


def _to_check(
    result: ExtractionResult, clause: Callable[[int], str | None]
) -> Iterator[SummarySection]:
    """Yield the points of a review, and the drafting faults that it does not cover."""
    findings = _likely_first(result)
    title = "Worth checking"
    if found := _review(result):
        yield SummarySection(
            _CLOSER,
            tuple(
                SummaryLine(
                    _flat(f"{p.title} {p.why}"),
                    clause(p.quotes[0].start) if p.quotes else None,
                    p,
                )
                for p in found.points
            ),
            _more(len(found.doubtful)) + _REVIEW_NOTE,
        )
        told = {p.check for p in found} | {"missing_attachment"}
        findings = [
            e for e in findings if not (_is_likely(e) and getattr(e.value, "fault", None) in told)
        ]
        title = "Drafting that may be wrong"
    yield SummarySection(
        title, tuple(SummaryLine(_flat(_finding(e)), clause(e.start), e) for e in findings)
    )


def _more(doubtful: int) -> str:
    if not doubtful:
        return ""
    return f"{doubtful} more may be nothing: python -m lexnext.review shows them. "


def _review(result: ExtractionResult) -> Review | None:
    """Review a contract in English, if everything that a review reads was looked for."""
    settings = result.settings
    if settings is None or settings.min_confidence is not None:
        return None
    if (result.locale or "").split("-")[0] != "en":
        return None
    failed = {issue.extractor_id for issue in result.issues}
    ran = {name.split(".")[0] for name in settings.extractors if name not in failed}
    if not all(ran.intersection(names) for names in _REVIEW_NEEDS):
        return None
    from lexnext.review import review  # noqa: PLC0415  # it loads the contract graph

    return review(result)


def _likely_first(result: ExtractionResult) -> list[Extraction[object]]:
    return sorted(result.of_kind("finding"), key=lambda e: not _is_likely(e))


def _is_likely(e: Extraction[object]) -> bool:
    return getattr(e.value, "likely", True) is True


def _finding(e: Extraction[object]) -> str:
    return str(getattr(e.value, "message", None) or e.text)


__all__ = ["Summary", "SummaryLine", "SummarySection", "summarize"]
