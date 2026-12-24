"""A readable overview of one contract, made from what the extractors found.

It adds nothing of its own: every line stands for one extraction, or for one point of
the review, and keeps it.
"""

from __future__ import annotations

import textwrap
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Final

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
_WIDTH: Final = 300  # characters of one line in ``str(summary)``


@dataclass(frozen=True, slots=True)
class SummaryLine:
    """One line of a summary, and what it stands for."""

    text: str
    clause: str | None
    """The number of the clause it stands in, such as "5.2"."""
    source: Extraction[object] | Point
    """An extraction, or a :class:`~lexnext.review.Point` under "Worth a closer look"."""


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
    for write in (_title, _law, _end, _renewal, _notice, *_RULES):
        for e, words in write(result):
            glance.setdefault(_flat(words), SummaryLine(_flat(words), clause(e.start), e))
    sections = [
        SummarySection(_GLANCE, tuple(glance.values())),
        SummarySection("Parties", lines(result.of_kind("party"), _party)),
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
        match getattr(e.value, "outcome", None):
            case "date" if until is not None:
                line = _day(until)
                if e.attribute("worked_out"):
                    start = getattr(e.value, "start", None)
                    line += f", counted as {_long(length)} from {_day(start)}"
                if doubt := e.attribute("doubt"):
                    line += f" ({doubt})"
            case "open":
                line = "runs until somebody ends it"
            case "length" if length is not None:
                line = f"after {_long(length)}, but the day it starts was not found"
            case "blank":
                line = "left blank"
            case _:
                line = textwrap.shorten(e.text, _LONG, placeholder="…")
        yield e, f"Ends: {line}"


def _renewal(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.renewal"):
        length = getattr(e.value, "length", None)
        how = {
            "automatic": "by itself, unless somebody stops it",
            "optional": "if a party chooses to",
            "agreed": "only if both sides agree",
            "none": "no",
        }.get(getattr(e.value, "how", ""), e.text)
        if length is not None:
            how += f", for {_long(length)}"
            how += " each time" if getattr(e.value, "repeats", False) else ""
        yield e, f"Renews: {how}"


def _notice(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.renewal_notice"):
        line = f"Notice against renewal: {_long(e.value)} before the end"
        if isinstance(last := e.attribute("last_day"), str):
            day = date.fromisoformat(last)
            line += f", so by {day.day} {_MONTHS[day.month - 1]} {day.year} (check how it is given)"
        yield e, line


def _ending(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.termination"):
        notice = getattr(e.value, "notice", None)
        line = f"Ending it without a reason: {_whose(e, 'any side may', 'one side may')}"
        yield e, line + (f", with {_long(notice)} of notice" if notice is not None else "")


def _transfer(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.assignment"):
        rule = {"consent": "only with consent", "free": "allowed", "barred": "not allowed"}.get(
            getattr(e.value, "rule", ""), e.text
        )
        line = f"Passing it on: {rule}, {_whose(e, 'for every side', 'in a rule for one side')}"
        change = {
            "allowed": "a sale of the business is an exception",
            "counts": "a change of control counts too",
        }.get(getattr(e.value, "change_of_control", None) or "")
        yield e, f"{line} ({change})" if change else line


def _only(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.exclusivity"):
        what = {
            "rights": "somebody gets an exclusive right or role",
            "purchase": "something must come from one source",
            "others": "no dealing with anybody else",
        }.get(getattr(e.value, "form", ""), e.text)
        yield e, f"Exclusive: {what}"


def _rival(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.non_compete"):
        line = f"Ban on competing: {_whose(e, 'binds every side', 'binds one side')}"
        length = getattr(e.value, "length", None)
        after = getattr(e.value, "after_end", False)
        if length is not None:
            line += f", for {_long(length)}"
        yield e, line + (" after the end" if length is not None else ", also after the end") * after


def _audit(result: ExtractionResult) -> _Written:
    for e in result.of_kind("contract.audit"):
        covers = " and ".join(getattr(e.value, "covers", ())) or "not said what"
        line = f"Right to inspect: {covers}, {_whose(e, 'for every side', 'for one side')}"
        if (notice := getattr(e.value, "notice", None)) is not None:
            line += f", with {_long(notice)} of notice"
        if times := getattr(e.value, "per_year", None):
            line += ", once a year" if times == 1 else f", {times} times a year"
        yield e, line


def _lost(result: ExtractionResult) -> _Written:
    for e in result.of_kind("liability.exclusion"):
        losses = [str(loss).replace("_", " ") for loss in getattr(e.value, "losses", ())]
        whom = _whose(e, "for every side", "protects one side")
        yield e, f"Losses that cannot be claimed: {', '.join(losses) or e.text} ({whom})"


_RULES: Final = (_ending, _transfer, _only, _rival, _audit, _lost)


def _whose(e: Extraction[object], both: str, one: str) -> str:
    return one if getattr(e.value, "scope", None) == "one" else both


def _long(value: object) -> str:
    if not isinstance(value, DurationValue):
        return str(value)
    count = f"{value.count.normalize():f}"
    unit = f"business {value.unit}" if value.business else value.unit
    return f"{count} {unit}{'' if value.count == 1 else 's'}"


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
