"""A readable overview of one contract, made from what the extractors found.

It adds nothing of its own: every line stands for one extraction, which it keeps.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Final

from lexnext.core.model import Extraction
from lexnext.core.result import ExtractionResult
from lexnext.structure.outline import is_one_of, outline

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
    ("Need not, or not liable", "exemption"),
)
_LAWS: Final = ("citation.legislation", "citation.case", "citation.rule", "citation.treaty")
_LONG: Final = 160  # characters of a duty that is still shown whole
_WIDTH: Final = 300  # characters of one line in ``str(summary)``


@dataclass(frozen=True, slots=True)
class SummaryLine:
    """One line of a summary, and the extraction that it stands for."""

    text: str
    clause: str | None
    """The number of the clause it stands in, such as "5.2"."""
    source: Extraction[object]


@dataclass(frozen=True, slots=True)
class SummarySection:
    """Lines on one subject, in the order of the contract."""

    title: str
    lines: tuple[SummaryLine, ...]


@dataclass(frozen=True, slots=True)
class Summary:
    """What :func:`summarize` returns. ``print(summary)`` shows it."""

    sections: tuple[SummarySection, ...]
    """Only subjects on which something was found."""

    def section(self, title: str) -> SummarySection | None:
        """Return the section with this title, if anything was found for it."""
        return next((s for s in self.sections if s.title == title), None)

    def to_text(self, *, limit: int | None = 10, width: int = _WIDTH) -> str:
        """Write the summary as plain text.

        Args:
            limit: The most lines for each section. ``None`` shows all.
            width: Longer lines are cut to this many characters.

        """
        if not self.sections:
            return "Nothing was found. That does not mean that the contract is empty of it."
        return "\n\n".join("\n".join(_written(s, limit, width)) for s in self.sections)

    def __str__(self) -> str:
        return self.to_text()


def _written(section: SummarySection, limit: int | None, width: int) -> Iterator[str]:
    yield section.title
    shown = section.lines if limit is None else section.lines[:limit]
    margin = max(len(line.clause or "") for line in shown)
    for line in shown:
        start = f"  {line.clause or '':<{margin}}  " if margin else "  "
        room = max(20, width - len(start))
        text = line.text if len(line.text) <= room else line.text[: room - 1].rstrip() + "…"
        yield start + text
    if more := len(section.lines) - len(shown):
        yield f"  … and {more} more"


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
        return _norm(e, text)

    limits = result.of_kind("deadline")
    laws = _once(e for kind in _LAWS for e in result.of_kind(kind))
    norms = [e for _, kind in _DUTIES for e in result.of_kind(kind)]
    sections = [
        SummarySection("Parties", lines(result.of_kind("party"), _party)),
        SummarySection("Dates", lines(_dates(result), _date)),
        SummarySection("Money", lines(_money(result), _amount)),
        SummarySection("Time limits", lines(limits, lambda e: _time_limit(e, norms, norm))),
        *(
            SummarySection(
                title, lines(sorted(result.of_kind(kind), key=_norm_place), norm, _norm_place)
            )
            for title, kind in _DUTIES
        ),
        SummarySection("Laws and cases named", lines(laws, _words)),
        SummarySection("Worth checking", lines(_likely_first(result), _finding)),
    ]
    return Summary(tuple(s for s in sections if s.lines))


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


def _norm(e: Extraction[object], text: str) -> str:
    """Return a short duty whole, and of a long one who it binds and the act.

    The whole span of a list holds the other items too. What stands between the
    two is left out with any "not" in it, so the line needs the section's title.
    """
    if len(e.text) <= _LONG:
        return e.text
    who, act = (
        next((text[p.start : p.end] for p in e.parts if p.role == role), None)
        for role in ("actor", "action")
    )
    if act is None:
        return e.text
    return f"{who}: {act}" if who else act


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
    return f"{e.text}: {what}" if what else e.text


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


def _likely_first(result: ExtractionResult) -> list[Extraction[object]]:
    return sorted(
        result.of_kind("finding"), key=lambda e: getattr(e.value, "likely", True) is not True
    )


def _finding(e: Extraction[object]) -> str:
    return str(getattr(e.value, "message", None) or e.text)


__all__ = ["Summary", "SummaryLine", "SummarySection", "summarize"]
