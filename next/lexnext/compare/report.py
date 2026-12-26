"""Writes a comparison as Markdown or as one self-contained web page."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from html import escape

from lexnext import Span
from lexnext.compare.model import Change, ClauseMatch, ClauseRef, Comparison
from lexnext.core.document import Intervals
from lexnext.markdown import plain

_TITLES = {
    "amount": "Money",
    "unit": "Unit of value",
    "percent": "Percentage",
    "number": "Number",
    "duration": "Time period",
    "date": "Date",
    "modality": "Duty or right",
    "strike": "Strikethrough",
    "party": "Who",
    "identifier": "Address, position or reference number",
    "scope": "Scope",
    "condition": "Condition",
    "exception": "Exception",
    "standard": "Standard",
    "law": "Law or forum",
    "reference": "Cross-reference",
    "definition": "Definition",
    "clause_added": "Clause added",
    "clause_removed": "Clause removed",
    "obligation_added": "Sentence added",
    "obligation_removed": "Sentence removed",
    "other": "Other wording",
    "renumbered": "Renumbered",
    "moved": "Moved",
    "renamed": "Renamed term",
    "filled_blank": "Blank filled in",
    "heading": "Heading",
    "wording": "Same meaning",
    "reference_updated": "Reference kept in step",
}


def title(kind: str) -> str:
    """Return the reader's name for a kind of change."""
    return _TITLES.get(kind, kind.replace("_", " ").capitalize())


def _where(change: Change) -> str:
    old = change.old_clause.name if change.old_clause else None
    new = change.new_clause.name if change.new_clause else None
    if old and new and old != new:
        return f"{old} → {new}"
    return new or old or "Whole document"


def _effect(change: Change) -> str:
    """Say who is better or worse off, or nothing."""
    return ", ".join(f"{effect} for {name}" for name, effect in change.effects)


def _said(change: Change) -> str:
    effect = _effect(change)
    if change.in_practice:
        effect = effect and f" ({effect[0].upper()}{effect[1:]}.)"
        return f"{change.in_practice.rstrip('.')}.{effect} {change.summary}"
    return f"{change.summary} ({effect[0].upper()}{effect[1:]}.)" if effect else change.summary


type _Group = tuple[Change, ...]


def _parts(groups: Iterable[_Group]) -> tuple[list[_Group], list[_Group], list[_Group]]:
    """Split groups into what a rule explains, what is to be checked and what is set aside."""
    known: list[_Group] = []
    check: list[_Group] = []
    aside: list[_Group] = []
    for group in groups:
        first = group[0]
        (aside if first.set_aside else known if first.explained else check).append(group)
    return known, check, aside


def _places(group: _Group) -> str:
    """Name every clause of a group, and how many places there are if more than one."""
    names = ", ".join(dict.fromkeys(_where(c) for c in group))
    return f"{len(group)} places: {names}" if len(group) > 1 else names


def _summed(group: _Group) -> str:
    """Say what a group does. A model's sentence is about one place, so say which."""
    first = group[0]
    if len(group) == 1 or not first.in_practice:
        return _said(first)
    return f"In {_where(first)}: {_said(first)}"


def to_markdown(comparison: Comparison, party: str | None = None) -> str:
    """Return a short report: what changed, then what only looks different.

    What matters most comes first, seen from ``party`` if one is named.
    """
    groups = comparison.grouped(party)
    lines = ["# What changed", ""]
    if not comparison.substantive:
        lines += ["No change of substance was found.", ""]
    known, check, aside = _parts(groups)
    lines += [f"- **{plain(_places(g))}** · {title(g[0].kind)}. {plain(_summed(g))}" for g in known]
    if check:
        lines += ["", "## Different wording to check", ""]
        lines.append("No rule could tell whether these alter the meaning.")
        lines.append("")
        lines += [f"- **{plain(_places(g))}** · {plain(_summed(g))}" for g in check]
    if aside:
        lines += ["", "## Probably only wording", ""]
        lines += [_ASIDE, ""]
        lines += [f"- **{plain(_places(g))}** · {plain(_summed(g))}" for g in aside]
    if comparison.impacts:
        lines += ["", "## Definitions that reach other clauses", ""]
        for impact in comparison.impacts:
            names = ", ".join(dict.fromkeys(ref.name for ref in impact.clauses))
            lines.append(f"- **{plain(impact.term)}** is used in {plain(names)}.")
    if comparison.neutral:
        lines += ["", "## Different wording, same meaning", ""]
        counts: dict[str, int] = {}
        for change in comparison.neutral:
            counts[change.kind] = counts.get(change.kind, 0) + 1
        lines += [f"- {title(kind)}: {count}" for kind, count in sorted(counts.items())]
    return "\n".join(lines) + "\n"


_MANY = 5
_ASIDE = "A language model takes these for mere wording. It can be wrong."
_STYLE = """
:root{--ink:#1d2126;--soft:#5d6570;--line:#dfe2e6;--page:#fff;--band:#f5f6f8;
--gone:#fbdcd8;--came:#d3eedb;--calm:#e8ebf0;--link:#1f4e9c}
@media(prefers-color-scheme:dark){:root{--ink:#e7e9ec;--soft:#a2aab5;--line:#363c45;
--page:#16191d;--band:#1f2329;--gone:#5b2a26;--came:#1f4a30;--calm:#30363f;--link:#9dbdf5}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:1180px;padding:32px 20px 80px;background:var(--page);
color:var(--ink);font:16px/1.55 system-ui,sans-serif}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 12px}
p{margin:0 0 12px}.soft{color:var(--soft)}a{color:var(--link)}
ol.changes{list-style:none;padding:0;margin:0}
ol.changes li{padding:12px 0;border-top:1px solid var(--line)}
.kind{font-weight:600}.where{color:var(--soft);font-size:14px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:20px;padding:12px 0;
border-top:1px solid var(--line)}
.cell{min-width:0;white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.6 Georgia,serif}
.empty{color:var(--soft);font-family:system-ui,sans-serif;font-size:14px}
.note{grid-column:1/-1;color:var(--soft);font-size:14px}
mark{color:inherit;border-radius:2px;padding:0 1px}
.gone{background:var(--gone)}.came{background:var(--came)}.calm{background:var(--calm)}
.head{position:sticky;top:0;background:var(--page);font-weight:600;z-index:1}
summary{cursor:pointer}
@media(max-width:700px){.row{grid-template-columns:1fr;gap:8px}.head{display:none}}
"""


@dataclass(frozen=True, slots=True)
class _Mark:
    span: Span
    style: str
    tip: str
    strike: str | None


type _Column = dict[ClauseRef, list[_Mark]]


def _column(comparison: Comparison, old: bool, links: dict[int, int]) -> _Column:
    """Find the rows to mark and link to in one pass over the changes."""
    rows: dict[ClauseRef, int] = {}
    for number, match in enumerate(comparison.matches):
        for ref in match.old if old else match.new:
            rows.setdefault(ref, number)
    clauses = Intervals(rows)
    marks: _Column = defaultdict(list)
    for change in comparison.changes:
        span = change.old if old else change.new
        if not span:
            continue
        style = ("gone" if old else "came") if change.substantive else "calm"
        value = change.old_value if old else change.new_value
        mark = _Mark(span, style, change.summary, value if change.kind == "strike" else None)
        for ref in clauses.overlapping(span.start, span.end):
            if ref.start <= span.start:
                # The first row with the start of either passage wins, even after a move.
                row = rows[ref]
                links[id(change)] = min(row, links.get(id(change), row))
            if change.substantive or change.kind not in {"moved", "renamed"}:
                marks[ref].append(mark)
    return marks


def _visible(marks: Sequence[_Mark]) -> Iterator[_Mark]:
    """Leave room for a change in strike even inside another mark, such as a synonym."""
    priority = [m.span for m in marks if m.strike]
    if not priority:
        yield from marks
        return
    strikes = Intervals(priority)
    for mark in marks:
        if mark.strike:
            yield mark
            continue
        start, end = mark.span.start, mark.span.end
        for other in strikes.overlapping(start, end):
            if start < other.start:
                yield replace(mark, span=Span(start, other.start))
            start = max(start, other.end)
        if start < end:
            yield replace(mark, span=Span(start, end))


def _marked(text: str, ref: ClauseRef, marks: Sequence[_Mark]) -> str:
    """Return the clause's text with its changes marked."""
    parts: list[str] = []
    position = ref.start
    for mark in sorted(_visible(marks), key=lambda m: (m.span.start, -m.span.end)):
        start, end = max(mark.span.start, position), min(mark.span.end, ref.end)
        if start >= end:
            continue
        parts.append(escape(text[position:start]))
        words = escape(text[start:end])
        if mark.strike == "struck":
            words = f"<s>{words}</s>"
        parts.append(f'<mark class="{mark.style}" title="{escape(mark.tip)}">{words}</mark>')
        position = end
    parts.append(escape(text[position : ref.end]))
    return "".join(parts)


def _row(
    comparison: Comparison, match: ClauseMatch, number: int, before: _Column, after: _Column
) -> str:
    def cell(refs: tuple[ClauseRef, ...], old: bool) -> str:
        if not refs:
            return f'<div class="cell empty">Not in the {"old" if old else "new"} version</div>'
        text = comparison.old_text if old else comparison.new_text
        column = before if old else after
        blocks = [_marked(text, ref, column.get(ref, ())) for ref in refs]
        return f'<div class="cell">{"<br><br>".join(blocks)}</div>'

    notes = []
    if match.moved:
        notes.append("Moved")
    if match.renumbered and match.old and match.new:
        notes.append(f"{match.old[0].label or 'No number'} → {match.new[0].label or 'no number'}")
    if len(match.new) > 1:
        notes.append("Split")
    if len(match.old) > 1:
        notes.append("Merged")
    note = f'<div class="note">{escape(" · ".join(notes))}</div>' if notes else ""
    return (
        f'<div class="row" id="c{number}">{note}{cell(match.old, True)}'
        f"{cell(match.new, False)}</div>"
    )


def _folded(changes: Sequence[Change], item: Callable[[Change], str]) -> list[str]:
    """List changes by kind, and hide long lists of one kind behind their number."""
    kinds: dict[str, list[Change]] = {}
    for change in changes:
        kinds.setdefault(change.kind, []).append(change)
    parts = []
    for kind, found in sorted(kinds.items(), key=lambda k: len(k[1])):
        inside = ['<ol class="changes">', *map(item, found), "</ol>"]
        if len(found) > _MANY:
            name = f"{escape(title(kind))} ({len(found)})"
            inside = [f"<details><summary>{name}</summary>", *inside, "</details>"]
        parts += inside
    return parts


def to_html(
    comparison: Comparison, title_text: str = "Contract comparison", party: str | None = None
) -> str:
    """Return a web page with the changes listed, most important first, and both versions."""
    links: dict[int, int] = {}
    before = _column(comparison, True, links)
    after = _column(comparison, False, links)
    rows = [_row(comparison, m, n, before, after) for n, m in enumerate(comparison.matches)]

    def link(change: Change) -> str:
        row = links.get(id(change))
        return f"#c{row}" if row is not None else "#text"

    def item(change: Change) -> str:
        return (
            f'<li><span class="kind">{escape(title(change.kind))}.</span> '
            f"{escape(_said(change))}<br>"
            f'<a class="where" href="{link(change)}">{escape(_where(change))}</a></li>'
        )

    def listed(group: _Group) -> str:
        if len(group) == 1:
            return item(group[0])
        links = ", ".join(
            f'<a class="where" href="{link(c)}">{escape(_where(c))}</a>' for c in group
        )
        return (
            f'<li><span class="kind">{escape(title(group[0].kind))}.</span> '
            f'{escape(_summed(group))}<br><details><summary class="where">'
            f"{len(group)} places</summary>{links}</details></li>"
        )

    real, check, aside = _parts(comparison.grouped(party))
    calm = comparison.neutral
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{escape(title_text)}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{escape(title_text)}</h1>",
        f'<p class="soft">{len(real)} changes of substance, {len(check)} passages to check, '
        + (f"{len(aside)} that are probably only wording, " if aside else "")
        + f"{len(calm)} differences that keep the meaning.</p>",
        '<ol class="changes">',
        *map(listed, real),
        "</ol>",
    ]
    if check:
        parts += [
            "<h2>Different wording to check</h2>",
            '<p class="soft">No rule could tell whether these alter the meaning.</p>',
            '<ol class="changes">',
            *map(listed, check),
            "</ol>",
        ]
    if aside:
        parts += [
            f"<details><summary><h2 style='display:inline'>Probably only wording ({len(aside)})"
            "</h2></summary>",
            f'<p class="soft">{_ASIDE}</p>',
            '<ol class="changes">',
            *map(listed, aside),
            "</ol></details>",
        ]
    if comparison.impacts:
        parts.append("<h2>Definitions that reach other clauses</h2>")
        for impact in comparison.impacts:
            names = ", ".join(dict.fromkeys(ref.name for ref in impact.clauses))
            parts.append(f"<p><b>{escape(impact.term)}</b> is used in {escape(names)}.</p>")
    if calm:
        parts += [
            f"<details><summary><h2 style='display:inline'>Same meaning ({len(calm)})</h2>"
            "</summary>",
            *_folded(calm, item),
            "</details>",
        ]
    parts += [
        '<h2 id="text">Both versions</h2>',
        '<div class="row head"><div>Old</div><div>New</div></div>',
        *rows,
        "</body></html>",
    ]
    return "\n".join(parts)
