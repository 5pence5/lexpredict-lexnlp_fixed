# SPDX-License-Identifier: MIT
"""Shows a version as Markdown or as one web page without scripts."""

from __future__ import annotations

import datetime
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from html import escape

from .history import AppliedChange, ClauseVersion, History, OpenPoint, Version
from .marked import mark

_LONGEST = 600


def said_date(date: datetime.date | str | None) -> str:
    """Write a date as "1 May 2024"."""
    if date is None:
        return "unknown date"
    if isinstance(date, str):
        date = datetime.date.fromisoformat(date)
    return f"{date.day} {date:%B %Y}"


def title_of(version: Version) -> str:
    """Name a version by its date."""
    if version.date is None:
        return "Wording with every amendment"
    return f"Wording in force on {said_date(version.date)}"


def _short(text: str, limit: int = _LONGEST) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _place(item: AppliedChange | OpenPoint) -> str:
    parts = []
    if item.clause:
        numbered = re.match(r"[\d(IVXLC]", item.clause)
        parts.append(f"clause {item.clause}" if numbered else item.clause)
    if item.term:
        parts.append(f"“{item.term}”")
    return ", ".join(parts)


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


def summary(version: Version) -> str:
    """Say in one sentence how much was applied and how much was not."""
    found = [
        _count(len(version.changes), "change is", "changes are") + " in this wording",
        _count(len(version.unclear), "instruction needs", "instructions need") + " a person",
    ]
    if version.later:
        found.append(_count(len(version.later), "change takes", "changes take") + " effect later")
    return "; ".join(found) + "."


# ---------------------------------------------------------------------- Markdown


def _md(text: str) -> str:
    text = re.sub(r"([\\`*_<>\[\]|])", r"\\\1", text)
    text = re.sub(r"(?m)^([^\S\n]*)([#+-])", r"\1\\\2", text)
    text = re.sub(r"(?m)^([^\S\n]*\d+)([.)])(?=\s)", r"\1\\\2", text)
    return re.sub(r"(?m)^[^\S\n]{4,}", "   ", text)  # four spaces would make it code


def _md_points(points: Iterable[OpenPoint]) -> list[str]:
    out = []
    for p in points:
        place = _place(p)
        head = f"**{_md(p.amendment)}**" + (f", {_md(place)}" if place else "")
        out.append(f"- {head}: {_md(p.reason)}.\n  > {_md(_short(p.instruction.text))}")
    return out


def to_markdown(version: Version, *, text: bool = True) -> str:
    """Return the changes, what is unclear, and the wording itself unless ``text`` is false."""
    out = [f"# {title_of(version)}", _md(version.contract), summary(version)]
    out += [f"**Note:** {_md(w)}" for w in version.warnings]
    if version.unclear:
        out += ["## To settle by a person", "These instructions were not carried out."]
        out.append("\n".join(_md_points(version.unclear)))
    if version.changes:
        out.append("## Changes in this wording")
        rows = []
        for c in version.changes:
            place = _place(c)
            row = f"{c.number}. {c.action}" + (f", {_md(place)}" if place else "")
            row += f", by **{_md(c.amendment)}** from {said_date(c.effective)}"
            row += f"\n   > {_md(_short(c.instruction.text))}"
            rows.append(row + "".join(f"\n   - {_md(n)}." for n in c.notes))
        out.append("\n".join(rows))
    others = (
        ("Changes that take effect later", version.later),
        ("Terms that stand in an amendment only", version.beside),
        ("Changes to other documents", version.other_documents),
    )
    for heading, points in others:
        if points:
            out += [f"## {heading}", "\n".join(_md_points(points))]
    if text:
        out += ["## Wording", _wording(version)]
    return "\n\n".join(out) + "\n"


def _wording(version: Version) -> str:
    parts: list[str] = []
    pos = 0
    placed = sorted((p for p in version.unclear if p.at), key=lambda p: p.at or (0, 0))
    for p in placed:
        assert p.at is not None  # noqa: S101
        parts.append(_md(version.text[pos : p.at[0]]))
        parts.append(f"\n\n> **May not be current:** {_md(p.amendment)}. {_md(p.reason)}.\n\n")
        pos = max(pos, p.at[0])
    parts.append(_md(version.text[pos:]))
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def clause_to_markdown(label: str, versions: Sequence[ClauseVersion]) -> str:
    """Return the wording of one clause over time."""
    out = [f"# Clause {_md(label)} over time"]
    for v in versions:
        out.append(f"## {'From ' + said_date(v.since) if v.since else 'As signed'}")
        for c in v.changes:
            out.append(
                f"{c.action} by **{_md(c.amendment)}**:\n> {_md(_short(c.instruction.text))}"
            )
        for p in v.doubts:
            out.append(f"**May not be current:** {_md(p.amendment)}. {_md(p.reason)}.")
        out.append(_md(v.text) if v.text is not None else "There is no such clause.")
    return "\n\n".join(out) + "\n"


# -------------------------------------------------------------------------- HTML

_STYLE = """
:root{--ink:#1d2230;--soft:#5d6475;--line:#dcdfe6;--page:#fff;--card:#f6f7f9;--new:#d9f2e0;
--old:#fbe0de;--ask:#fff2cc;--edge:#c98a00;--link:#1f4fa3}
@media (prefers-color-scheme:dark){:root{--ink:#e7e9ee;--soft:#a3aabb;--line:#363c4a;
--page:#161920;--card:#1f232c;--new:#1d4a2e;--old:#5a2826;--ask:#453709;--edge:#e0ad3a;
--link:#8fb4ff}}
*{box-sizing:border-box}
body{margin:0 auto;padding:1.5rem 1rem 4rem;max-width:58rem;background:var(--page);
color:var(--ink);font:16px/1.55 system-ui,sans-serif}
h1{font-size:1.6rem;margin:0 0 .3rem}h2{font-size:1.15rem;margin:2rem 0 .6rem}
a{color:var(--link)}.soft{color:var(--soft)}
.note,.point{border-left:4px solid var(--edge);background:var(--ask);padding:.6rem .8rem;
margin:.5rem 0;border-radius:0 .3rem .3rem 0}
ol,ul{padding:0;list-style:none;margin:0}
.change{border:1px solid var(--line);background:var(--card);border-radius:.4rem;
padding:.6rem .8rem;margin:.5rem 0}
blockquote{margin:.4rem 0;color:var(--soft);overflow-wrap:anywhere}
summary{cursor:pointer}
table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:.35rem .6rem .35rem 0;border-bottom:1px solid var(--line);
vertical-align:top}
.text{white-space:pre-wrap;overflow-wrap:anywhere;font-family:Georgia,serif;
border-top:1px solid var(--line);padding-top:1rem}
.text .point{display:block;white-space:normal;font:14px/1.45 system-ui,sans-serif}
ins{background:var(--new);text-decoration:none}
del{background:var(--old);display:none}
#removed:checked~.text del{display:inline}
ins a,del a{font:11px system-ui,sans-serif;vertical-align:super;text-decoration:none}
:target{outline:2px solid var(--link);outline-offset:2px}
"""


def _html_point(p: OpenPoint, *, link: bool) -> str:
    place = _place(p)
    head = f"<b>{escape(p.amendment)}</b>" + (f", {escape(place)}" if place else "")
    go = f' <a href="#p{p.number}">Show the clause</a>' if link and p.at else ""
    return (
        f'<li class="{"point" if p.group == "unclear" else "change"}" id="q{p.number}">{head}: '
        f"{escape(p.reason)}.{go}<blockquote>{escape(_short(p.instruction.text))}</blockquote></li>"
    )


def _html_change(c: AppliedChange) -> str:
    place = _place(c)
    shown = c.at is not None
    go = f' <a href="#t{c.number}">Show in the text</a>' if shown else ""
    notes = "".join(f"<div>{escape(n)}.</div>" for n in c.notes)
    gone = "" if shown or not c.after else "<div>A later change replaced these words.</div>"
    return (
        f'<li class="change" id="c{c.number}"><b>{c.number}. {escape(c.action)}</b>'
        f"{', ' + escape(place) if place else ''}<br>"
        f'<span class="soft">{escape(c.amendment)}, from {said_date(c.effective)}</span>{go}'
        f"<blockquote>{escape(_short(c.instruction.text))}</blockquote>{notes}{gone}</li>"
    )


def _html_text(version: Version) -> str:
    out: list[str] = []
    seen: set[int] = set()
    last = 0
    for run, points in mark(version).runs:
        out += [
            f'<span class="point" id="p{p.number}">May not be current. '
            f'<a href="#q{p.number}">{escape(p.amendment)}</a>: {escape(p.reason)}.</span>'
            for p in points
        ]
        if run.change is None:
            out.append(escape(run.text))
            continue
        number = run.change.number
        name = f' id="t{number}"' if run.kind == "added" and number not in seen else ""
        if run.kind == "added":
            seen.add(number)
        tag = "ins" if run.kind == "added" else "del"
        tip = f"{run.change.amendment}, from {said_date(run.change.effective)}"
        out.append(
            f'<{tag}{name} title="{escape(tip)}">{escape(run.text)}'
            + (f'<a href="#c{number}">{number}</a>' if number != last and tag == "ins" else "")
            + f"</{tag}>"
        )
        last = number if tag == "ins" else last
    return "".join(out)


def _timeline(history: History, version: Version) -> str:
    applied = Counter(c.amendment for c in version.changes)
    asked = Counter(p.amendment for p in version.unclear)
    later = Counter(p.amendment for p in version.later)
    rows = []
    for facts, a in history.pairs:
        name, date = facts.doc, a.effective_date or facts.date
        done = f"{applied[name]} applied"
        done += f", {asked[name]} to settle" if asked[name] else ""
        done += f", {later[name]} later" if later[name] else ""
        rows.append(
            f"<tr><td>{said_date(date)}</td><td>{escape(name)}</td><td>{escape(done)}</td></tr>"
        )
    head = "<tr><th>Takes effect</th><th>Amendment</th><th>Changes</th></tr>"
    return f"<table>{head}{''.join(dict.fromkeys(rows))}</table>" if rows else ""


def to_html(version: Version, history: History | None = None) -> str:
    """Return one page: what to settle, every change, and the wording with changes marked."""
    title = title_of(version)
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{escape(title)}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{escape(title)}</h1>",
        f'<p class="soft">{escape(version.contract)}. {escape(summary(version))}</p>',
        *(f'<p class="note">{escape(w)}</p>' for w in version.warnings),
    ]
    out.append('<p><a href="#text">Wording</a> · <a href="#changes">Changes</a></p>')
    if history is not None:
        out.append(_timeline(history, version))
    if version.unclear:
        out += [
            f"<h2>To settle by a person ({len(version.unclear)})</h2>",
            '<p class="soft">These instructions were not carried out. The clauses they may touch '
            "are marked in the text.</p><ul>",
            *(_html_point(p, link=True) for p in version.unclear),
            "</ul>",
        ]
    groups = (
        ("Changes that take effect later", version.later),
        ("Terms that stand in an amendment only", version.beside),
        ("Changes to other documents", version.other_documents),
    )
    out += [
        '<h2 id="text">Wording</h2>',
        '<input type="checkbox" id="removed"> <label for="removed">Show removed words</label>',
        f'<div class="text">{_html_text(version)}</div>',
    ]
    if version.changes:
        out += [
            f'<h2 id="changes">Changes in this wording ({len(version.changes)})</h2><ol>',
            *map(_html_change, version.changes),
            "</ol>",
        ]
    for heading, points in groups:
        if points:
            out += [
                f"<details><summary><b>{heading} ({len(points)})</b></summary><ul>",
                *(_html_point(p, link=False) for p in points),
                "</ul></details>",
            ]
    out.append("</body></html>")
    return "\n".join(out) + "\n"
