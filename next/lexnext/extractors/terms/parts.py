# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""References to parts of a contract that have a name and no number.

"Table 2", "the attached Terms and Conditions" and "the section headed
“Payment”" point at a title in the text. Such a title becomes a clause only
when something points at it, so a contract without such references keeps
exactly the clauses that it had.
"""

from __future__ import annotations

import bisect
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .model import Clause, Range, Reference
from .outline import Outline

_LINE = re.compile(r"[^\n]+")
_LEAD = re.compile(r"[\W\d_]*")
_WORD = re.compile(r"[^\W_]+|&")
_CAPTION = re.compile(
    r"[ \t|*]*(?P<kind>Table|Figure|Box|Note|Form)[ \xa0]"
    r"(?P<id>\d{1,2}[A-Za-z]?|[A-H])(?!\w|[.\-]\d)"
    r"(?=[ \xa0]*(?:$|[:.–—|-]|[A-Z(]))",
    re.IGNORECASE,
)
_CITED = re.compile(
    r"\b(?P<kind>Table|Figure|Box|Note|Form)s?[ \n\xa0]"
    r"(?P<id>\d{1,2}[A-Za-z]?|[A-H])(?!\w|[.\-/]\w)",
    re.IGNORECASE,
)
_QUOTE = "\"“”'‘’"
_PART = r"(?:sections?|clauses?|parts?|headings?|paragraphs?|provisions?|details|tables?|boxes|box)"
_HEADED = re.compile(
    rf"\b{_PART}\s{{1,3}}(?:(?:above|below)\s)?(?:which\s(?:is|are)\s)?"
    rf"(?:entitled|headed|titled|called|under\sthe\sheading)\s{{1,3}}",
    re.IGNORECASE,
)
_QUOTED = re.compile(rf"[“\"‘'](?P<name>[^{_QUOTE}\n]{{3,80}})[”\"’']")
_AFTER = re.compile(rf"\s{{1,3}}(?:{_PART}|above|below)\b", re.IGNORECASE)
_AND = re.compile(r"\s*(?:,|and|or|&|,\s*and)\s*(?=[“\"‘'])")
_BEFORE = re.compile(
    r"\b(?:the|your|this|attached|annexed|enclosed|see|in|under|with)\s+$",
    re.IGNORECASE,
)
_ELSEWHERE = re.compile(
    r"\s{1,3}(?:of|to|in|under|for)\s{1,3}(?:the|that|such|an?|its|their|[A-Z])\b"
    r"(?!\s+(?:attached|present)\b)"
)
# The last words of titles that name a part of a contract.
_NAMES = re.compile(
    r"(?:\b(?:details|conditions|terms|terms\s+of\s+reference|specifications?|schedule|"
    r"statement\s+of\s+work|definitions|particulars|instructions|glossary|order\s+form|"
    r"summary|table|notes|schedule|annex|appendix))$",
    re.IGNORECASE,
)
_ALONE = frozenset(
    [
        "details",
        "specification",
        "definitions",
        "particulars",
        "glossary",
        "schedule",
        "annex",
        "appendix",
    ]
)
# "as set out in Payment Plan": any title of two words or more counts after such words.
_SET_OUT = re.compile(
    r"\b(?:described|set\s(?:out|forth)|specified|listed|referred\sto|outlined|contained"
    r"|stated|detailed|shown)\s+(?:in|under|on)\s+(?:the\s+)?$|\b[Ss]ee\s+(?:the\s+)?$"
)
# Titles that name the whole of a contract, or of another one.
_WHOLE = re.compile(
    r"\b(?:agreement|contract|deed|lease|licen[cs]e|indenture|plan|letter|bond|mortgage"
    r"|guarantee|guaranty|certificate|treaty|convention|act|protocol|understanding)$"
)
_MORE = re.compile(r"[ \xa0]{1,2}[A-Z][a-z]|\w|\(")
# A line that breaks off, and a defined word on a line of its own.
_UNFINISHED = re.compile(r"^(?:and|or|the|of|to|a|an|in|for|by|with)$|’$|'$", re.IGNORECASE)
_DEFINED = re.compile(r"[\s:|”\"’']*(?:means\b|has\sthe\smeaning|shall\smean)", re.IGNORECASE)
_LISTED = re.compile(r"\s*(?:schedule|exhibit|annex|appendix)\s+[\dA-Z][\w.()-]*\s", re.IGNORECASE)
_LABEL = re.compile(
    r"[ \t]*(?:section|article|clause)?[ \t\xa0]*[\d.]+[ \t\xa0]*(?:the\s+)?$", re.IGNORECASE
)
_WORK = "statement of work"
_ATTACHED = re.compile(
    r"\b(?:(?:attached|annexed|enclosed)\s+(?P<a>terms\s+(?:and|&)\s+conditions)"
    r"|(?P<b>terms\s+(?:and|&)\s+conditions)\s+(?:attached|annexed|enclosed|below|overleaf))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _Title:
    start: int
    end: int
    name: str


def _lower(word: str) -> str:
    return "and" if word == "&" else word.lower()


def _key(text: str) -> str:
    return " ".join(_lower(m[0]) for m in _WORD.finditer(text))


def _titles(text: str) -> Iterator[_Title]:
    """Short lines that stand alone and do not end as a sentence does."""
    for m in _LINE.finditer(text):
        line = m[0].rstrip()
        if len(line) > 110 or line[-1:] in {".", ";", ","} or "|" in line or not line.strip():
            continue
        start = m.start() + _LEAD.match(line).end()  # type: ignore[union-attr]
        name = text[start : m.start() + len(line)].rstrip(": \xa0")
        words = name.split()
        if words[-1:] and _UNFINISHED.search(words[-1]):
            continue
        if _DEFINED.match(text, start + len(name)):
            continue
        if words and len(words) <= 12 and name[0].isupper():
            yield _Title(start, start + len(name), name)


_OPENS_NUMBERED = re.compile(r"[ \t\xa0:.]*+\n\s*+(?:\d{1,3}[.)]|\(\d{1,3}\))[ \t\xa0]")


class _Parts:
    """The titles of one text, and the clauses made for those that are cited."""

    def __init__(self, text: str, outline: Outline, terms: Iterable[str]) -> None:
        self.terms = {_key(t) for t in terms}
        self.text = text
        self.outline = outline
        self.titles = list(_titles(text))
        self.starts = [t.start for t in self.titles]
        self.by_name: dict[str, list[_Title]] = {}
        for t in self.titles:
            if not _LISTED.match(text, t.end):  # a list of schedules, not a schedule
                self.by_name.setdefault(_key(t.name), []).append(t)
        for titles in self.by_name.values():
            titles.sort(key=self._room, reverse=True)
        self.styles = {
            upper: [t.start for t in self.titles if t.name.isupper() == upper]
            for upper in (False, True)
        }
        self.boxes = sorted(c.start for c in outline.clauses if c.kind == "attachment")
        self.captions: dict[str, Range] = {}
        for m in _LINE.finditer(text):
            if c := _CAPTION.match(m[0]):
                key = f"{c['kind']} {c['id']}".lower()
                at = m.start() + c.start("kind"), m.start() + c.end("id")
                self.captions.setdefault(key, at)
        # The titles at the top name the whole document.
        self.top: set[int] = set()
        for i, t in enumerate(self.titles[:4]):
            run = i == 0 or not text[self.titles[i - 1].end : t.start].strip(' \n\t\xa0:"“”*#()')
            if (run and len(self.top) == i) or _key(t.name) in _key(self.titles[0].name):
                self.top.add(t.start)
        self.made: dict[int, Clause] = {}
        self.known = {c.start: c for c in reversed(outline.clauses)}
        self.headed = {c.heading[0]: c for c in outline.clauses if c.heading}

    def clause(self, start: int, end: int) -> Clause:
        """Return the clause that this title opens, made now if the outline has none."""
        line = self.text.rfind("\n", 0, start) + 1
        found = self.headed.get(start) or self.known.get(start) or self.known.get(line)
        here = self.outline.at(start)
        if found is None and here is not None:
            between = self.text[here.label_end : start]
            if here.start <= start and len(between) < 6 and not _WORD.search(between):
                found = here
        if found is not None:
            return found
        if start not in self.made:
            label = " ".join(self.text[start:end].split())
            self.made[start] = Clause(
                id=f"p{len(self.made) + 1}",
                kind="part",
                label=label,
                full=label,
                start=start,
                end=self._end(start, end),
                label_end=end,
                heading=(start, end),
                confidence=0.7,
            )
        return self.made[start]

    def _end(self, start: int, end: int) -> int:
        """Where the part stops: at the next title of the same style, or at an attachment."""
        stop = min(_next(self.boxes, end), len(self.text))
        titles = self.styles[self.text[start:end].isupper()]
        # Numbered clauses belong to the part when they follow its title at once.
        covers = _OPENS_NUMBERED.match(self.text, end)
        for at in titles[bisect.bisect_left(titles, end) :]:
            if at >= stop:
                break
            line = self.text.rfind("\n", 0, at) + 1
            numbered = bool(self.text[line:at].strip())
            if not (numbered and covers):
                stop = line
                break
        return max(end, stop)

    def best(self, name: str, at: int) -> _Title | None:
        """Return the title with this name that has the most text under it."""
        found = self.by_name.get(_key(name), ())
        return next((t for t in found[:2] if not t.start <= at < t.end), None)

    def _room(self, title: _Title) -> int:
        return min(_next(self.starts, title.start + 1), len(self.text)) - title.end


def _next(starts: list[int], pos: int) -> int:
    """Return the first of the sorted positions at or after ``pos``."""
    i = bisect.bisect_left(starts, pos)
    return starts[i] if i < len(starts) else sys.maxsize


type _Hit = tuple[int, int, str, Range]


def _numbered(parts: _Parts) -> Iterator[_Hit]:
    """Find "Table 2", if a caption has that number."""
    if not parts.captions:
        return
    for m in _CITED.finditer(parts.text):
        kind = m["kind"].lower()
        to = parts.captions.get(f"{kind} {m['id']}".lower())
        if to is None or to[0] == m.start() or not m[0][0].isupper():
            continue
        if _CAPTION.match(parts.text, parts.text.rfind("\n", 0, m.start()) + 1) and not (
            parts.text[parts.text.rfind("\n", 0, m.start()) + 1 : m.start()].strip(" |*\t")
        ):
            continue  # the same caption again, on a later page or in a list
        if _foreign(parts.text, m.end()) or parts.text.startswith("\n\n", m.end()):
            continue  # another document's, or a caption that is not at the start of its line
        yield m.start(), m.end(), kind, to


def _quoted(parts: _Parts) -> Iterator[_Hit]:
    """Find “Payment” in "the section headed “Payment”" and "“Payment” details above"."""
    text = parts.text
    heads = [m.end() for m in _HEADED.finditer(text)]
    after = set(heads)
    for m in _QUOTED.finditer(text):
        lead = m.start() in after
        if not lead and not _AFTER.match(text, m.end()):
            continue
        if lead and (more := _AND.match(text, m.end())):
            after.add(more.end())
        if _foreign(text, m.end()):
            continue
        if title := parts.best(m["name"], m.start("name")):
            yield m.start("name"), m.end("name"), "section", (title.start, title.end)
    for start in heads:
        if text[start : start + 1] in _QUOTE:
            continue
        words = [w.end() for w in re.finditer(r"\S+", text[start : start + 100])][:10]
        for size in reversed(words):
            name = text[start : start + size].rstrip(".,;:)")
            title = parts.best(name, start)
            if title and name[:1].isupper():
                if not _foreign(text, start + len(name)):
                    yield start, start + len(name), "section", (title.start, title.end)
                break


def _attached(parts: _Parts) -> Iterator[_Hit]:
    """Find "the attached terms and conditions", if one title starts so."""
    found = [t for t in parts.titles if _key(t.name).startswith("terms and conditions")]
    found = [t for t in found if t.start not in parts.top]
    if len({_key(t.name) for t in found}) != 1:
        return
    for m in _ATTACHED.finditer(parts.text):
        group = "a" if m["a"] else "b"
        title = parts.best(found[0].name, m.start(group))
        if title and not _foreign(parts.text, m.end()):
            yield m.start(group), m.end(group), "section", (title.start, title.end)


def _named(parts: _Parts) -> Iterator[_Hit]:
    """Find the title "Terms of Reference" again in "the Terms of Reference"."""
    text = parts.text
    names = {}
    for key, titles in parts.by_name.items():
        if any(t.start in parts.top for t in titles):
            continue
        if " " in key or key in _ALONE:
            names[key] = titles[0].name
    if _WORK in names and "sow" not in names:
        names["sow"] = names[_WORK]
    lines = {t.start for t in parts.titles}
    for start, end, key in _occurrences(text, names):
        before = text[max(0, start - 40) : start]
        if start in lines or not (cue := _BEFORE.search(before) or _SET_OUT.search(before)):
            continue
        named = key == "sow" or _NAMES.search(key) is not None
        if not named and (
            key in parts.terms
            or not re.search(r"[a-z]{3} (?:.* )?[a-z]{3}", key)
            or _WHOLE.search(key)
            or _MORE.match(text, end)
            or not _SET_OUT.search(before)
        ):
            continue
        if _LABEL.match(text[text.rfind("\n", 0, start) + 1 : start][-60:]):
            continue  # the heading of a clause, "1.01 The Definitions"
        if re.match(r"[’']s\b", text[end : end + 3]):
            continue
        attached = cue[0].strip().lower() in {"attached", "annexed", "enclosed"}
        if not text[start].isupper() and not attached and key != "terms of reference":
            continue
        if _foreign(text, end):
            continue
        title = parts.best(names[key], start)
        if title:
            yield start, end, "section", (title.start, title.end)


def _occurrences(text: str, names: dict[str, str]) -> Iterator[tuple[int, int, str]]:
    """Find every place with the words of a title, longest title first."""
    if not names:
        return
    words = [(m.start(), m.end(), _lower(m[0])) for m in _WORD.finditer(text)]
    longest: dict[str, list[list[str]]] = {}
    for key in names:
        split = key.split()
        longest.setdefault(split[0], []).append(split)
    for options in longest.values():
        options.sort(key=len, reverse=True)
    i = 0
    while i < len(words):
        start, _, word = words[i]
        step = 1
        for option in longest.get(word, ()):
            size = len(option)
            if [w for _, _, w in words[i : i + size]] == option:
                stop = words[i + size - 1][1]
                if stop - start <= len(" ".join(option)) + 4 * size:
                    yield start, stop, " ".join(option)
                    step = size
                    break
        i += step


def _foreign(text: str, pos: int) -> bool:
    """Whether "of the Act" or the like follows, so the part is another document's."""
    m = _ELSEWHERE.match(text, pos)
    return m is not None and not re.match(
        r"\s+(?:of|to|in)\s+(?:the|this)\s+(?:Agreement|Contract|Deed|Lease|Licen[cs]e|Schedule)\b",
        text[pos : pos + 60],
    )


def named_parts(
    text: str, outline: Outline, taken: Iterable[Reference], terms: Iterable[str]
) -> tuple[list[Clause], list[Reference]]:
    """Return the titles that are cited by name, as clauses, and the references to them."""
    parts = _Parts(text, outline, terms)
    spans = sorted(r.mention for r in taken)
    starts = [s for s, _ in spans]
    out: list[Reference] = []
    done: list[Range] = []
    for start, end, keyword, to in sorted(
        [*_numbered(parts), *_quoted(parts), *_attached(parts), *_named(parts)]
    ):
        i = bisect.bisect_left(starts, end)
        if any(spans[k][1] > start for k in range(max(0, i - 3), i)):
            continue
        if done and done[-1][1] > start:
            continue
        done.append((start, end))
        target = parts.clause(*to)
        here = outline.at(start)
        out.append(
            Reference(
                id="",
                start=start,
                end=end,
                mention=(start, end),
                keyword=keyword,
                label=" ".join(text[start:end].split()),
                scope="internal",
                status="resolved",
                targets=(target.id,),
                clause=here.id if here else None,
                confidence=0.8,
            )
        )
    return list(parts.made.values()), out
