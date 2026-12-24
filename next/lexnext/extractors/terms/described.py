# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Finding the clause that a reference describes in words.

"The Schedules", "this provision", "the Statement of Work" and "the section
entitled “Enforcement”" name no number. What they say is compared with the
headings of the contract.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from .model import Clause
from .outline import Outline

_SMALL = frozenset(
    re.findall(
        r"\w+",
        "the a an of and or to in for on by with above below this that these those attached "
        "hereto herein annexed entitled titled headed called section sections clause clauses "
        "article articles paragraph paragraphs part parts provision provisions details set out "
        "forth any other its your our schedule schedules exhibit exhibits annex annexes appendix "
        "appendices attachment attachments addendum agreement contract each such all ",
    )
)
_WORD = re.compile(r"[^\W_]+")
_THIS = re.compile(
    r"\s*(?:this|the\s+(?:present|foregoing))\s+(?:sub-?)?(?:provision|sentence|term|condition"
    r"|section|clause|paragraph|covenant|undertaking)\s*",
    re.IGNORECASE,
)
_SEVERAL = re.compile(
    r"\b(schedule|exhibit|attachment|annex|append(?:ix|ic)|addend)(?:s|es|a|ures)\b", re.IGNORECASE
)
_ONE = re.compile(r"\b(schedule|exhibit|attachment|annex|appendix|addendum)\b", re.IGNORECASE)


class Describer:
    """Matches descriptions with the clauses of one contract."""

    def __init__(self, outline: Outline) -> None:
        self.outline = outline
        self.titles = [(c, _words(line), _initials(line)) for c, line in self._lines()]

    def _lines(self) -> Iterator[tuple[Clause, str]]:
        text = self.outline.text
        for clause in self.outline.clauses:
            if clause.heading:
                yield clause, text[slice(*clause.heading)]
            elif clause.kind == "attachment":
                after = text[clause.label_end : clause.label_end + 120].lstrip(" :.–—-\r\n\t")
                yield clause, after.split("\n", 1)[0]

    def find(self, start: int, end: int) -> tuple[Clause, ...]:
        """Return the clauses that the words between ``start`` and ``end`` describe."""
        text = self.outline.text[start:end]
        if _THIS.fullmatch(text):
            here = self.outline.at(start)
            return (here,) if here else ()
        want = _words(text)
        if want and (named := self._named(want, start)):
            return named
        if re.match(r"\s*this\b", text, re.IGNORECASE):
            here = self.outline.at(start)
            box = self.outline.container(here) or here
            return (box,) if box else ()
        if len(want) > 1:
            return ()
        if several := _SEVERAL.search(text):
            return self._attachments(several[1])
        if one := _ONE.search(text):
            found = self._attachments(one[1])
            return found if len(found) == 1 else ()
        return ()

    def _attachments(self, word: str) -> tuple[Clause, ...]:
        stem = word.lower()[:6]
        return tuple(
            c
            for c in self.outline.clauses
            if c.kind == "attachment" and c.full.lower().startswith(stem)
        )

    def _named(self, want: list[str], start: int) -> tuple[Clause, ...]:
        best: list[Clause] = []
        most = 0.6
        for clause, title, initials in self.titles:
            if not title or clause.start <= start < clause.label_end:
                continue
            if len(want) == 1 and 1 < len(initials) < 6 and want[0] == initials:
                share = 0.9  # "SOW", for a Statement of Work
            else:
                same = len(set(want) & set(title))
                share = same / max(len(set(want)), min(len(set(title)), 8))
            if share > most:
                best, most = [clause], share
            elif share == most:
                best.append(clause)
        boxes = [c for c in best if c.kind == "attachment"]
        best = boxes or best
        return tuple(best[:1]) if len(best) < 4 else ()


def _words(text: str) -> list[str]:
    return [w for w in (m[0].lower() for m in _WORD.finditer(text)) if w not in _SMALL]


def _initials(line: str) -> str:
    return "".join(m[0][0] for m in _WORD.finditer(line)).lower()
