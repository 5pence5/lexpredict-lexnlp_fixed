# ruff: noqa: RUF001
"""One contract as the checks see it: sentences, clause numbers, and who is meant."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Final

from lexnext.core.result import ExtractionResult
from lexnext.graph.facts import Clause, Facts
from lexnext.graph.read_result import facts_from_result
from lexnext.graph.who import Parties
from lexnext.structure import segments, sentences

from .model import Quote

EVERYONE: Final = "*"
"""Stands for "each party", "neither party" and the like."""

_LONGEST: Final = 3000
_SHOWN: Final = 700
_EVERYONE: Final = re.compile(
    r"\b(?:each|every|either|neither|no|any|both|all|the|a|such|other"
    r"|one)\s+(?:of\s+(?:the|them)\s*)?"
    r"(?:other\s+)?(?:part(?:y|ies)|sides?)\b(?!\s+[A-Z]\b)|\bparties\b"
    r"|\bthe\s+other\b|\beach\s+other\b"
    r"|\bone\s+another\b|\bmutual(?:ly)?\b|\bindemnif(?:ying|ied)\s+(?:part|person)"
    r"|\bindemnitors?\b",
    re.I,
)


_JOINED: Final = re.compile(
    r"\s*(?:\([^)]{0,80}\)\s*)?(?:,\s*)?(?:(?:and/or|and|or|nor|/|&)\s*)?(?:the\s+|any\s+)?", re.I
)
"""What may stand between names that share one verb: "the Buyer (or its agents) or the Seller"."""
_ONE_OF_MANY: Final = re.compile(r"\b(?:each|every|any)\s+(?:of\s+the\s+)?$", re.I)


_AND_ONE_MORE: Final = re.compile(
    r"\s*(?:,\s*)?(?:and|or|nor|and/or)\s+(?:the\s+)?(?!Affiliate|Subsidiar|Its\b)[A-Z][a-zA-Z]+"
)
_ONE_BEFORE: Final = re.compile(r"\b[A-Z][\w’'.-]+\s+(?:and|or|nor|and/or)\s+(?:the\s+)?$")


_ASIDE: Final = re.compile(
    r"""\s*(?:\([^()]{0,120}\)\s*)?[“”"')]*\s*(?:,[^.;]{0,160},\s*)?(?:(?:also|further|hereby|expressly|and\s+its\s+affiliates)\s+)?"""
)


_NAME_LAST: Final = re.compile(r"(?:^|[\s,(])[A-Z][a-z]{2,}(?:['’]s?)?\s*$")


def rx(pattern: str) -> re.Pattern[str]:
    """Compile a pattern that is written over several lines and ignores capitals."""
    return re.compile(pattern, re.IGNORECASE | re.VERBOSE)


@dataclass(frozen=True, slots=True)
class Sentence:
    """A sentence, or one item of a list that is too long to read whole."""

    start: int
    end: int
    text: str

    def find(self, pattern: re.Pattern[str]) -> re.Match[str] | None:
        """Search the sentence. Positions of the match count from the start of the sentence."""
        return pattern.search(self.text)


class Contract:
    """Everything the checks read. Built once for a review."""

    def __init__(self, result: ExtractionResult) -> None:
        self.result = result
        self.text = result.document.text
        self.facts: Facts = facts_from_result(result)
        self.who = Parties(self.facts)

    # -- the text -------------------------------------------------------------

    @cached_property
    def sentences(self) -> tuple[Sentence, ...]:
        """Every sentence, in order. A long list gives its items."""
        items = segments(self.result.document)
        starts = [s.start for s in items]
        out: list[Sentence] = []
        for span in sentences(self.result.document):
            if span.end - span.start <= _LONGEST:
                out.append(self._sentence(span.start, span.end))
                continue
            for item in items[bisect_right(starts, span.start - 1) :]:
                if item.start >= span.end:
                    break
                out.append(self._sentence(item.start, min(item.end, item.start + _LONGEST)))
        return tuple(out)

    def _sentence(self, start: int, end: int) -> Sentence:
        return Sentence(start, end, self.text[start:end])

    def having(self, pattern: re.Pattern[str]) -> Iterator[tuple[Sentence, re.Match[str]]]:
        """Yield the sentences in which a pattern is found, with the first match."""
        for sentence in self.sentences:
            if match := pattern.search(sentence.text):
                yield sentence, match

    @cached_property
    def _starts(self) -> list[int]:
        return [s.start for s in self.sentences]

    def sentence_at(self, position: int) -> Sentence | None:
        """Return the sentence a position is in."""
        index = bisect_right(self._starts, position) - 1
        if index >= 0 and position < self.sentences[index].end:
            return self.sentences[index]
        return None

    def sentence_after(self, sentence: Sentence) -> Sentence | None:
        """Return the sentence that follows."""
        index = bisect_right(self._starts, sentence.start)
        return self.sentences[index] if index < len(self.sentences) else None

    @cached_property
    def _clauses(self) -> list[Clause]:
        return sorted(self.facts.clauses, key=lambda c: (c.start, -c.end))

    def clause_at(self, position: int) -> Clause | None:
        """Return the innermost numbered clause at a position."""
        found = None
        for clause in self._clauses:
            if clause.start > position:
                break
            if position < clause.end:
                found = clause
        return found

    def attachment_at(self, position: int) -> str:
        """Return the schedule or exhibit a position is in, or an empty string."""
        return next((c.id for c in self._attached if c.start <= position < c.end), "")

    @cached_property
    def _attached(self) -> list[Clause]:
        # A filing label such as "Exhibit 10.22" above the title seems to hold the whole contract.
        most = len(self.text) / 2
        return [c for c in self._clauses if _ATTACHMENT.match(c.label) and c.end - c.start <= most]

    def quote(self, start: int, end: int) -> Quote:
        """Return the words of a range. A very long one is cut at a word."""
        if end - start > _SHOWN:
            cut = self.text.rfind(" ", start, start + _SHOWN)
            end = cut if cut > start else start + _SHOWN
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        clause = self.clause_at(start)
        return Quote(start, end, self.text[start:end], clause.label if clause else "")

    def quote_around(self, sentence: Sentence, first: int, last: int) -> Quote:
        """Quote a sentence, or the part of a long one around the words that matter."""
        if len(sentence.text) <= _SHOWN:
            return self.quote(sentence.start, sentence.end)
        room = max(0, _SHOWN - (last - first))
        start = max(0, first - room * 2 // 3)
        if start:
            space = sentence.text.find(" ", start, first)
            start = space + 1 if space >= 0 else first
        return self.quote(sentence.start + start, sentence.end)

    def quote_near(self, sentence: Sentence, first: int, last: int, room: int = 160) -> Quote:
        """Quote only the words around a range, cut at spaces."""
        start, end, text = max(0, first - room), min(len(sentence.text), last + room), sentence.text
        if start:
            start = text.find(" ", start, first) + 1 or first
        if end < len(text):
            end = max(last, text.rfind(" ", last, end))
        return self.quote(sentence.start + start, sentence.start + end)

    # -- who ------------------------------------------------------------------

    @cached_property
    def _shown(self) -> dict[str, str]:
        out = {}
        for party in self.facts.parties:
            names = [" ".join(a.split()) for a in party.aliases if len(a) > 1] or [party.name]
            # The first is the defined one. The form used most is the one a reader knows.
            forms = [n for n in names if n.casefold() == names[0].casefold()]
            forms += [names[0].title()] if names[0].isupper() else []
            out[party.id] = max(
                forms, key=lambda n: len(re.findall(rf"\b{re.escape(n)}\b", self.text))
            )
        return out

    def name(self, party: str) -> str:
        """Return what the contract calls a party."""
        return self._shown.get(party, party)

    @property
    def party_ids(self) -> tuple[str, ...]:
        """The parties that were found."""
        return self.who.ids

    def _named(self, start: int, end: int) -> list[tuple[int, int, str]]:
        """Return the names in a range. A document that was taken for a party is nobody."""
        named = self.who.named_in(start, end)
        return [n for n in named if self.name(n[2]).casefold() not in _DOCUMENTS]

    def meant(self, start: int, end: int) -> frozenset[str]:
        """Return the parties a range names. ``EVERYONE`` is in it when it means them all.

        Empty when nobody is recognised, which is not the same as nobody.
        """
        if start >= end:
            return frozenset()
        found = {party for _, _, party in self._named(start, end)}
        if _EVERYONE.search(self.text, start, end):
            found.add(EVERYONE)
        return frozenset(found)

    def first_meant(self, start: int, end: int) -> frozenset[str]:
        """Return who is named first in a range, with the names joined to it.

        Several joined names, as in "neither the Buyer nor the Seller", are all returned.
        """
        named = self._named(start, end)
        shared = _EVERYONE.search(self.text, start, end)
        if not named or (shared and shared.start() <= named[0][0]):
            return frozenset({EVERYONE}) if shared else frozenset()
        return self._joined(named, 0, 1)

    def last_meant(self, start: int, end: int) -> frozenset[str]:
        """Return who is named last in a range: the likely subject of the verb after it."""
        named = self._named(start, end)
        shared = list(_EVERYONE.finditer(self.text, start, end))
        if not named or (shared and shared[-1].end() >= named[-1][1]):
            return frozenset({EVERYONE}) if shared else frozenset()
        if _NAME_LAST.search(self.text[max(named[-1][1], end - 60) : end]):
            return frozenset()  # someone else comes right before the verb
        return self._joined(named, len(named) - 1, -1)

    def subject_of(self, start: int, verb: int) -> str | None:
        """Return the one party right before a verb, ``EVERYONE``, or ``None`` when unclear.

        Stricter than :meth:`last_meant`: only an aside may stand between the name and the verb.
        """
        who = self.last_meant(start, verb)
        if len(who) != 1:
            return None
        party = next(iter(who))
        if party != EVERYONE:
            between = self.text[self._named(start, verb)[-1][1] : verb]
            if not _ASIDE.fullmatch(between):
                return None
        return party

    def _joined(self, named: Sequence[tuple[int, int, str]], at: int, step: int) -> frozenset[str]:
        out = {named[at][2]}
        while 0 <= at + step < len(named):
            left, right = sorted((named[at], named[at + step]))
            if not _JOINED.fullmatch(self.text, left[1], max(left[1], right[0])):
                break
            at += step
            out.add(named[at][2])
        first = named[at][0]
        if len(out) == 1 and _ONE_OF_MANY.search(self.text, max(0, first - 20), first):
            return frozenset({EVERYONE})  # "each Member"
        last = named[at][1] if step > 0 else named[at - step * (len(out) - 1)][1]
        if _AND_ONE_MORE.match(self.text, last) or _ONE_BEFORE.search(
            self.text[max(0, first - 60) : first]
        ):
            return frozenset()  # joined to someone who was not recognised
        return frozenset(out)


_DOCUMENTS: Final = frozenset({"agreement", "contract", "merger", "plan", "employment agreement"})
_ATTACHMENT: Final = re.compile(r"(?:schedule|exhibit|annex|appendix|attachment)\b", re.I)
