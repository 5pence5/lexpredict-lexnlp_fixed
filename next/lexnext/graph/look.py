# SPDX-License-Identifier: MIT
"""Find passages a person should read when the graph found no answer.

The graph only knows what was extracted and linked, so it can never tell that a
contract is silent. What it can do is search the text itself for words that an
answer would use, and point to those places.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator, Set
from dataclasses import dataclass, field
from math import log
from typing import Final

from .locations import Scope, citation
from .model import ContractGraph, Node, Span
from .timing import Length, read_length
from .topics import FORMS, RELATED, matching_positions, subject
from .words import GENERAL_BREACH, UNPAID, fold_literals

MOST: Final = 5
_FEWEST: Final = 5  # words; what is shorter is a heading
_ENOUGH: Final = 1.5
_SAME_SENTENCE: Final = 300  # characters that may still follow a duty in its sentence
_NEXT_TO: Final = 600  # characters after a duty where its remedy often stands
# Start only at punctuation or a newline. This lets the reader skip
# uninterrupted text without trying lookbehinds at every character.
_ENDS: Final = re.compile(r"([.;])\s++(?=[\"\u201c'(\[]?[A-Z(\[\d])|\n[^\S\n]*+\n\s*+")
# These patterns are boolean tests on a lowercased working copy. A single
# pass over a long sentence saves case-insensitive comparisons at each word.
_FAILS: Final = re.compile(
    r"\b(?:fail\w*|breach\w*|default\w*|non-?(?:payment|compliance|performance|delivery)|unpaid"
    r"|overdue|in\s+arrears|past\s+due|late(?:r\s+than)?|delay\w*|refus\w+|neglect\w*|violat\w+"
    r"|contraven\w+|not\s+(?:been\s+|be\s+|so\s+)?(?:perform|pa(?:y|id)|compl|deliver|ma[dk]e|cure|remed"
    r"|observ|receiv|provid|return|sign|obtain|agree)\w*)\b"
    r"|\botherwise\b",
)
# If a later "if" is followed by a negative, the first one in the same
# clause is too. Commit to the first and test its suffix just once.
_NEGATIVE_CONDITION: Final = re.compile(
    r"(?:\A|[.;])(?>[^.;]*?(\b(?:if|where|unless|should)\b))"
    r"[^.;]*?(?:\b(?:not|no|unable)\b|n['\u2019]t\b)",
)
# The shared payment and breach patterns are also used on original text.
# For the passage scan we already have the folded copy of every sentence.
_BREACH: Final = re.compile(GENERAL_BREACH.pattern, GENERAL_BREACH.flags & ~re.I)
_LATE_PAY: Final = re.compile(UNPAID.pattern, UNPAID.flags & ~re.I)
_ANY_DUTY: Final = re.compile(  # "if the provisions of this Agreement were not performed"
    r"\b(?:this|the)\s+(?:\w+\s+)?(?:agreement|contract|lease|licen[cs]e|deed|note|warrant)\b"
    r"|\b(?:its|their|any)\s+(?:\w+\s+)?obligations?\b"
)
_REMEDY: Final = re.compile(
    r"\b(?:terminat\w+|cancel\w*|rescind\w*|rescission|suspend\w*|withh[eo]ld\w*|forfeit\w*"
    r"|indemnif\w+|indemnity|damages|compensat\w+|reimburs\w+|refund\w*|liable|liability|interest"
    r"|penalt\w+|injunct\w+|specific\s+performance|relief|remed(?:y|ies)|laps\w+|los(?:e|es|s)"
    r"|accelerat\w+|service\s+credits?|deduct\w*|set[\s-]off|step\s+in|replacement|re-?perform\w*"
    r"|at\s+(?:its|their|his|her|the\s+\w+'?s?)\s+(?:own\s+)?(?:cost|expense)"
    r"|no\s+longer|cease\w*|void|entitled|deemed)\b",
)
_PROHIBITS: Final = re.compile(
    r"\b(?:not|no|nor|neither|never|cannot|without|prohibit\w*|forbidden|refrain\w*)\b", re.I
)
# As above, a single possible opening per clause suffices in each direction.
_CAPS: Final = re.compile(
    r"(?:\A|[.;])(?:"
    r"(?>[^.;]*?\b(?:liab(?:le|ility)|damages)\b)[^.;]*\b(?:exceed\w*|limit\w*|cap(?:ped)?|maximum"
    r"|more\s+than|aggregate|total)\b"
    r"|(?>[^.;]*?\b(?:exceed|limit|maximum|aggregate|total)\w*\b)[^.;]*\bliabilit(?:y|ies)\b)",
)


# "Failure to do so will ...", "If it does not, ...": the failure is one of the duty just stated.
_THAT_FAILURE: Final = re.compile(
    r"^\W*(?:"
    r"(?:(?:any|the|a)\s+|in\s+(?:the\s+)?(?:event|case)\s+of\s+)?(?:such\s+)?"
    r"(?:failure|refusal|omission)\s+(?:by\s+[^.;,]{1,60}?\s+)?to\s+(?:so\s+)?do\s*(?:so|this|that)?\b"
    r"|in\s+(?:the\s+)?(?:event|case)\s+of\s+(?:any\s+)?such\s+(?:failure|refusal|omission)\b"
    r"|(?:if|should|where|in\s+the\s+event(?:\s+that)?)\s+[^.;,]{1,60}?\s(?:not|n['\u2019]t|fails?|refuses?)"
    r"\s+(?:to\s+)?(?:do\s+(?:so|this|that)|so\s+do)\b"
    r"|if\s+(?:it|he|she|they)\s+(?:(?:does|do|did)\s+not|(?:does|do|did)n['\u2019]t|fails?|refuses?)\s*,"
    r"|failing\s+(?:which|this|that)\b)",
    re.I,
)
_SHOWN: Final = 500


def _sentences(text: str) -> Iterator[tuple[int, int]]:
    """Leave punctuation inside its sentence and omit padding before a blank line."""
    start = 0
    for mark in _ENDS.finditer(text):
        end = mark.start()
        if mark[1]:
            end += 1
        else:
            while end > start and text[end - 1].isspace():
                end -= 1
        yield start, end
        start = mark.end()
    yield start, len(text)


def glimpse(text: str) -> str:
    """Return a passage on one line. A long one is cut around the failure it speaks of."""
    text = " ".join(text.split())
    if len(text) <= _SHOWN:
        return text
    folded = fold_literals(text)
    fails = _FAILS.search(folded)
    conditional = _NEGATIVE_CONDITION.search(folded)
    first = fails.start() if fails else len(text)
    if conditional:
        first = min(first, conditional.start(1))
    start = max(0, first - _SHOWN // 4) if first < len(text) else 0
    start = min(start, len(text) - _SHOWN)
    start = text.rfind(" ", 0, start) + 1 if start else 0
    cut = text[start : start + _SHOWN]
    if start + _SHOWN < len(text):
        cut = f"{cut.rsplit(' ', 1)[0]} ..."
    return f"... {cut}" if start else cut


@dataclass(slots=True)
class _Place:
    span: Span
    text: str
    clause: Node | None = None
    words: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _Passages:
    places: list[_Place]
    by_word: dict[str, list[int]]
    by_doc: dict[str, list[_Place]]

    def weight(self, word: str) -> float:
        forms = {word, *RELATED.get(word, ())}
        seen = max(len(self.by_word.get(w, ())) for w in forms)
        return log(1 + len(self.places) / (seen + 0.5)) if seen else 0.0


class Look:
    """The sentences of a contract, ready to be searched. Built when first needed."""

    def __init__(self, graph: ContractGraph) -> None:
        self.graph = graph

    @property
    def places(self) -> list[_Place]:
        """Every sentence, with its clause and the stems of its words."""
        return self.graph._cached(Look._read).places

    @staticmethod
    def _read(graph: ContractGraph) -> _Passages:
        out: list[_Place] = []
        by_doc: dict[str, list[_Place]] = {}
        # An amendment's own text is no longer what is in force, so it is not searched.
        known = {n.spans[0].doc for n in graph.nodes("duty") if n.spans}
        known |= {n.spans[0].doc for n in graph.nodes("clause") if n.spans}
        for doc, text in graph.documents.items():
            if known and doc not in known:
                continue
            mine = [
                _Place(Span(doc, a, b), line, words=subject(line))
                for a, b in _sentences(text)
                if len((line := text[a:b]).split(None, _FEWEST - 1)) >= _FEWEST
            ]
            starts = [p.span.start for p in mine]
            clauses = [n for n in graph.nodes("clause") if n.spans and n.spans[0].doc == doc]
            clauses.sort(key=lambda n: n.spans[0].start - n.spans[0].end)  # the largest first
            for clause in clauses:
                where = clause.spans[0]
                for i in range(bisect_left(starts, where.start), bisect_left(starts, where.end)):
                    mine[i].clause = clause
            by_doc[doc] = mine
            out += mine
        by_word: dict[str, list[int]] = {}
        for i, place in enumerate(out):
            for word in place.words:
                by_word.setdefault(word, []).append(i)
        return _Passages(out, by_word, by_doc)

    @staticmethod
    def _share(weights: dict[str, float], place: _Place) -> float:
        """How much of some words a passage has, by how rare each one is in the contract."""
        got = total = 0.0
        for word, weight in weights.items():
            total += weight
            forms = FORMS.get(word)
            if word in place.words or (forms and not forms.isdisjoint(place.words)):
                got += weight
            elif not place.words.isdisjoint(RELATED.get(word, ())):
                got += 0.75 * weight
        return got / total if total else 0.0

    def about(
        self,
        topic: Set[str],
        *,
        prohibits: bool = False,
        caps: bool = False,
        within: Length | None = None,
        scope: Scope | None = None,
    ) -> list[tuple[Span, str | None]]:
        """Passages that share words with a topic, or that say the kind of thing asked for."""
        if not (topic or prohibits or caps or within):
            return []
        scored: list[tuple[float, _Place]] = []
        index = self.graph._cached(Look._read)
        places = index.places
        # A cap or time period can earn points even with no words in common.
        if topic and not (caps or within):
            places = [places[i] for i in matching_positions(index.by_word, topic)]
        weights = {w: index.weight(w) for w in topic}
        for place in places:
            if scope and not scope.includes(place.span, place.clause):
                continue
            if caps:
                text = fold_literals(place.text)
                possible = "liab" in text or "damages" in text
                score = 1.0 if possible and _CAPS.search(text) else 0.0
            elif not topic and prohibits:
                score = 1.0 if _PROHIBITS.search(place.text) else 0.0
            else:
                score = self._share(weights, place)
                if score and prohibits and _PROHIBITS.search(place.text):
                    score += 0.3
            if within and (found := read_length(place.text)) and found[0] == within:
                score += 0.3
            if score:
                scored.append((score, place))
        best = max((s for s, _ in scored), default=0.0)
        return self._top([(s, p) for s, p in scored if s >= 0.5 * best])

    def remedies(self) -> list[tuple[_Place, bool, bool, bool]]:
        """Passages about a failure or a remedy.

        Each comes with whether it speaks of both, of any breach, and of late payment.
        """
        return self.graph._cached(Look._find_remedies)

    @staticmethod
    def _find_remedies(graph: ContractGraph) -> list[tuple[_Place, bool, bool, bool]]:
        out = []
        for place in Look(graph).places:
            text = fold_literals(place.text)
            conditional = (
                "no" in text or "unable" in text or "n't" in text or "n\u2019t" in text
            ) and ("if" in text or "where" in text or "unless" in text or "should" in text)
            fails = bool(_FAILS.search(text) or (conditional and _NEGATIVE_CONDITION.search(text)))
            helps = bool(_REMEDY.search(text))
            if not fails and not helps:
                continue
            whole = bool(_BREACH.search(text) or _ANY_DUTY.search(text))
            # Each branch of UNPAID needs at least one of these fragments.
            payment = (
                "pay" in text
                or "paid" in text
                or "due" in text
                or "late" in text
                or "outstanding" in text
                or "arrears" in text
                or "settled" in text
            )
            unpaid = payment and bool(_LATE_PAY.search(text))
            out.append((place, fails and helps, whole, unpaid))
        return out

    def after_failure(self, duty: Node, most: int = MOST) -> list[tuple[Span, str | None]]:
        """Passages that may say what follows when a duty is not performed.

        First come those that name the clause of the duty, stand next to it or share its
        words. A remedy for any breach of the contract counts too.
        """
        graph, own = self.graph, duty.spans[0]
        homes: list[str] = []
        clause = graph.clause_of(duty.id)
        while clause is not None and clause.id not in homes:
            homes.append(clause.id)
            clause = graph.clause_of(clause.id)
        naming = {e.source for home in homes for e in graph.into(home, "refers_to")}
        words = subject(graph.quote(own))
        pays = "pay" in words
        scored: list[tuple[float, _Place]] = []
        candidates = self.remedies()
        index = graph._cached(Look._read)
        weights = {w: index.weight(w) for w in words}
        for place, both, whole, unpaid in candidates:
            where = place.span
            if where.doc != own.doc or (own.start <= where.start and where.end <= own.end + 1):
                continue
            home = place.clause.id if place.clause else None
            score = 0.0
            if home in naming:
                score += 3
            if own.end - 1 <= where.start <= own.end + _NEXT_TO:
                score += 2
            elif home and home in homes[:2]:
                score += 1.5
            if both:
                score += 1 + 3 * self._share(weights, place)
                score += 1.5 if whole else 0
                score += 2 if pays and unpaid else 0
            if score >= _ENOUGH:
                scored.append((score, place))
        return self._top(scored, most)

    def next_says(self, duty: Node) -> tuple[Span, str | None] | None:
        """Return the sentence right after a duty that says what its failure leads to."""
        own = duty.spans[0]
        mine = self.graph._cached(Look._read).by_doc.get(own.doc, [])
        i = bisect_left(mine, own.end, key=lambda p: p.span.start)
        if i == len(mine) or not _THAT_FAILURE.search(mine[i].text):
            return None
        after = mine[i]
        between = self.graph.documents[own.doc][own.end : after.span.start]
        if re.search(r"[.;]\s*\S", between) or len(between) > _SAME_SENTENCE:
            return None
        return after.span, citation(self.graph, after.clause)

    def _top(
        self, scored: list[tuple[float, _Place]], most: int = MOST
    ) -> list[tuple[Span, str | None]]:
        scored.sort(key=lambda s: (-s[0], s[1].span.start))
        return [(p.span, citation(self.graph, p.clause)) for _, p in scored[:most]]
