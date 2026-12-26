# SPDX-License-Identifier: MIT
"""Work out which parties of the contract each norm falls on.

The words often do not say it: "you shall", "payment shall be made", "each party".
A second small model reads the list of parties in front of the text around a norm,
and scores every party for every norm. Where the text names one party plainly, its
words decide, because they are right more often.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Final, Protocol

from lexnext.models import LocalModel, ModelFileError, Tokens

from .model import Norm

type Scores = dict[int, float]
"""How sure the model is of each party, by its place in the list."""

WINDOW: Final = 1500
BEFORE: Final = 350
MOST_PARTIES: Final = 16
MOST_TOKENS: Final = 640
LABEL_TOKENS: Final = 28
NOTE_TOKENS: Final = 60
SURE: Final = 0.5
"""Every party that scores more is one that the norm falls on."""
LEAST: Final = 0.4
"""When none is that sure, the likeliest party is taken from this score on."""
MARKS: Final = tuple(f"[unused{k}]" for k in range(MOST_PARTIES))
"""Signs of the tokenizer that no text uses. Each stands for one party."""

_ARTICLE: Final = re.compile(r"^(?:the|a|an)\s+", re.I)
_YOU: Final = {"you": "you", "your": "you", "we": "we", "our": "we", "us": "we"}
_POINTERS: Final = frozenset(("it", "they", "he", "she", "who", "which", "such party"))
_SAYS_WHO: Final = re.compile(
    r"[\"\u201c\u2018'(]\s*(?:the )?(?:you|we|us|our)\b[^.\n]{0,40}[\"\u201d\u2019')]", re.I
)
_ALL: Final = re.compile(
    r"\b(?:either|each|neither|both|the|all|any|no) (?:of the )?(?:\w+ )?part(?:y|ies)\b"
    r"|\bneither\b|\bboth\b|^(?:the )?part(?:y|ies)$",
    re.I,
)
_NOT_ALL: Final = re.compile(r"\bthird part|\bother part|^the \w+ party$|^such\b", re.I)

ENOUGH: Final = 2
"""With this many known parties, the list is taken as it is."""
_LEAD: Final = re.compile(
    r"^(?:the|a|an|each|any|every|such|said|this|that|no|either|neither)\s+", re.I
)
_NOT_A_NAME: Final = re.compile(
    r"\b(?:party|parties|and|or|who|which|of (?:them|its|the))\b|[,;]", re.I
)
_LONGEST_NAME: Final = 60


@dataclass(frozen=True, slots=True)
class KnownParty:
    """A party of the contract and what the contract calls it."""

    name: str
    names: tuple[str, ...] = ()
    """Its role and its other names, the most usual first."""

    @property
    def all_names(self) -> tuple[str, ...]:
        """Return its names without repeats, the full name first."""
        out: dict[str, str] = {}
        for name in (self.name, *self.names):
            if short := " ".join(name.split()):
                out.setdefault(short.lower(), short)
        return tuple(out.values())


@dataclass(frozen=True, slots=True)
class Bearers:
    """The parties a norm falls on."""

    parties: tuple[str, ...]
    named: bool
    """Whether the text names the party. Otherwise it was worked out, and is less certain."""


class Judge(Protocol):
    """Anything that can say which of the parties a norm falls on."""

    def scores(
        self, text: str, parties: Sequence[KnownParty], norms: Sequence[Norm]
    ) -> list[Scores]:
        """Return the scores for each norm. No scores means that it cannot say."""


def find_bearers(
    text: str, parties: Sequence[KnownParty], norms: Sequence[Norm], judge: Judge
) -> list[Bearers | None]:
    """Say for each norm which parties it falls on, or nothing if that is not clear."""
    if not parties:
        return [None] * len(norms)
    phrases = [_phrase(n) for n in norms]
    plain = _by_name(set(phrases), parties)
    if all(phrase in plain for phrase in phrases):
        return [plain[phrase] for phrase in phrases]
    scores = judge.scores(text, parties, norms)
    # "You" is the same party all through a contract, so every place where it is used counts.
    together: dict[str, list[Scores]] = defaultdict(list)
    for phrase, one in zip(phrases, scores, strict=True):
        if any(not 0 <= k < len(parties) for k in one):
            raise ValueError("a bearer score refers to an unknown party")
        if any(not isfinite(p) or not 0 <= p <= 1 for p in one.values()):
            raise ValueError("bearer scores must be finite probabilities")
        if one and (word := _YOU.get(phrase.lower())):
            together[word].append(one)
    means = {word: _mean(votes) for word, votes in together.items()}
    out: list[Bearers | None] = []
    for phrase, one in zip(phrases, scores, strict=True):
        if phrase in plain:
            out.append(plain[phrase])
            continue
        chosen = _choose(means.get(_YOU.get(phrase.lower(), ""), one))
        if chosen:
            out.append(Bearers(tuple(parties[k].name for k in chosen), named=False))
        else:
            out.append(None)
    return out


def with_actors(parties: Sequence[KnownParty], norms: Sequence[Norm]) -> list[KnownParty]:
    """Add the actors that the norms themselves name, if fewer than two parties are known.

    Letters, treaties and terms of use often have no list of parties to find. But
    "the hirer must" still says that there is a hirer. A name in small letters
    needs two norms, because it may be any common word. A shorter form of one
    known name, such as "the Commonwealth", becomes another name of that party.
    """
    out = list(parties)
    if len(out) >= ENOUGH:
        return out
    counts: Counter[str] = Counter()
    for norm in norms:
        name = _LEAD.sub("", _phrase(norm))
        if points_only(name) or not name[0].isalpha() or len(name) > _LONGEST_NAME:
            continue
        if not _NOT_A_NAME.search(name):
            counts[name if name[0].isupper() else name.lower()] += 1
    for name, count in counts.most_common():
        if count == 1 and not name[0].isupper():
            continue
        known = [[_LEAD.sub("", n).lower() for n in p.all_names] for p in out]
        low = name.lower()
        if any(low in names for names in known):
            continue
        longer = [k for k, names in enumerate(known) if any(_within(low, n) for n in names)]
        if len(longer) == 1:
            party = out[longer[0]]
            out[longer[0]] = KnownParty(party.name, (*party.names, name))
        elif not any(_within(n, low) for names in known for n in names):
            out.append(KnownParty(name))
    return out[:MOST_PARTIES]


def _within(short: str, long: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(short)}(?!\w)", long))


def points_only(words: str) -> bool:
    """Return whether an actor's words say nothing alone: "you", "it", "such party" or nothing."""
    low = words.lower()
    return not low or low in _YOU or low in _POINTERS


def _phrase(norm: Norm) -> str:
    words = norm.bearer_resolved or norm.bearer
    return " ".join(words.text.split()) if words else ""


def _choose(scores: Scores) -> list[int]:
    """Take every party that is more likely than not, or else the likeliest if that is not poor."""
    if not scores:
        return []
    if sure := [k for k, score in sorted(scores.items()) if score > SURE]:
        return sure
    best = max(scores, key=lambda k: scores[k])
    return [best] if scores[best] >= LEAST else []


def _mean(votes: list[Scores]) -> Scores:
    totals: dict[int, float] = defaultdict(float)
    for vote in votes:
        for k, p in vote.items():
            totals[k] += p
    return {k: totals[k] / len(votes) for k in sorted(totals)}


def _means_all(phrase: str) -> bool:
    return bool(_ALL.search(phrase)) and not _NOT_ALL.search(phrase)


def _name_key(name: str) -> str:
    return _ARTICLE.sub("", name.lower().replace("\u2019", "'"))


def _by_name(phrases: set[str], parties: Sequence[KnownParty]) -> dict[str, Bearers | None]:
    """Read each distinct actor once. An exact role beats a shorter name inside it."""
    exact: dict[str, set[int]] = defaultdict(set)
    for k, party in enumerate(parties):
        for name in party.all_names:
            exact[_name_key(name)].add(k)
    out: dict[str, Bearers | None] = {}
    for phrase in phrases:
        if not phrase:
            continue
        if len(parties) == 2 and _means_all(phrase):
            out[phrase] = Bearers(tuple(p.name for p in parties), named=True)
        elif ids := exact.get(_name_key(phrase)):
            # A score cannot settle which of two parties a shared alias denotes.
            out[phrase] = (
                Bearers((parties[next(iter(ids))].name,), named=True) if len(ids) == 1 else None
            )
        elif len(named := _named(phrase, parties)) == 1:
            out[phrase] = Bearers((parties[named[0]].name,), named=True)
    return out


def _named(phrase: str, parties: Sequence[KnownParty]) -> list[int]:
    """Return the parties whose names are in a phrase, or none for "each party" and the like."""
    if not phrase or _means_all(phrase):
        return []
    low = phrase.lower().replace("\u2019", "'")
    return [
        k
        for k, party in enumerate(parties)
        if any(
            re.search(rf"(?<!\w){re.escape(name.lower().replace('\u2019', "'"))}(?!\w)", low)
            for name in party.all_names
        )
    ]


def mentions(parties: Sequence[KnownParty]) -> Callable[[str], list[tuple[int, int]]]:
    """Return a function that finds where a text names each party.

    A name that two parties share marks neither. A name in small letters counts
    only after "the", "a" or the like, because "customer" is also a common word.
    """
    owners: dict[str, set[int]] = defaultdict(set)
    for k, party in enumerate(parties):
        for name in party.all_names:
            short = _ARTICLE.sub("", name.strip("\"\u201c\u201d'()"))
            if len(short) > 1:
                owners[short.lower()].add(k)
    names = {name: next(iter(ks)) for name, ks in owners.items() if len(ks) == 1}
    if not names:
        return lambda _: []
    longest = sorted(names, key=lambda n: (-len(n), n))
    pattern = re.compile(
        rf"(?<!\w)(?:{'|'.join(re.escape(n).replace(r'\ ', r'\s+') for n in longest)})(?!\w)", re.I
    )
    led = re.compile(r"\b(?:the|our|your|a|each)\s+$", re.I)

    def find(text: str) -> list[tuple[int, int]]:
        out = []
        for match in pattern.finditer(text):
            word = " ".join(match[0].lower().split())
            small = match[0].islower() and word not in _YOU
            if small and not led.search(text[max(0, match.start() - 6) : match.start()]):
                continue
            if word in names:
                out.append((match.start(), names[word]))
        return out

    return find


@dataclass(frozen=True, slots=True)
class _Piece:
    """What the model reads at once: marks and names of the parties, then the text."""

    ids: list[int]
    parties: list[int]
    """Where the mark of each party is."""
    verbs: list[tuple[int, int]]
    """The number of each norm, and where its verb is."""


class ModelJudge:
    """Runs the networks ``bearers`` and ``pairs`` of the obligations model."""

    def __init__(self, model: LocalModel) -> None:
        self._model: Final = model
        [first, *_] = model.tokenize([""])
        self._start, self._stop = first.ids[0], first.ids[-1]
        self._marks: Final = [self._cut(mark)[0].ids[0] for mark in MARKS]

    def scores(
        self, text: str, parties: Sequence[KnownParty], norms: Sequence[Norm]
    ) -> list[Scores]:
        """Return how sure the model is that each norm falls on each party."""
        out: list[Scores] = [{} for _ in norms]
        listed = parties[:MOST_PARTIES]
        head, places = self._head(text, listed)
        find = mentions(listed)
        pieces = [self._piece(text, w, norms, head, places, find) for w in _windows(text, norms)]
        for found in self._model.map(self._read, pieces):
            for number, one in found:
                out[number] = one
        return out

    def _cut(self, text: str) -> list[Tokens]:
        """Cut a text into tokens without the marks at both ends."""
        return [Tokens(t.text, t.ids[1:-1], t.spans[1:-1]) for t in self._model.tokenize([text])]

    def _head(self, text: str, parties: Sequence[KnownParty]) -> tuple[list[int], list[int]]:
        ids, places = [self._start], []
        for k, party in enumerate(parties):
            places.append(len(ids))
            label = " ; ".join(name[:70] for name in party.all_names[:4])
            ids += [self._marks[k], *self._cut(f" {label}")[0].ids[:LABEL_TOKENS]]
        if note := _who_you_are(text):
            ids += [self._stop, *self._cut(note)[0].ids[:NOTE_TOKENS]]
        return [*ids, self._stop], places

    def _piece(
        self,
        text: str,
        window: tuple[int, int, list[int]],
        norms: Sequence[Norm],
        head: list[int],
        places: list[int],
        find: Callable[[str], list[tuple[int, int]]],
    ) -> _Piece:
        begin, end, numbers = window
        start = max(0, begin - BEFORE)
        while 0 < start < begin and not text[start - 1].isspace():
            start += 1
        part = text[start:end]
        tokens = self._cut(part)[0]
        marks: dict[int, int] = {}
        for place, party in find(part):
            at = next((i for i, (a, b) in enumerate(tokens.spans) if b > place and b > a), None)
            if at is not None:
                marks[at] = self._marks[party]
        ids, moved = list(head), []
        for i, token in enumerate(tokens.ids):
            if i in marks:
                ids.append(marks[i])
            moved.append(len(ids))
            ids.append(token)
        verbs = []
        for number in numbers:
            verb = norms[number].verb
            a, b = verb.start - start, verb.end - start
            hit = next((i for i, (x, y) in enumerate(tokens.spans) if y > a and x < b), None)
            if hit is not None and moved[hit] < MOST_TOKENS:
                verbs.append((number, moved[hit]))
        return _Piece(ids[:MOST_TOKENS], places, verbs)

    def _read(self, piece: _Piece) -> list[tuple[int, Scores]]:
        if not piece.verbs:
            return []
        [hidden, *_] = self._model.run("bearers", ids=[piece.ids])
        pairs = [(verb, party) for _, verb in piece.verbs for party in piece.parties]
        [sure] = self._model.run(
            "pairs", hidden=hidden, verb=[v for v, _ in pairs], party=[p for _, p in pairs]
        )
        if len(sure) != len(pairs) or any(len(row) == 0 for row in sure):
            raise ModelFileError("expected one bearer score per verb and party")
        width = len(piece.parties)
        return [
            (number, {k: float(sure[row * width + k][0]) for k in range(width)})
            for row, (number, _) in enumerate(piece.verbs)
        ]


def _who_you_are(text: str) -> str:
    """Return the words around the place that says who "you" or "we" is."""
    match = _SAYS_WHO.search(text)
    if not match:
        return ""
    return " ".join(text[max(0, match.start() - 110) : match.end() + 60].split())


def _windows(text: str, norms: Sequence[Norm]) -> Iterable[tuple[int, int, list[int]]]:
    """Group the norms into stretches of whole lines, of about ``WINDOW`` characters."""
    out: list[tuple[int, int, list[int]]] = []
    for number in sorted(range(len(norms)), key=lambda k: norms[k].verb.start):
        span, verb = norms[number].span, norms[number].verb
        first, last = min(span.start, verb.start), max(span.end, verb.end)
        begin = max(first - 600, 0)
        begin = max(begin, text.rfind("\n", begin, first) + 1)
        end = min(len(text), last + 400)
        if (line := text.find("\n", last, end)) >= 0:
            end = line
        if out and (verb.end <= out[-1][1] or end - out[-1][0] < WINDOW):
            a, b, numbers = out[-1]
            grown = b if verb.end <= b else max(b, end)
            numbers.append(number)
            out[-1] = (a, grown, numbers)
        else:
            out.append((begin, end, [number]))
    return out
