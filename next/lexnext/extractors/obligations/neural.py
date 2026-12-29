# SPDX-License-Identifier: MIT
"""An optional small model that finds norms the rules miss.

The model reads a few sentences at a time. It scores every word as the main
verb of a norm, then finds the other parts of each norm it sees. It needs
the packages that ``lexnext.models`` names and a folder with its files; without
them, everything else here works as before.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from lexnext.models import ModelFileError, Tokens, open_model

from .bearers import Judge, ModelJudge
from .engine import DANGLING, ActionFinisher
from .engine import extract as extract_rules
from .lexicon import IRREGULAR_PARTICIPLES, MODALS
from .model import Norm, NormKind, Result, Span
from .tokens import blocks, tokenize

type Range = tuple[int, int]

KINDS: tuple[NormKind, ...] = ("obligation", "prohibition", "right", "exemption")
WINDOW = 1500
"""About how many characters the model reads at once. It was trained on such pieces."""
FLOOR = 0.05
"""Verbs scored lower are not looked at again."""


@dataclass(slots=True)
class Guess:
    """A norm the model sees, with how sure it is that there is one."""

    score: float
    kind: NormKind
    verb: Range
    trigger: Range | None = None
    actor: Range | None = None
    action: Range | None = None
    counterparties: list[Range] = field(default_factory=list)
    conditions: list[Range] = field(default_factory=list)
    exceptions: list[Range] = field(default_factory=list)
    timing: list[Range] = field(default_factory=list)


class Model(Protocol):
    """Anything that can guess the norms of a text."""

    def guess(self, text: str) -> list[Guess]:
        """Return the guesses in text order."""


def windows(text: str) -> Iterator[Range]:
    """Split a text between sentences into pieces of about ``WINDOW`` characters."""
    toks = tokenize(text)
    if not toks:
        return
    start = end = toks[0].start
    for a, b in blocks(toks):
        stop = toks[b - 1].end
        if stop - start > WINDOW and end > start:
            yield start, end
            start = toks[a].start
        # A long unbroken paragraph can need hundreds of cuts. Visit each
        # candidate once, without copying the whole sentence for each cut.
        pos = a
        while stop - start > 2 * WINDOW:
            while pos < b and toks[pos].start < start + WINDOW:
                pos += 1
            if pos == b:
                break
            cut = toks[pos].start
            yield start, cut
            start = cut
        end = stop
    if end > start:
        yield start, end


class OnnxModel:
    """Runs the trained model from its folder, which ``lexnext.models`` checks first."""

    def __init__(
        self,
        folder: str | Path,
        threads: int | None = None,
        *,
        expected_fingerprint: str | None = None,
    ) -> None:
        self._model = open_model(folder, threads=threads, expected_fingerprint=expected_fingerprint)
        self.judge: Judge | None = None
        """Says which party a norm falls on, if the folder has the networks for it."""
        if {"bearers", "pairs"} <= set(self._model.manifest.files):
            self.judge = ModelJudge(self._model)

    def guess(self, text: str) -> list[Guess]:
        """Return every norm the model considers possible, in text order."""
        starts = list(windows(text))
        pieces = self._model.tokenize([text[a:b] for a, b in starts])

        def read(piece: Tokens) -> list[Guess]:
            start = starts[piece.text][0]
            return self._read(piece, [(a + start, b + start) for a, b in piece.spans])

        out = [g for guesses in self._model.map(read, pieces) for g in guesses]
        return sorted(out, key=lambda g: g.verb)

    def _read(self, piece: Tokens, places: list[Range]) -> list[Guess]:
        if not places:
            return []
        hidden, verbs = self._model.run("encoder", ids=[piece.ids])
        if verbs.shape != (1, len(places), len(KINDS) + 1):
            raise ModelFileError("expected a non-verb score and four kinds for each token")
        if not (verbs.min() >= 0 and verbs.max() <= 1):
            raise ModelFileError("verb scores must be probabilities")
        sure = (1 - verbs[0, :, 0]).tolist()
        hits = [t for t, (a, b) in enumerate(places) if b > a and sure[t] > FLOOR]
        out: list[Guess] = []
        for k in range(0, len(hits), 64):
            at = hits[k : k + 64]
            [parts] = self._model.run("parts", hidden=hidden, row=[0] * len(at), at=at)
            if (
                parts.ndim != 4
                or parts.shape[0] != len(at)
                or parts.shape[1] < len(places)
                or parts.shape[2:] != (7, 3)
            ):
                raise ModelFileError("expected seven parts with three scores per token and verb")
            marks = parts[:, : len(places)]
            if not (marks.min() >= 0 and marks.max() <= 1):
                raise ModelFileError("part scores must be probabilities")
            out += [_read(verbs[0, t], parts[n], t, places) for n, t in enumerate(at)]
        return out


def _read(verb: Any, parts: Any, at: int, places: list[Range]) -> Guess:
    """Turn the scores of one verb into a guess. The last axis is outside, start, inside."""
    found: list[list[tuple[float, int, int]]] = []
    for k in range(7):
        marks = parts[: len(places), k].argmax(-1).tolist()
        runs: list[list[int]] = []
        for i, mark in enumerate(marks):
            if not mark or places[i][1] <= places[i][0]:
                continue
            # Only an inside mark extends a run. A new start can be adjacent
            # to the previous action, even when there is no outside token.
            if mark == 2 and runs and i - runs[-1][1] <= 1:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
        found.append([(float((1 - parts[a:b, k, 0]).sum()), a, b) for a, b in runs])

    def place(run: tuple[float, int, int]) -> Range:
        return places[run[1]][0], places[run[2] - 1][1]

    trigger, actor, action = (place(max(runs)) if runs else None for runs in found[:3])
    around = [run for run in found[2] if run[1] <= at < run[2]]
    if around:
        action = place(max(around))
    lists = [[place(run) for run in runs] for runs in found[3:]]
    return Guess(
        1 - float(verb[0]),
        KINDS[int(verb[1:].argmax())],
        places[at],
        trigger,
        actor,
        action,
        *lists,
    )


LISTED = frozenset(("far-list", "modal-list", "modal-be-list"))
"""Rules that read an item with words far before it. The model may see only half of that."""


def _touch(a: Range, b: Range) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


@dataclass(frozen=True, slots=True)
class Settings:
    """When to believe the model. Chosen on passages that were not used for training."""

    add: float = 0.35
    """A norm the rules missed is added from this score on."""
    keep: float = 0.3
    """A norm the rules found is kept from this score on."""

    def __post_init__(self) -> None:
        if not 0 <= self.add <= 1 or not 0 <= self.keep <= 1:
            raise ValueError("model cutoffs must be finite probabilities")


def _check_guess(text: str, g: Guess) -> None:
    """Reject invalid model evidence before using any offset to quote the source."""
    if not 0 <= g.score <= 1:
        raise ValueError("a norm score must be a finite probability")
    if g.kind not in KINDS:
        raise ValueError("unknown kind of norm")
    for place in (
        g.verb,
        g.trigger,
        g.actor,
        g.action,
        *g.counterparties,
        *g.conditions,
        *g.exceptions,
        *g.timing,
    ):
        if place is not None:
            a, b = place
            if not (isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= len(text)):
                raise ValueError("a model span must quote a nonempty part of the text")


def _by_verb(text: str, guesses: list[Guess]) -> list[Guess]:
    """Keep the strongest reading of each verb, breaking ties in input order."""
    best: dict[Range, Guess] = {}
    for g in guesses:
        _check_guess(text, g)
        if g.verb not in best or g.score > best[g.verb].score:
            best[g.verb] = g
    return [best[verb] for verb in sorted(best)]


def extract(text: str, model: Model, settings: Settings | None = None) -> Result:
    """Find norms with the model, and use the rules to confirm them and to name the actor.

    The model decides what is a norm and where its words are. What the rules found
    needs a lower score to stay. They also give the actor, because they
    look back through lists and sentences, and the consequences.
    """
    s = settings or Settings()
    rules = extract_rules(text)
    guesses = _by_verb(text, model.guess(text))
    pairs = _pair(rules.norms, guesses)
    norms = [
        _with_parts(text, rules.norms[i], g)
        for i, g in sorted(pairs.items())
        if g.score >= s.keep or rules.norms[i].rule in LISTED
    ]
    known = sorted((n.verb.start, n.verb.end) for n in norms)
    paired = {id(g) for g in pairs.values()}
    finisher = None
    triggers: list[int] = []
    for g in guesses:
        if g.score < s.add or id(g) in paired or _already_done(text, g):
            continue
        at = bisect_left(known, g.verb)
        if not any(_touch(g.verb, v) for v in known[max(0, at - 1) : at + 1]):
            if finisher is None:
                finisher = ActionFinisher(text)
                triggers = sorted(n.trigger.start for n in rules.norms)
            norms.append(_finished(text, _as_norm(text, g), finisher, triggers))
    norms.sort(key=lambda n: (n.verb.start, n.span.start))
    norms = _with_actors(text, norms)
    numbered = tuple(replace(n, id=f"n{k}") for k, n in enumerate(norms, 1))
    return Result(numbered, rules.consequences)


GAP = 20
STOP = re.compile(r"[.;:]")
CUE = re.compile(r"(?:if|when|where|unless|upon|on|as|subject|once|except|without)\b", re.I)
_PRONOUNS = frozenset(("it", "they", "he", "she", "who"))
_NEGATIVE = re.compile(
    r"\b(?:not|never|no|neither|nor|cannot|without|unless|except|refrain)\b|n['\u2019]t\b", re.I
)
_DONE = re.compile(
    r"\b(?:shall|will|must|may)\s+(?:not\s+)?have\s+(?:\w+ly\s+)?(\w+(?:ed|en)\s+)?$", re.I
)
_JOIN = r"\b(?:and|or|but|while)\b"
_NEXT_DUTY = re.compile(rf"(?:{_JOIN}|,(?!\d))\s*(?:(?!{_JOIN})[\w'\u2019-]+\s+){{0,5}}$", re.I)


def _already_done(text: str, g: Guess) -> bool:
    """Return whether this is a condition: "the Buyer shall have received the certificate"."""
    verb = text[slice(*g.verb)].lower()
    ended = verb.endswith(("ed", "en")) or verb in IRREGULAR_PARTICIPLES
    return ended and _DONE.search(text[max(0, g.verb[0] - 60) : g.verb[0]]) is not None


def _finished(text: str, norm: Norm, finisher: ActionFinisher, triggers: list[int]) -> Norm:
    action = finisher.finish(norm.verb.start, norm.action)
    if action == norm.action:
        return norm
    # An unpaired guess can stop just before a duty that only the rules saw.
    # Keep 'rests with the Tenant' out of 'and the Buyer shall pay'.
    i = bisect_left(triggers, norm.action.end)
    if i < len(triggers) and triggers[i] < action.end:
        join = _NEXT_DUTY.search(text, norm.action.end, triggers[i])
        if not join:
            return norm
        action = _until(action, join.start())
        if action.end <= norm.action.end or _dangling(action.text):
            return norm
    return replace(norm, action=action, span=_around(text, [norm.span, action]))


def _until(action: Span, stop: int) -> Span:
    words = action.text[: stop - action.start].rstrip().removesuffix(",").rstrip()
    return Span(action.start, action.start + len(words), words)


def _dangling(words: str) -> bool:
    last = words.rsplit(maxsplit=1)
    if not last:
        return False
    word = last[-1].lower().replace("\u2019", "'")
    return word in DANGLING or word.endswith(("'s", "s'"))


def _complete_object(guess: Norm, longer: Span) -> Span:
    """Finish 'send the' only when the rule supplies a single, complete continuation."""
    short = guess.action
    if short.start != longer.start or short.end >= longer.end or not _dangling(short.text):
        return short
    marked = (*guess.conditions, *guess.exceptions, *guess.timing)
    stop = min((s.start for s in marked if short.end <= s.start < longer.end), default=longer.end)
    if stop < longer.end:
        longer = _until(longer, stop)
    # A longer rule can have swallowed a separate duty or a list. Do not
    # try to trim that text at punctuation inside an amount or reference.
    extra = longer.text[len(short.text.rstrip()) :]
    if not extra[:1].isspace() or len(extra) > WINDOW or _dangling(longer.text):
        return short
    if any(
        t.label or t.text in (".", ";", ":", "?", "!") or t.low in MODALS or "\n\n" in t.gap
        for t in tokenize(extra, rules=True)
    ):
        return short
    return longer


def _with_actors(text: str, norms: list[Norm]) -> list[Norm]:
    """Name the actor of the model's norms that only point back at one.

    In "The Tenant shall keep the garden tidy and will duly pay", the second
    norm has no actor of its own, so it takes the one before it in the sentence.
    """
    if not any(n.rule == "model" for n in norms):
        return norms
    toks = tokenize(text)
    ends = [toks[b - 1].end for _, b in blocks(toks)]
    out: list[Norm] = []
    for n in norms:
        new = n
        last = out[-1] if out else None
        pointing = n.bearer is not None and n.bearer.text.lower() in _PRONOUNS
        if n.rule == "model" and (n.bearer is None or pointing) and last and last.bearer:
            where = bisect_left(ends, n.verb.end)
            together = bisect_left(ends, last.verb.end) == where
            before = text[min(n.trigger.start, n.verb.start) : n.verb.start].lower().split()
            passive = "be" in before or n.action.text.lower().startswith("be ")
            led = text[max(0, n.trigger.start - 20) : n.trigger.start].rstrip().lower()
            relative = led.endswith((" which", " that", " who"))
            passive = passive or relative
            if (together or pointing) and not passive:
                new = replace(n, bearer=last.bearer)
        out.append(new)
    return out


def _pair(norms: tuple[Norm, ...], guesses: list[Guess]) -> dict[int, Guess]:
    """Match each rule's norm with the guess that has its verb, or else its trigger and action."""
    options = []
    first = 0
    order = sorted(range(len(norms)), key=lambda i: norms[i].span.start)
    for i in order:
        n = norms[i]
        while first < len(guesses) and guesses[first].verb[1] < n.span.start - WINDOW:
            first += 1
        for j in range(first, len(guesses)):
            g = guesses[j]
            if g.verb[0] > n.span.end:
                break
            verb = _touch(g.verb, (n.verb.start, n.verb.end))
            trigger = g.trigger is not None and _touch(g.trigger, (n.trigger.start, n.trigger.end))
            inside = _touch(g.verb, (n.action.start, n.action.end))
            if verb or (trigger and inside):
                options.append((2 * verb + trigger, -abs(g.verb[0] - n.verb.start), i, j))
    out: dict[int, Guess] = {}
    used: set[int] = set()
    for _, _, i, j in sorted(options, reverse=True):
        if i not in out and j not in used:
            out[i] = guesses[j]
            used.add(j)
    return out


def _whole(text: str, ranges: list[Range]) -> list[Range]:
    """Join pieces of one condition that lie a word or two apart, and drop stray words."""
    joined: list[Range] = []
    for a, b in ranges:
        if joined and len(between := text[joined[-1][1] : a]) < GAP and not STOP.search(between):
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    return [(a, b) for a, b in joined if len(text[a:b].split()) > 2 or CUE.match(text, a)]


def _spans(text: str, ranges: list[Range]) -> tuple[Span, ...]:
    return tuple(Span(a, b, text[a:b]) for a, b in ranges)


def _around(text: str, spans: list[Span]) -> Span:
    a, b = min(s.start for s in spans), max(s.end for s in spans)
    return Span(a, b, text[a:b])


def _qualifiers(rule: tuple[Span, ...], seen: tuple[Span, ...]) -> tuple[Span, ...]:
    """Keep the whole limit when a model sees only part of it, as in 'not later than'."""
    if not seen or not rule:
        return seen or rule
    return tuple(
        dict.fromkeys(
            next((s for s in rule if s.start <= part.start and part.end <= s.end), part)
            for part in seen
        )
    )


def _with_parts(text: str, norm: Norm, g: Guess) -> Norm:
    seen = _as_norm(text, g)
    # The rule supplies the kind. Its negative must survive a shorter guess
    # ("has the right not to renew"), even if it is outside the model's action.
    trigger = norm.trigger
    if (
        g.trigger
        and _touch(g.trigger, (trigger.start, trigger.end))
        and not _NEGATIVE.search(trigger.text)
        and not _NEGATIVE.search(seen.trigger.text)
    ):
        trigger = seen.trigger
    action = norm.action
    if g.action and _touch(g.verb, g.action) and not _NEGATIVE.search(action.text):
        action = _complete_object(seen, norm.action)
    conditions = _qualifiers(
        tuple(p for p in norm.conditions if _NEGATIVE.search(p.text)), seen.conditions
    )
    new = replace(
        norm,
        trigger=trigger,
        verb=seen.verb,
        action=action,
        bearer=norm.bearer or seen.bearer,
        exceptions=norm.exceptions or seen.exceptions,
        counterparties=seen.counterparties,
        conditions=conditions,
        timing=_qualifiers(norm.timing, seen.timing),
        confidence=seen.confidence,
    )
    spans = [new.trigger, new.verb, new.action, *new.conditions, *new.exceptions, *new.timing]
    return replace(new, span=_around(text, [*spans, *(s for s in (new.bearer, new.subject) if s)]))


def as_norm(text: str, g: Guess) -> Norm:
    """Turn one guess into a norm, as it stands."""
    _check_guess(text, g)
    return _as_norm(text, g)


def _as_norm(text: str, g: Guess) -> Norm:
    verb = _spans(text, [g.verb])[0]
    trigger = _spans(text, [g.trigger or g.verb])[0]
    action = _spans(text, [g.action or g.verb])[0]
    actor = _spans(text, [g.actor])[0] if g.actor else None
    lists = [
        _spans(text, r) for r in (_whole(text, g.conditions), _whole(text, g.exceptions), g.timing)
    ]
    around = [
        trigger,
        verb,
        action,
        *(s for one in lists for s in one),
        *([actor] if actor else []),
    ]
    return Norm(
        id="",
        kind=g.kind,
        span=_around(text, around),
        trigger=trigger,
        verb=verb,
        action=action,
        subject=actor,
        bearer=actor,
        counterparties=_spans(text, g.counterparties),
        conditions=lists[0],
        exceptions=lists[1],
        timing=lists[2],
        rule="model",
        confidence=round(g.score, 2),
    )
