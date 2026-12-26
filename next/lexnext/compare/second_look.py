"""Has a language model read each reported change again.

The rules find where two versions differ. They cannot always tell whether other
words mean the same. A model reads each change with the text around it, says in
one sentence what it does in practice, and rates how likely it alters the deal.

A low rating never removes a change. It sets the change aside, so that a reader
sees it last and can still check it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from lexnext.ai.errors import ModelError
from lexnext.ai.models import Request
from lexnext.ai.stated import (
    readings_date,
    readings_duration,
    readings_money,
    readings_number,
    readings_percent,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from lexnext.ai.models import Model
    from lexnext.compare.model import Change, ClauseRef, Comparison
    from lexnext.core.model import Span

SYSTEM: Final = """\
You are a careful contract lawyer who compares two versions of a contract for a client. The \
words that differ stand in [[double brackets]]. If one version has no brackets, words were \
only added or only removed.

First write "effect": one plain sentence of at most 25 words that says what the difference \
does in practice, for example who must now do what, or who gets more or less. If it does \
nothing, say "No practical effect" and why in a few words. Say only what the two passages \
show.

Then give "verdict", a whole number from 0 to 9: how likely it is that the difference \
changes the deal, meaning a right, duty, party, price, amount, time, scope, condition, \
exception, remedy, risk, law, or which clause a reference leads to.
0 = certainly only wording: a renamed term, a synonym, spelling, style, order, layout or \
numbering.
3 = probably only wording. 7 = probably changes the deal. 9 = certainly changes the deal.
If you are not sure, do not go below 4."""

_EFFECT_LIMIT = 220
SCHEMA: Final = {
    "type": "object",
    "properties": {
        "effect": {"type": "string", "maxLength": _EFFECT_LIMIT},
        "verdict": {"type": "integer", "minimum": 0, "maximum": 9},
    },
    "required": ["effect", "verdict"],
    "additionalProperties": False,
}
HIGHEST: Final = 9
_BEFORE, _AFTER, _LONGEST, _CLAUSE = 350, 250, 900, 700
_OUTPUT_TOKENS = 160
_BREAK = re.compile(r"[.;]\s+(?=[A-Z(])|\n\s*\n")
_STOP = re.compile(r"\.\s+(?=[A-Z(])|\n\s*\n")
_FIGURE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_MONEY_BEFORE = re.compile(r"(?i)(?:[$£€¥₹]|\b(?:USD|GBP|EUR|CAD|AUD|CHF))\s*[-\u2212]?\s*$")
_UNIT_AFTER = re.compile(r"(?i)\s*(?:%|(?:per\s?cent|dollars?|euros?|pounds?)\b)")


@dataclass(frozen=True, slots=True)
class SecondLook:
    """Reads each substantive wording change again with a model.

    Strikes and edits too long for the passage stay unrated because the
    model cannot see the entire difference.

    Args:
        model: Any model of :mod:`lexnext.ai`. Text leaves this machine only if
            the model was built to allow that.
        aside: Changes rated this low or lower are set aside.
        progress: Called after each change with how many are done and how many
            there are.
    """

    model: Model
    aside: int = 2
    progress: Callable[[int, int], None] | None = None

    def __post_init__(self) -> None:
        """Refuse a limit that would set everything aside."""
        if type(self.aside) is not int or not 0 <= self.aside < HIGHEST:
            msg = f"aside must be from 0 to {HIGHEST - 1}"
            raise ValueError(msg)

    def __call__(self, comparison: Comparison) -> Comparison:
        """Return the comparison with a sentence and rating for each usable answer."""
        waiting = len(comparison.substantive)
        looked: dict[int, Change] = {}
        for done, change in enumerate(comparison.substantive, 1):
            looked[id(change)] = self._look(comparison, change)
            if self.progress:
                self.progress(done, waiting)
        return replace(
            comparison,
            changes=tuple(looked.get(id(c), c) for c in comparison.changes),
            impacts=tuple(
                replace(i, changes=tuple(looked.get(id(c), c) for c in i.changes))
                for i in comparison.impacts
            ),
        )

    def _look(self, comparison: Comparison, change: Change) -> Change:
        if change.kind == "strike" or any(
            span and len(span) > _LONGEST for span in (change.old, change.new)
        ):
            return change
        before, after = passages(comparison, change)
        request = Request(
            system=SYSTEM,
            document=f"OLD VERSION:\n{before or '(nothing)'}",
            task=f"NEW VERSION:\n{after or '(nothing)'}",
            schema=SCHEMA,
            max_output_tokens=_OUTPUT_TOKENS,
        )
        try:
            reply = self.model.generate(request)
        except ModelError as error:
            if error.fatal:
                raise
            return change
        found = _read(reply.text) if reply.finish == "done" else None
        if found is None:
            return change
        effect, rating = found
        if not _supported(effect, before, after):
            # A sentence that made up a figure must never put the change aside.
            if rating <= self.aside:
                return change
            effect = ""
        return replace(change, in_practice=effect, rating=rating, set_aside=rating <= self.aside)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate field in model reply")
    return values


def _read(text: str) -> tuple[str, int] | None:
    try:
        data = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.keys() != {"effect", "verdict"}:
        return None
    effect, rating = data.get("effect"), data.get("verdict")
    if not isinstance(effect, str) or type(rating) is not int or not 0 <= rating <= HIGHEST:
        return None
    if (
        not effect.strip()
        or len(effect) > _EFFECT_LIMIT
        or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", effect)
    ):
        return None
    return " ".join(effect.split()), rating


def _figures(text: str) -> set[str]:
    found = set()
    for match in _FIGURE.finditer(text):
        figure = match[0].replace(",", "")
        # €20.00 can be written €20. Section 1.20 cannot be shortened to 1.2.
        if "." in figure and (
            _MONEY_BEFORE.search(text[max(0, match.start() - 16) : match.start()])
            or _UNIT_AFTER.match(text, match.end())
        ):
            figure = figure.rstrip("0").rstrip(".")
        found.add(figure)
    return found


def _supported(effect: str, before: str, after: str) -> bool:
    """Check whole figures on each side, so 30 days cannot support $30 or 30%."""
    old, new = (s.replace("[[", "").replace("]]", "") for s in (before, after))
    if not _figures(effect) <= _figures(old) | _figures(new):
        return False
    for read in (
        readings_money,
        readings_percent,
        readings_duration,
        readings_date,
        readings_number,
    ):
        claims = read(effect)
        if claims and not claims <= read(old) | read(new):
            return False
    return True


def passages(comparison: Comparison, change: Change) -> tuple[str, str]:
    """Return a change as it stands in both versions, with the words that differ in [[ ]]."""
    old = _passage(comparison.old_text, change.old, change.old_clause)
    new = _passage(comparison.new_text, change.new, change.new_clause)
    if old is None and change.new is not None:
        old = _opposite(comparison.new_text, change.new, comparison.old_text, change.old_clause)
    if new is None and change.old is not None:
        new = _opposite(comparison.old_text, change.old, comparison.new_text, change.new_clause)
    return old or "", new or ""


def _passage(text: str, span: Span | None, clause: ClauseRef | None) -> str | None:
    if span is None:
        return None
    low, high = max(0, span.start - _BEFORE), min(len(text), span.end + _AFTER)
    if clause:
        low = max(low, min(clause.start, span.start))
        high = min(high, max(clause.end, span.end))
    tail = text[span.end : high]
    stop = _STOP.search(tail)
    words = text[span.start : span.end]
    if len(words) > _LONGEST:
        words = f"{words[:_LONGEST]} ..."
    head = _sentences(text[low : span.start])
    return " ".join(f"{head}[[{words}]]{tail[: stop.start() + 1] if stop else tail}".split())


def _sentences(text: str) -> str:
    """Keep only the sentence at the end of a text and the one before it."""
    breaks = list(_BREAK.finditer(text))
    return text[breaks[-2].end() :] if len(breaks) > 1 else text


def _opposite(text: str, span: Span, other: str, clause: ClauseRef | None) -> str:
    """Return the text around the place where words would stand that only one version has."""
    if clause is None:
        return ""
    whole = other[clause.start : clause.end]
    before = re.findall(r"\w+", text[max(0, span.start - 80) : span.start])[-4:]
    after = re.findall(r"\w+", text[span.end : span.end + 80])[:4]
    for words, behind in (
        (before, True),
        (before[-3:], True),
        (after, False),
        (after[:3], False),
        (before[-2:], True),
    ):
        if len(words) < 2:
            continue
        found = re.search(r"\W+".join(map(re.escape, words)), whole)
        if found:
            at = found.end() if behind else found.start()
            head = _sentences(whole[max(0, at - _BEFORE) : at])
            return " ".join((head + whole[at : at + _BEFORE]).split())
    return " ".join(whole[:_CLAUSE].split())
