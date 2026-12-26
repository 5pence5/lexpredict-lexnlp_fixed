"""Says how much a change matters and which party it helps.

Both are estimates from the words nearby. They put a list in a useful order and
do not replace reading it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import replace

from lexnext import Extraction
from lexnext.compare.model import Change, Effect

_WEIGHT = {
    "modality": 0.85,
    "strike": 0.8,
    "party": 0.85,
    "amount": 0.8,
    "unit": 0.8,
    "obligation_added": 0.8,
    "obligation_removed": 0.8,
    "percent": 0.75,
    "clause_added": 0.75,
    "clause_removed": 0.75,
    "law": 0.7,
    "exception": 0.7,
    "duration": 0.65,
    "condition": 0.6,
    "definition": 0.6,
    "standard": 0.6,
    "reference": 0.5,
    "number": 0.5,
    "scope": 0.5,
    "date": 0.4,
    "other": 0.45,
}
_ABOUT = {"liability cap": 0.95, "notice period": 0.7, "cure period": 0.7, "payment period": 0.7}
_UNEXPLAINED = 0.6
_CALM = 0.5
_SIDE_MATTER = re.compile(r"(?i)https?://|www\.|@|\bwhereas\b|\bp\.?o\.? box\b|\bfax\b|\battn\b")
_MODAL = re.compile(
    r"(?i)\b(?P<ban>(?:shall|will|may|must) not|cannot)\b|\b(?P<duty>shall|will|must|agrees? to)\b"
    r"|\b(?P<right>may|is entitled to|has the right to)\b"
)
_NORM_KINDS = {"obligation": "duty", "prohibition": "ban", "permission": "right"}
_STOP = re.compile(r"[.;](?=\s)|\n\s*\n")
_OWED = frozenset({"fee", "royalty", "commission", "interest rate", "insurance cover", ""})
_PLAIN = 400
"""Longer passages do too many things at once to say whom they help."""
_GAINS = re.compile(
    r"(?i)\s+(?:(?:also|not|then)\s+)*(?:be\s+(?:eligible|entitled|paid|reimbursed|liable|"
    r"responsible for no)|receive|have|exceed|prevail|apply|own|retain)\b"
)
_THINGS = re.compile(
    r"(?i)\b(?:contents?|materials?|terms?|notes?|data|agreements?|indemnification|services?|"
    r"products?|dates?|information|fees?|property|policy|licen[cs]e|affiliates?|closing)$"
)
_FLIP: dict[Effect, Effect] = {"better": "worse", "worse": "better"}


class Reader:
    """Reads who is bound where in one version."""

    def __init__(
        self, text: str, parties: Iterable[str], facts: Sequence[Extraction[object]] = ()
    ) -> None:
        self.text = text
        people = {p for p in parties if not _THINGS.search(p)}
        self.parties = tuple(sorted(people, key=lambda p: (-len(p), p)))
        names = "|".join(re.escape(p) for p in self.parties)
        self._name = re.compile(rf"\b(?:{names})\b", re.IGNORECASE) if names else None
        self._shown = {p.lower(): p for p in self.parties}
        self._norms = [f for f in facts if f.kind in _NORM_KINDS]
        self._facts = [f for f in facts if f.kind not in _NORM_KINDS]

    def sentence(self, start: int, end: int) -> tuple[int, int]:
        """Return the sentence around a passage."""
        low = max(0, start - 600)
        first = max((m.end() for m in _STOP.finditer(self.text, low, start)), default=low)
        stop = _STOP.search(self.text, end, min(len(self.text), end + 600))
        return first, stop.start() if stop else min(len(self.text), end + 600)

    def named(self, start: int, end: int) -> list[str]:
        """Return the parties named in a passage, in order."""
        if self._name is None:
            return []
        found = self._name.finditer(self.text, start, end)
        return [self._shown[m[0].lower()] for m in found]

    def norm(self, start: int, end: int) -> tuple[str, str] | None:
        """Return the party that acts and whether it has a duty, a ban or a right."""
        around = [f for f in self._norms if f.start < end and start < f.end]
        for fact in sorted(around, key=lambda f: f.end - f.start):
            who = getattr(fact.value, "actor", None)
            name = (
                self._shown.get(re.sub(r"(?i)^(?:the|such)\s+", "", who).lower()) if who else None
            )
            if name:
                return name, _NORM_KINDS[fact.kind]
        first, last = self.sentence(start, end)
        modals = list(_MODAL.finditer(self.text, first, last))
        # The verb of duty in front of the passage rules it, or else the first one after its start.
        ahead = [m for m in modals if m.start() < end]
        modal = ahead[-1] if ahead else next(iter(modals), None)
        if modal is None:
            return None
        subjects = self.named(first, modal.start())
        near = self.text[max(first, modal.start() - 40) : modal.start()]
        if not subjects or re.search(r"(?i)\b(?:either|each|neither|both|any) part", near):
            return None
        return subjects[-1], str(modal.lastgroup)

    def purpose(self, start: int, end: int) -> str:
        """Return what an extractor says a value is for, such as "liability"."""
        for fact in self._facts:
            if fact.start <= start and end <= fact.end:
                found = dict(fact.attributes).get("purpose") or getattr(fact.value, "role", None)
                if isinstance(found, str) and found not in {"other", "performance"}:
                    return _PURPOSES.get(found, found)
        return ""


_PURPOSES = {
    "liability": "liability cap",
    "cure": "cure period",
    "notice": "notice period",
    "payment": "payment period",
    "interest": "interest rate",
    "insurance": "insurance cover",
}


def assess(change: Change, old: Reader, new: Reader) -> Change:
    """Return the change with its importance, its purpose and its effect on each party."""
    about = change.about
    for reader, span in ((new, change.new), (old, change.old)):
        if span and change.kind in {"amount", "percent", "duration", "number"}:
            about = about or reader.purpose(span.start, span.end)
    change = replace(change, about=about)
    return replace(change, importance=_importance(change), effects=_effects(change, old, new))


def _importance(change: Change) -> float:
    if not change.substantive:
        return 0.0
    weight = max(_WEIGHT.get(change.kind, 0.5), _ABOUT.get(change.about, 0.0))
    words = f"{change.old_text} {change.new_text}"
    if change.kind.startswith("clause_") and not _MODAL.search(words):
        weight = 0.45
    if not change.explained:
        weight *= _UNEXPLAINED * (1.2 if _MODAL.search(words) else 1.0)
    if _SIDE_MATTER.search(words):
        weight *= _CALM
    grown = _ratio(change)
    if grown:
        weight += 0.03 * min(3.0, abs(math.log2(grown)))
    return round(min(weight, 1.0), 2)


def _ratio(change: Change) -> float | None:
    if change.kind in {"date", "unit"}:
        return None
    found = []
    for value in (change.old_value, change.new_value):
        number = re.search(r"\d[\d,]*(?:\.\d+)?", value or "")
        found.append(float(number[0].replace(",", "")) if number else 0.0)
    return found[1] / found[0] if all(found) else None


def _effects(change: Change, old: Reader, new: Reader) -> tuple[tuple[str, Effect], ...]:
    if not change.substantive or change.kind == "strike":
        return ()
    found = _effect(change, old, new)
    if found is None:
        return ()
    who, effect = found
    others = [p for p in new.parties if p != who]
    result: list[tuple[str, Effect]] = [(who, effect)]
    if len(others) == 1:
        result.append((others[0], _FLIP[effect]))
    return tuple(result)


def _effect(change: Change, old: Reader, new: Reader) -> tuple[str, Effect] | None:
    reader, span = (new, change.new) if change.new else (old, change.old)
    if span is None:
        return None
    norm = reader.norm(span.start, span.end)
    way = {"increased": 1, "decreased": -1}.get(change.direction, 0)

    def pick(good: bool, who: str) -> tuple[str, Effect]:
        return who, "better" if good else "worse"

    if change.about == "liability cap" and way:
        first, last = reader.sentence(span.start, span.end)
        text = reader.text[first:last]
        holder = re.search(r"(?i)liabilit\w* of (?:the )?|liabilit\w*|liable", text)
        if holder is None:
            return None
        after = reader.named(first + holder.end(), first + holder.end() + 40)
        before = reader.named(first, first + holder.start())
        owner = after[:1] if holder[0].lower().endswith(("of ", "the ")) else before[-1:]
        return pick(way < 0, owner[0]) if owner else None
    if norm is None:
        return None
    who, force = norm
    if change.kind in {"amount", "percent"} and way and change.about in _OWED:
        return pick((way > 0) == (force == "right"), who) if force != "ban" else None
    if change.kind == "duration" and way:
        if change.about in {"payment period", "cure period"} and force == "duty":
            return pick(way > 0, who)
        if change.about == "notice period" and force == "right":
            return pick(way < 0, who)
        return pick(way < 0, who) if change.about == "non-compete period" else None
    if change.rule == "modality.swap" and change.direction in {"strengthened", "weakened"}:
        return pick(change.direction == "weakened", who)
    if change.rule == "standard.efforts" and change.direction in {"strengthened", "weakened"}:
        return pick(change.direction == "weakened", who)
    if change.rule == "party.replaced" and change.old:
        follows = _MODAL.match(new.text[span.end : span.end + 25].lstrip())
        gone = old.named(change.old.start, change.old.end)
        if follows and gone and who in new.named(span.start, span.end):
            return pick(force == "right", who)
        return None
    added = change.kind in {"obligation_added", "clause_added"}
    if added or change.kind in {"obligation_removed", "clause_removed"}:
        modals = list(_MODAL.finditer(reader.text, span.start, span.end))
        if len(modals) != 1 or span.end - span.start > _PLAIN:
            return None
        named = reader.named(max(span.start, modals[0].start() - 30), modals[0].start())
        directly = named and reader.text[: modals[0].start()].rstrip().endswith(
            (named[-1], named[-1].upper())
        )
        if not directly or _GAINS.match(reader.text, modals[0].end()):
            return None
        return pick((modals[0].lastgroup == "right") == added, named[-1])
    return None
