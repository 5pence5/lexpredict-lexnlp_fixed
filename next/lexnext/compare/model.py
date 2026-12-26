"""What a comparison returns. Every statement points at text in one or both versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from lexnext import Span

type Effect = Literal["better", "worse"]
type Status = Literal["matched", "added", "removed"]
type Direction = Literal[
    "increased",
    "decreased",
    "added",
    "removed",
    "strengthened",
    "weakened",
    "broadened",
    "narrowed",
    "changed",
]

SUBSTANTIVE_KINDS = frozenset(
    {
        "amount",
        "unit",
        "percent",
        "number",
        "duration",
        "date",
        "modality",
        "strike",
        "party",
        "scope",
        "condition",
        "exception",
        "standard",
        "law",
        "reference",
        "definition",
        "clause_added",
        "clause_removed",
        "obligation_added",
        "obligation_removed",
        "other",
    }
)
NEUTRAL_KINDS = frozenset(
    {"renumbered", "moved", "renamed", "filled_blank", "heading", "wording", "reference_updated"}
)


@dataclass(frozen=True, slots=True)
class ClauseRef:
    """A clause of one version."""

    label: str | None
    """Its number with parents, such as ``5.1(a)``. ``None`` when it has none."""
    heading: str | None
    start: int
    end: int

    @property
    def name(self) -> str:
        """How to refer to the clause in a sentence."""
        if self.label and self.heading:
            return f"{self.label} ({self.heading})"
        return self.label or self.heading or "unnumbered paragraph"


@dataclass(frozen=True, slots=True)
class ClauseMatch:
    """One clause across the versions. Two on a side means it was split or merged."""

    old: tuple[ClauseRef, ...]
    new: tuple[ClauseRef, ...]
    similarity: float
    """Share of weighted wording in common, 0 to 1. Not a probability."""
    moved: bool = False
    renumbered: bool = False

    @property
    def status(self) -> Status:
        """Whether the clause is in both versions or only one."""
        if self.old and self.new:
            return "matched"
        return "removed" if self.old else "added"


@dataclass(frozen=True, slots=True)
class Change:
    """One difference, with the text behind it on both sides."""

    kind: str
    direction: Direction
    substantive: bool
    old: Span | None
    """Where it is in the old text. ``None`` when nothing there corresponds."""
    new: Span | None
    old_text: str
    new_text: str
    old_value: str | None
    new_value: str | None
    old_clause: ClauseRef | None
    new_clause: ClauseRef | None
    summary: str
    rule: str
    """Which rule decided, so that a surprising answer can be traced."""
    explained: bool = True
    """``False`` when the words differ but no rule knows what that means. A person should read
    it: it may be a real change or only another way to say the same."""
    about: str = ""
    """What a value is for, such as ``liability cap``. Empty when not known."""
    importance: float = 0.0
    """0 to 1, to sort by. An estimate from the kind of change, not a legal opinion."""
    effects: tuple[tuple[str, Effect], ...] = ()
    """Parties that are better or worse off, where the words make that plain."""
    in_practice: str = ""
    """What the change does, in one sentence written by a language model. Empty without one."""
    rating: int | None = None
    """How likely the model finds it that the deal changes, 0 to 9. Not a probability."""
    set_aside: bool = False
    """``True`` when the model takes the change for mere wording. It can be wrong, so the change
    is still ``substantive`` and is listed last."""


@dataclass(frozen=True, slots=True)
class DefinitionImpact:
    """A defined term whose meaning changed, and the clauses that depend on it."""

    term: str
    changes: tuple[Change, ...]
    clauses: tuple[ClauseRef, ...]
    """Clauses of the new version that use the term."""


@dataclass(frozen=True, slots=True)
class Comparison:
    """The result of comparing two versions."""

    old_text: str
    new_text: str
    matches: tuple[ClauseMatch, ...]
    changes: tuple[Change, ...]
    renamed_terms: tuple[tuple[str, str], ...]
    impacts: tuple[DefinitionImpact, ...]

    @property
    def substantive(self) -> tuple[Change, ...]:
        """The changes that alter, or may alter, what the contract means."""
        return tuple(c for c in self.changes if c.substantive)

    def ranked(self, party: str | None = None) -> tuple[Change, ...]:
        """Return the substantive changes with what matters most first.

        Name a party, as the contract does, to put what makes it worse off on top.
        """

        def order(change: Change) -> float:
            effect = {name.lower(): e for name, e in change.effects}.get((party or "").lower())
            weight = {"worse": 0.3, "better": 0.1}.get(effect or "", 0.0)
            if change.rating is None:
                return weight + change.importance
            # The rating tells real changes from wording better, so importance only breaks ties.
            return weight + change.rating / 9 + change.importance / 100 - 10 * change.set_aside

        return tuple(sorted(self.substantive, key=order, reverse=True))

    def grouped(self, party: str | None = None) -> tuple[tuple[Change, ...], ...]:
        """Return ``ranked()`` with the same replacement in many places as one group.

        Only parties and plain words are put together. The same new amount or time limit
        matters in each clause that has it.
        """
        groups: dict[object, list[Change]] = {}
        for change in self.ranked(party):
            words = tuple(" ".join(t.lower().split()) for t in (change.old_text, change.new_text))
            same = (change.rule, words, change.set_aside, change.effects)
            # Words that were only added or only deleted can mean something else in each place.
            alike = all(words) and (change.kind == "party" or not change.explained)
            key = same if alike else (same, change.old, change.new)
            groups.setdefault(key, []).append(change)
        return tuple(tuple(g) for g in groups.values())

    @property
    def set_aside(self) -> tuple[Change, ...]:
        """The part of ``substantive`` that a language model takes for mere wording."""
        return tuple(c for c in self.changes if c.substantive and c.set_aside)

    @property
    def unexplained(self) -> tuple[Change, ...]:
        """The part of ``substantive`` that no rule could explain. Often only rewording."""
        return tuple(c for c in self.changes if c.substantive and not c.explained)

    @property
    def neutral(self) -> tuple[Change, ...]:
        """The differences judged not to alter meaning. Kept so that nothing is hidden."""
        return tuple(c for c in self.changes if not c.substantive)

    def to_dict(self) -> dict[str, Any]:
        """Return plain data for JSON. Positions are code points."""

        def clause(ref: ClauseRef | None) -> dict[str, Any] | None:
            if ref is None:
                return None
            return {
                "label": ref.label,
                "heading": ref.heading,
                "start": ref.start,
                "end": ref.end,
            }

        def side(span: Span | None, text: str, value: str | None, ref: ClauseRef | None) -> Any:
            return {
                "start": span.start if span else None,
                "end": span.end if span else None,
                "text": text,
                "value": value,
                "clause": clause(ref),
            }

        def change(c: Change) -> dict[str, Any]:
            return {
                "kind": c.kind,
                "direction": c.direction,
                "substantive": c.substantive,
                "explained": c.explained,
                "summary": c.summary,
                "old": side(c.old, c.old_text, c.old_value, c.old_clause),
                "new": side(c.new, c.new_text, c.new_value, c.new_clause),
                "rule": c.rule,
                "about": c.about or None,
                "importance": c.importance,
                "effects": dict(c.effects),
                "in_practice": c.in_practice or None,
                "rating": c.rating,
                "set_aside": c.set_aside,
            }

        return {
            "schema": "comparison/1",
            "offset_unit": "codepoint",
            "matches": [
                {
                    "status": m.status,
                    "old": [clause(r) for r in m.old],
                    "new": [clause(r) for r in m.new],
                    "similarity": round(m.similarity, 4),
                    "moved": m.moved,
                    "renumbered": m.renumbered,
                }
                for m in self.matches
            ],
            "changes": [change(c) for c in self.changes],
            "renamed_terms": [list(pair) for pair in self.renamed_terms],
            "impacts": [
                {
                    "term": i.term,
                    "changes": [self.changes.index(c) for c in i.changes],
                    "clauses": [clause(r) for r in i.clauses],
                }
                for i in self.impacts
            ],
        }
