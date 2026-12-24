# SPDX-License-Identifier: MIT
"""Let a small language model read an instruction that the rules could not follow.

The model never writes any wording. It points at words: which words of the
clause go, and which words of the amendment come in their place. Code then looks
those words up. The change is made only if

* the model points at the same places when it is asked twice, in different ways,
* every place it points at is there exactly once,
* the new wording stands in the amendment word for word.

Otherwise the instruction stays on the list of open points, as before.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

from .facts import Range

type Kind = Literal["replace", "delete", "insert"]


@dataclass(frozen=True, slots=True)
class Puzzle:
    """An instruction, the wording it speaks of, and the part of the contract it may change."""

    amendment: str  # from the instruction on
    clause: str
    label: str
    new: Range | None = None  # in ``amendment``, if the rules found the new wording


@dataclass(frozen=True, slots=True)
class Pointed:
    """What the model pointed at, as places in the two texts of the puzzle."""

    kind: Kind
    old: Range  # empty for words that are only added
    new: Range | None


type Helper = Callable[[Puzzle], Pointed | None]


class Asks(Protocol):
    """A model that answers in JSON, such as ``lexnext.ai``'s ``OpenAICompatible``."""

    def __call__(self, system: str, text: str, schema: dict[str, Any], limit: int) -> str:
        """Return the reply as text."""
        ...


_SYSTEM: Final = (
    "You help a lawyer carry out one instruction from a contract amendment. "
    "You never write new words. You only copy words exactly as they stand in the texts, "
    "with the same spelling and punctuation. "
    "If the instruction does not change the clause you are shown, or you are not sure "
    "which words it means, answer with kind none."
)
_FIELDS: Final = (
    "Answer in JSON.\n"
    "kind: replace (words of the CLAUSE go and others come in their place), delete (words go), "
    "insert (words are only added), or none.\n"
    "old_start: for replace and delete, the first 4 to 10 words of the CLAUSE that go.\n"
    "old_end: the last 4 to 10 words of the CLAUSE that go. If few words go, give all of them "
    "in both fields.\n"
    "after: for insert, the 4 to 10 words of the CLAUSE right before the place where the new "
    "words come.\n"
)
_NEW: Final = (
    "new_start: the first 4 to 10 words of the new wording, copied from the INSTRUCTION, "
    "without its quotation marks. Do not start with the words that give the order.\n"
    "new_end: the last 4 to 10 words of the new wording. If it is short, give all of it in both "
    "fields.\n"
)
_MOST: Final = 7000
_LEAST: Final = 3


class AskModel:
    """Asks a model twice and checks what it points at."""

    def __init__(self, ask: Asks) -> None:
        self._ask = ask

    def __call__(self, puzzle: Puzzle) -> Pointed | None:
        """Return the change, or ``None`` when there is any doubt."""
        if not puzzle.clause.strip() or len(puzzle.clause) + len(puzzle.amendment) > _MOST:
            return None
        first = self._once(puzzle, clause_first=False)
        if first is None:
            return None
        return first if self._once(puzzle, clause_first=True) == first else None

    def _once(self, p: Puzzle, *, clause_first: bool) -> Pointed | None:
        shown = p.amendment
        if p.new is not None:
            shown = p.amendment[: p.new[1]]
        clause = f"CLAUSE ({p.label}) as it is now:\n<<<\n{p.clause}\n>>>"
        order = f"INSTRUCTION from the amendment:\n<<<\n{shown}\n>>>"
        parts = [clause, order] if clause_first else [order, clause]
        names = ["kind", "old_start", "old_end", "after"]
        if p.new is None:
            names += ["new_start", "new_end"]
        schema = {
            "type": "object",
            "properties": {
                n: {"type": "string"}
                if n != "kind"
                else {"enum": ["replace", "delete", "insert", "none"]}
                for n in names
            },
            "required": names,
            "additionalProperties": False,
        }
        fields = _FIELDS + (_NEW if p.new is None else "")
        reply = self._ask(_SYSTEM, "\n\n".join([fields, *parts]), schema, 400)
        try:
            said = json.loads(reply)
        except ValueError:
            return None
        return check(p, said) if isinstance(said, dict) else None


def check(p: Puzzle, said: dict[str, Any]) -> Pointed | None:
    """Look up the words a model gave. Return ``None`` unless each is there exactly once."""
    kind = said.get("kind")
    old: Range | None
    if kind in {"replace", "delete"}:
        old = _between(p.clause, said.get("old_start"), said.get("old_end"))
    elif kind == "insert":
        at = _only(p.clause, said.get("after"))
        old = (at[1], at[1]) if at else None
    else:
        return None
    if old is None:
        return None
    new = None
    if kind != "delete":
        new = p.new or _between(p.amendment, said.get("new_start"), said.get("new_end"))
        if new is None:
            return None
    return Pointed(kind, old, new)


def _between(text: str, start: object, end: object) -> Range | None:
    first, last = _only(text, start), _only(text, end)
    if first is None or last is None or last[1] < first[1] or last[0] < first[0]:
        return None
    return first[0], last[1]


def _only(text: str, words: object) -> Range | None:
    """Find words that are in the text exactly once, whatever their spacing and quotation marks."""
    if not isinstance(words, str):
        return None
    tokens = re.findall(r"\w+|[^\w\s]", words)
    if not any(t[0].isalnum() for t in tokens):
        return None
    quote = "[\"'\u201c\u201d\u2018\u2019`]"
    body = r"\s*".join(quote if re.fullmatch(quote, t) else re.escape(t) for t in tokens)
    before = r"(?<!\w)" if tokens[0][0].isalnum() else ""
    after = r"(?!\w)" if tokens[-1][-1].isalnum() else ""
    found = [m.span() for m in re.finditer(before + body + after, text)]
    return found[0] if len(found) == 1 else None
