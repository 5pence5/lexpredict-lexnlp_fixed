# SPDX-License-Identifier: MIT
"""Lets a second model decide which finds a person should check."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from lexnext import Extraction


class _Verdict(Protocol):
    @property
    def support(self) -> str: ...


class _Checked(Protocol):
    @property
    def find(self) -> Any: ...

    @property
    def verdict(self) -> _Verdict: ...


type Check = Callable[[Sequence[Extraction[Any]], str], Iterable[_Checked]]
"""Reads finds beside their text, such as ``Checker.check_finds`` in ``lexnext.check``.

It may leave out finds it cannot judge."""


@dataclass(frozen=True, slots=True)
class Looked:
    """A find and whether a person should check it."""

    find: Extraction[Any]
    doubtful: bool | None
    """``None`` means that nothing is known: it was not checked and has no mark of its own."""
    support: str | None = None
    """The second model's answer, or ``None`` when it did not judge this find."""


def second_look(
    finds: Iterable[Extraction[Any]],
    text: str,
    check: Check,
    *,
    most: int | None = None,
) -> list[Looked]:
    """Return every find, in the same order, with the second model's word on it.

    Its answer replaces the find's own ``doubtful`` mark, in both directions.
    Finds it did not judge keep their mark. ``most`` limits how many it reads:
    finds without a ``raw_score`` first, then those with the lowest.
    """
    if most is not None and most < 0:
        raise ValueError("most must not be negative")
    finds = list(finds)
    asked = finds if most is None else sorted(finds, key=_score)[:most]
    said = {id(c.find): c.verdict.support for c in check(asked, text)} if asked else {}
    return [_looked(find, said.get(id(find))) for find in finds]


def _score(find: Extraction[Any]) -> float:
    return float("-inf") if find.raw_score is None else find.raw_score


def _looked(find: Extraction[Any], support: str | None) -> Looked:
    if support is not None:
        return Looked(find, support != "supported", support)
    mark = find.attribute("doubtful")
    return Looked(find, mark if isinstance(mark, bool) else None)
