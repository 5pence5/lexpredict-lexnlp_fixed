# SPDX-License-Identifier: MIT
"""The values of the ``contract`` kinds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lexnext import DateValue, DurationValue


@dataclass(frozen=True, slots=True)
class LawValue:
    """A law that governs the contract."""

    name: str | None
    """The place as written, such as ``New York``. ``None`` when the contract leaves it blank."""
    code: str | None = None
    """ISO 3166, such as ``US-NY`` or ``GB-ENG``. ``None`` when the place is not in the list."""


@dataclass(frozen=True, slots=True)
class EndValue:
    """When the contract's first term ends."""

    outcome: Literal["date", "open", "event", "length", "blank"]
    """``date``: on a known day. ``open``: it runs until somebody ends it. ``event``: when
    something happens. ``length``: the length is known but not the day it starts. ``blank``: a gap
    in a draft."""
    date: DateValue | None = None
    length: DurationValue | None = None
    start: DateValue | None = None
    """The day the length was counted from."""


@dataclass(frozen=True, slots=True)
class RenewalValue:
    """Whether and how the contract goes on after its first term."""

    how: Literal["automatic", "optional", "agreed", "none"]
    """``automatic``: unless somebody stops it. ``optional``: a party may choose it. ``agreed``:
    both must want it. ``none``: the contract says that it does not renew."""
    length: DurationValue | None = None
    repeats: bool = False
    """Whether it can renew more than once."""
