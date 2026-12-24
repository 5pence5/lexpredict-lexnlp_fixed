# SPDX-License-Identifier: MIT
"""Finding words that follow one another at a distance, in time that grows with the text.

One regular expression with several long gaps tries every combination of them. This looks for
each step once and joins it to the nearest earlier one.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

SENTENCE_END: Final = re.compile(r";|\.(?!\w)")
"""A semicolon or a full stop, but not the dot in ``example.com``."""


@dataclass(frozen=True, slots=True)
class Step:
    """Words to look for, and what may stand between them and the step before."""

    words: re.Pattern[str]
    gap: int = 0
    """The most characters in between."""
    breaks: re.Pattern[str] = SENTENCE_END
    """What may not stand in between."""


def find_chain(text: str, start: int, end: int, steps: Sequence[Step]) -> tuple[int, int] | None:
    """Return where the first run of ``steps`` begins and ends."""
    found = [(m.start(), m.end()) for m in steps[0].words.finditer(text, start, end)]
    for step in steps[1:]:
        joined: list[tuple[int, int]] = []
        at = 0
        for m in step.words.finditer(text, start, end) if found else ():
            while at < len(found) and found[at][1] <= m.start():
                at += 1
            if at == 0:
                continue
            begin, stop = found[at - 1]
            if m.start() - stop <= step.gap and not step.breaks.search(text, stop, m.start()):
                joined.append((begin, m.end()))
        found = joined
    return found[0] if found else None
