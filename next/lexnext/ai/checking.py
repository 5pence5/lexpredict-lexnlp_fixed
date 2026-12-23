"""Let something other than a language model check whether quotes support an answer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from lexnext.ai.prompts import Claim


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a check thinks of one claim."""

    support: Literal["yes", "no", "unclear"]
    """``yes`` keeps the answer, ``unclear`` gives ``check_the_text``, ``no`` withholds it."""
    reason: str | None = None
    score: float | None = None
    """From 0 to 1, if the check has one. It is not a measured probability."""


class SupportCheck(Protocol):
    """Decides whether quotes support what is said. Must run on this machine and send nothing."""

    def check(self, claims: Sequence[Claim]) -> Sequence[Verdict]:
        """Return one verdict for each claim. Names may have been replaced by stand-ins."""
        ...
