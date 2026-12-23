"""Ask a second model whether the text bears a statement out."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, NamedTuple, Protocol

from .claims import Claim, claim

type Support = Literal["supported", "contradicted", "open"]


class Reading(NamedTuple):
    """How a model splits its belief between the three answers. The three add up to 1."""

    supported: float
    open: float
    contradicted: float


class SupportModel(Protocol):
    """Anything that can read a passage and a statement together."""

    def read(self, pairs: Sequence[tuple[str, str]]) -> Sequence[Reading | None]:
        """Return one reading for each pair of passage and statement, in the same order.

        None stands for a pair the model could not read, because it is too long for it.
        """


@dataclass(frozen=True, slots=True)
class Verdict:
    """What the second model makes of one claim."""

    support: Support
    score: float | None
    """The model's own number for "supported", from 0 to 1. It is not a measured probability."""
    reading: Reading | None
    """None when the text was too long for the model. Such a claim is "open"."""


@dataclass(frozen=True, slots=True)
class Limits:
    """Where to draw the lines for one kind of fact."""

    reject: float
    """A claim that scores lower than this is not called supported."""
    contradict: float = 0.5
    """A rejected claim is called contradicted when more than this share of the rest says so."""


DEFAULT_LIMITS: Final = Limits(reject=0.7)
"""Set on 230 facts from training contracts, with the model the README names. There it lost 5%
of the right facts."""


@dataclass(frozen=True, slots=True)
class CheckedFind:
    """A find with the statement that was checked and the answer."""

    find: Any
    claim: Claim
    verdict: Verdict


class Checker:
    """Check claims with a model that did not make them.

    ``limits`` holds the lines for each kind of claim. A kind without its own
    uses the entry ``"*"``, or else ``DEFAULT_LIMITS``.
    """

    def __init__(self, model: SupportModel, limits: Mapping[str, Limits] | None = None) -> None:
        self.model = model
        self.limits = dict(limits or {})

    def check(self, claims: Iterable[Claim]) -> list[Verdict]:
        """Return one verdict for each claim, in the same order."""
        claims = list(claims)
        if not claims:
            return []
        readings = self.model.read([(c.passage, c.statement) for c in claims])
        return [self._judge(c, r) for c, r in zip(claims, readings, strict=True)]

    def check_finds(self, finds: Iterable[Any], text: str) -> Iterator[CheckedFind]:
        """Check finds against the text they came from.

        Finds of a kind that has no wording yet are left out, not passed.
        """
        said = [(find, c) for find in finds if (c := claim(find, text)) is not None]
        verdicts = self.check(c for _, c in said)
        for (find, c), verdict in zip(said, verdicts, strict=True):
            yield CheckedFind(find, c, verdict)

    def _judge(self, made: Claim, reading: Reading | None) -> Verdict:
        if reading is None:
            return Verdict("open", None, None)
        reading = Reading(*reading)
        limits = self.limits.get(made.kind) or self.limits.get("*") or DEFAULT_LIMITS
        support: Support = "supported"
        # Written so that a score that is not a number is never called supported.
        if not reading.supported >= limits.reject:
            lost = reading.open + reading.contradicted
            against = lost > 0 and reading.contradicted / lost > limits.contradict
            support = "contradicted" if against else "open"
        return Verdict(support, reading.supported, reading)
