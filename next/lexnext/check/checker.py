"""Ask a second model whether the text bears a statement out."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, NamedTuple, Protocol, runtime_checkable

from .claims import Claim, claim, marked_words, shared_passages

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


@runtime_checkable
class SharedReader(Protocol):
    """A model that can also read one passage for several statements, which is faster."""

    def read_shared(
        self, passage: str, asked: Sequence[tuple[str, str]]
    ) -> Sequence[Reading | None]:
        """Return one reading for each pair of marked words and statement, in the same order.

        The n-th statement is about the words marked ``<<n:`` ... ``>>`` in the passage.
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


SHARED_LIMITS: Final = Limits(reject=0.8)
"""The same when each clause is read once for all its facts, where scores run a little higher.
Set on 198 facts from training contracts."""


@dataclass(frozen=True, slots=True)
class CheckedFind:
    """A find with the statement that was checked and the answer."""

    find: Any
    claim: Claim
    verdict: Verdict


class Checker:
    """Check claims with a model that did not make them.

    ``limits`` holds the lines for each kind of claim. A kind without its own
    uses the entry ``"*"``, or else the default.

    With ``shared``, ``check_finds`` reads each clause once for all the facts in it. That is
    about two and a half times faster, tells right from wrong about as well, and doubts a few
    more right facts. The model must be a ``SharedReader``.
    """

    def __init__(
        self,
        model: SupportModel,
        limits: Mapping[str, Limits] | None = None,
        *,
        shared: bool = False,
    ) -> None:
        if shared and not isinstance(model, SharedReader):
            msg = f"{type(model).__name__} can't read one passage for several facts"
            raise TypeError(msg)
        self.model = model
        self.limits = dict(limits or {})
        self.shared = shared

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
        verdicts = self._check_shared(said, text) if self.shared else self.check(c for _, c in said)
        for (find, c), verdict in zip(said, verdicts, strict=True):
            yield CheckedFind(find, c, verdict)

    def _check_shared(self, said: Sequence[tuple[Any, Claim]], text: str) -> list[Verdict]:
        assert isinstance(self.model, SharedReader)  # noqa: S101
        verdicts: dict[int, Verdict] = {}
        finds = [find for find, _ in said]
        for places, passage in shared_passages(finds, text):
            asked = [(marked_words(finds[n], text), said[n][1].statement) for n in places]
            for n, reading in zip(places, self.model.read_shared(passage, asked), strict=True):
                verdicts[n] = self._judge(said[n][1], reading, SHARED_LIMITS)
        return [verdicts[n] for n in range(len(said))]

    def _judge(
        self, made: Claim, reading: Reading | None, default: Limits = DEFAULT_LIMITS
    ) -> Verdict:
        if reading is None:
            return Verdict("open", None, None)
        reading = Reading(*reading)
        limits = self.limits.get(made.kind) or self.limits.get("*") or default
        support: Support = "supported"
        # Written so that a score that is not a number is never called supported.
        if not reading.supported >= limits.reject:
            lost = reading.open + reading.contradicted
            against = lost > 0 and reading.contradicted / lost > limits.contradict
            support = "contradicted" if against else "open"
        return Verdict(support, reading.supported, reading)
