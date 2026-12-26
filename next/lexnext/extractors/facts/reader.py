# SPDX-License-Identifier: MIT
"""Runs the facts model over a whole contract and gathers what it marks."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from lexnext.core.document import Intervals
from lexnext.extractors.deadlines.finds import FindRelation, TimeFind
from lexnext.models import ModelFileError, open_model

from .decode import Form, Range, Stretch, forms, same_party, softmax, stretches

NETWORK: Final = "encoder"
RELATIONS: Final[tuple[FindRelation, ...]] = (
    "within",
    "before",
    "after",
    "by",
    "on",
    "at_least_before",
    "during",
    "until",
)
ROLES: Final = ("other", "agreement", "effective", "expiry", "signature")
"""What a date is for: when the contract was made, starts, ends or was signed."""
KEEP: Final = 0.5
"""A wording is a party if the model says so for at least half of its uses."""
ALONE: Final = 0.9
"""A wording that is used once needs more than that."""


@dataclass(frozen=True, slots=True)
class PartyFind:
    """Someone who enters the contract, as the model sees it."""

    name: str
    start: int
    end: int
    """The first place that uses the name."""
    others: tuple[Form, ...]
    """The other wordings for the same party, such as "the Supplier"."""
    score: float


@dataclass(frozen=True, slots=True)
class DateFind:
    """A date whose purpose the model can tell."""

    start: int
    end: int
    role: str
    """One of ``ROLES``, never ``other``."""
    score: float


@dataclass(frozen=True, slots=True)
class Facts:
    """Everything the model marks in one text, in text order."""

    parties: tuple[PartyFind, ...] = ()
    times: tuple[TimeFind, ...] = ()
    dates: tuple[DateFind, ...] = ()


class FactModel(Protocol):
    """Anything that can mark the parties, time limits and dates of a text."""

    def facts(self, text: str) -> Facts:
        """Return what the model marks."""


@dataclass(frozen=True, slots=True)
class Marks:
    """What the network says about each token of a text."""

    places: list[Range]
    layers: Mapping[str, Sequence[Sequence[float]]]
    """Shares for each layer. ``relation`` has one number for each relation."""
    begins: Sequence[Sequence[float]]
    ends: Sequence[Sequence[float]]
    """Added up over the first and the last token of a mention, they say which party it is."""


class OnnxFactModel:
    """Runs the trained model from its folder, which ``lexnext.models`` checks first.

    The network has the outputs ``mention``, ``deadline``, ``anchor``, ``date``
    and ``relation`` (raw scores for each token), and ``begins`` and ``ends``.
    """

    OUTPUTS: Final = ("mention", "deadline", "anchor", "date", "relation", "begins", "ends")

    def __init__(
        self,
        folder: str | Path,
        threads: int | None = None,
        *,
        expected_fingerprint: str | None = None,
    ) -> None:
        self._model = open_model(folder, threads=threads, expected_fingerprint=expected_fingerprint)
        labels = self._model.manifest.labels
        expected = {"relation": RELATIONS, "date": ROLES, "outputs": self.OUTPUTS}
        if any(labels.get(name) != values for name, values in expected.items()):
            raise ModelFileError("This is not a facts model, or it is for another version")
        try:
            self._scale, self._shift = (float(x) for x in labels["same_party"])
        except (KeyError, ValueError) as error:
            raise ModelFileError("The model does not say when two mentions are alike") from error

    def facts(self, text: str) -> Facts:
        """Return the parties, time limits and dates that the model marks."""
        return gather(text, self._marks(text), self._scale, self._shift)

    def _marks(self, text: str) -> Marks:
        # Cut into pieces that overlap by half, so that each token is read far from an edge.
        size = self._model.manifest.max_tokens - 2
        whole = self._model.tokenize([text])
        edge = (whole[0].ids[0], whole[0].ids[-1])
        ids = [i for piece in whole for i in piece.ids[1:-1]]
        places = [place for piece in whole for place in piece.spans[1:-1]]
        cuts = list(windows(len(ids), size))

        def read(cut: tuple[int, int, int, int]) -> list[Any]:
            start, end, first, last = cut
            given = [edge[0], *ids[start:end], edge[1]]
            _, *results = self._model.run(NETWORK, ids=[given])  # the first is the encoder's own
            rows = [r[0, 1 + first - start : 1 + last - start] for r in results]
            # The last two are wide and few of their rows are used, so they stay as arrays.
            return [*(r.tolist() for r in rows[:-2]), *rows[-2:]]

        parts = self._model.map(read, cuts)
        joined = [[row for part in parts for row in part[k]] for k in range(len(self.OUTPUTS))]
        named = dict(zip(self.OUTPUTS, joined, strict=True))
        begins, ends = named.pop("begins"), named.pop("ends")
        layers = {name: [softmax(row) for row in rows] for name, rows in named.items()}
        return Marks(places, layers, begins, ends)


def windows(count: int, size: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield pieces of ``size`` tokens, and the tokens to take from each.

    Pieces start half a piece apart. Every token comes from the piece in which
    it is furthest from a cut.
    """
    step = size // 2
    starts = [0]
    while starts[-1] + size < count:
        starts.append(starts[-1] + step)
    taken = 0
    for start, following in zip(starts, [*starts[1:], None], strict=True):
        end = min(count, start + size)
        last = end if following is None else (following + end + 1) // 2
        if last > taken:
            yield start, end, taken, last
            taken = last


def gather(text: str, marks: Marks, scale: float, shift: float) -> Facts:
    """Turn the scores of all tokens into parties, time limits and dates."""

    def read(layer: str) -> list[Stretch]:
        return stretches(text, marks.places, marks.layers[layer])

    mentions = [
        (
            one,
            [
                float(a + b)
                for a, b in zip(marks.begins[one.first], marks.ends[one.last], strict=True)
            ],
        )
        for one in read("mention")
    ]
    groups = same_party(forms(text, mentions, keep=KEEP, alone=ALONE), scale, shift)
    times = tuple(_times(read, marks.layers["relation"]))
    return Facts(tuple(map(_party, groups)), times, tuple(_dates(read("date"))))


def _dates(found: Sequence[Stretch]) -> Iterator[DateFind]:
    for one in found:
        role, share = max(zip(ROLES, one.shares, strict=True), key=lambda x: x[1])
        if role != ROLES[0]:
            yield DateFind(one.start, one.end, role, one.score * share)


def _party(group: list[Form]) -> PartyFind:
    # The fullest name: several words that begin with a capital, then the longest.
    name = max(
        group,
        key=lambda f: (len(f.text.split()) > 1 and f.text[0].isupper(), len(f.text), -f.start),
    )
    others = tuple(sorted((f for f in group if f is not name), key=lambda f: f.start))
    score = max(form.score for form in group)
    return PartyFind(name.text, name.start, name.end, others, score)


def _times(read: Any, relations: Sequence[Sequence[float]]) -> Iterator[TimeFind]:
    events: Intervals[Stretch] = Intervals(read("anchor"))
    for one in read("deadline"):
        inside = events.overlapping(one.start, one.end)
        event = max(inside, key=lambda e: e.score * min(1.0, (e.end - e.start) / 8), default=None)
        row = relations[one.first]
        yield TimeFind(
            one.start,
            one.end,
            RELATIONS[max(range(len(RELATIONS)), key=row.__getitem__)],
            (event.start, event.end) if event else None,
            one.score,
        )
