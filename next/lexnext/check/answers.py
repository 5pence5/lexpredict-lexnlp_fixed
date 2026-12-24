"""Check answers to questions, such as those of an AI model, beside the words they quote."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from .checker import Checker, Support
from .claims import Claim

_CUT: Final = " [...] "
_SAID: Final[dict[Support, Literal["yes", "no", "unclear"]]] = {
    "supported": "yes",
    "contradicted": "no",
    "open": "unclear",
}
_REASONS: Final[dict[Support, str]] = {
    "supported": "The second model finds the answer in the quoted text.",
    "contradicted": "The second model reads something else in the quoted text.",
    "open": "The second model does not find all of the answer in the quoted text.",
}


class Answer(Protocol):
    """An answer with the words it rests on."""

    @property
    def asked(self) -> str:
        """The question."""

    @property
    def said(self) -> str:
        """The answer."""

    @property
    def quotes(self) -> Sequence[str]:
        """Words copied from the document."""

    @property
    def clauses(self) -> Sequence[str]:
        """The passages around the quotes. May be empty."""


@dataclass(frozen=True, slots=True)
class AnswerVerdict:
    """Whether an answer holds."""

    support: Literal["yes", "no", "unclear"]
    reason: str
    score: float | None
    """The model's own number for "yes". It is not a measured probability."""


def answer_claim(answer: Answer) -> Claim:
    """Turn an answer into a claim, with its quotes marked inside their clauses."""
    pieces = list(answer.clauses)
    for quote in answer.quotes:
        place = next((i for i, piece in enumerate(pieces) if quote in piece), None)
        if place is None:
            pieces.append(f"<<{quote}>>")
        else:
            pieces[place] = pieces[place].replace(quote, f"<<{quote}>>", 1)
    return Claim(f"Asked: {answer.asked} Answer: {answer.said}", _CUT.join(pieces), "answer")


class AnswerCheck:
    """Checks answers with the same second model as the facts."""

    def __init__(self, checker: Checker) -> None:
        self.checker = checker

    def check(self, claims: Sequence[Answer]) -> list[AnswerVerdict]:
        """Return one verdict for each answer. One without quotes is never "yes"."""
        verdicts = iter(self.checker.check(answer_claim(a) for a in claims if a.quotes))
        out = []
        for answer in claims:
            if not answer.quotes:
                out.append(AnswerVerdict("unclear", "The answer quotes nothing.", None))
                continue
            verdict = next(verdicts)
            if verdict.reading is None:
                reason = "The quoted text is too long for the second model."
                out.append(AnswerVerdict("unclear", reason, None))
                continue
            out.append(
                AnswerVerdict(_SAID[verdict.support], _REASONS[verdict.support], verdict.score)
            )
        return out
