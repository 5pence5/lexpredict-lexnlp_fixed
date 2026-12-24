"""Check facts and answers against the words they rest on, with a second model."""

from .answers import AnswerCheck, AnswerVerdict, answer_claim
from .checker import (
    DEFAULT_LIMITS,
    SHARED_LIMITS,
    CheckedFind,
    Checker,
    Limits,
    Reading,
    SharedReader,
    Support,
    SupportModel,
    Verdict,
)
from .claims import CHECKED_KINDS, Claim, claim, describe, passage, statement
from .decisions import DecisionServer
from .local import DecisionModel, Question

__all__ = [
    "CHECKED_KINDS",
    "DEFAULT_LIMITS",
    "SHARED_LIMITS",
    "AnswerCheck",
    "AnswerVerdict",
    "CheckedFind",
    "Checker",
    "Claim",
    "DecisionModel",
    "DecisionServer",
    "Limits",
    "Question",
    "Reading",
    "SharedReader",
    "Support",
    "SupportModel",
    "Verdict",
    "answer_claim",
    "claim",
    "describe",
    "passage",
    "statement",
]
