"""Compares two versions of a contract by meaning, not only by wording."""

from lexnext.compare.api import compare
from lexnext.compare.model import Change, ClauseMatch, ClauseRef, Comparison, DefinitionImpact
from lexnext.compare.second_look import SecondLook

__all__ = [
    "Change",
    "ClauseMatch",
    "ClauseRef",
    "Comparison",
    "DefinitionImpact",
    "SecondLook",
    "compare",
]
