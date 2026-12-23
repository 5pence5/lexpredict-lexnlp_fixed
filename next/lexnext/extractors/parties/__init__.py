# SPDX-License-Identifier: MIT
"""One record for each party to a contract, with every later mention resolved to it."""

from .ai_reader import read_parties
from .extract import extract_parties
from .records import Alias, Mention, Party, PartyResult, Reference, Signatory, Value

__all__ = [
    "Alias",
    "Mention",
    "Party",
    "PartyResult",
    "Reference",
    "Signatory",
    "Value",
    "extract_parties",
    "read_parties",
]
