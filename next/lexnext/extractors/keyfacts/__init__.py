# SPDX-License-Identifier: MIT
"""What a contract is called, how it ends, who may leave or transfer it, and similar facts."""

from .plugin import KeyFactsExtractor
from .values import (
    AssignmentValue,
    AuditValue,
    EndValue,
    ExclusivityValue,
    LawValue,
    LiabilityExclusion,
    NonCompeteValue,
    RenewalValue,
    TerminationValue,
)

__all__ = [
    "AssignmentValue",
    "AuditValue",
    "EndValue",
    "ExclusivityValue",
    "KeyFactsExtractor",
    "LawValue",
    "LiabilityExclusion",
    "NonCompeteValue",
    "RenewalValue",
    "TerminationValue",
]
