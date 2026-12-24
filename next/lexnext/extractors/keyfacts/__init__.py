# SPDX-License-Identifier: MIT
"""What a contract is called, how it ends, who may leave or transfer it, and similar facts."""

from .plugin import KeyFactsExtractor
from .values import (
    AssignmentValue,
    AuditValue,
    EndValue,
    ExclusivityValue,
    FirstRefusalValue,
    InsuranceValue,
    LawValue,
    LiabilityExclusion,
    NonCompeteValue,
    NonSolicitValue,
    OwnershipValue,
    RenewalValue,
    TerminationValue,
)

__all__ = [
    "AssignmentValue",
    "AuditValue",
    "EndValue",
    "ExclusivityValue",
    "FirstRefusalValue",
    "InsuranceValue",
    "KeyFactsExtractor",
    "LawValue",
    "LiabilityExclusion",
    "NonCompeteValue",
    "NonSolicitValue",
    "OwnershipValue",
    "RenewalValue",
    "TerminationValue",
]
