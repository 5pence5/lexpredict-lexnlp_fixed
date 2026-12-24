# SPDX-License-Identifier: MIT
"""What a contract is called, how it ends, who may leave or transfer it, and similar facts."""

from .plugin import KeyFactsExtractor, PointedKeyFactsExtractor
from .values import (
    AssignmentValue,
    AuditValue,
    ChangeOfControlValue,
    EndValue,
    ExclusivityValue,
    FirstRefusalValue,
    InsuranceValue,
    LawValue,
    LiabilityExclusion,
    NoChallengeValue,
    NonCompeteValue,
    NonSolicitValue,
    OwnershipValue,
    RenewalValue,
    TerminationValue,
)

__all__ = [
    "AssignmentValue",
    "AuditValue",
    "ChangeOfControlValue",
    "EndValue",
    "ExclusivityValue",
    "FirstRefusalValue",
    "InsuranceValue",
    "KeyFactsExtractor",
    "LawValue",
    "LiabilityExclusion",
    "NoChallengeValue",
    "NonCompeteValue",
    "NonSolicitValue",
    "OwnershipValue",
    "PointedKeyFactsExtractor",
    "RenewalValue",
    "TerminationValue",
]
