# SPDX-License-Identifier: MIT
"""What a contract is called, which law governs it, when it ends and whether it renews."""

from .plugin import KeyFactsExtractor
from .values import EndValue, LawValue, RenewalValue

__all__ = ["EndValue", "KeyFactsExtractor", "LawValue", "RenewalValue"]
