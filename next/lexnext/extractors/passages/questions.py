# SPDX-License-Identifier: MIT
"""The 41 questions of CUAD, and the kind that the answer to each one gets.

The names are those of the Contract Understanding Atticus Dataset, CC BY 4.0. See SOURCES.md.
"""

from __future__ import annotations

from typing import Final

NAMES: Final = (
    "Affiliate License-Licensee",
    "Affiliate License-Licensor",
    "Agreement Date",
    "Anti-Assignment",
    "Audit Rights",
    "Cap On Liability",
    "Change Of Control",
    "Competitive Restriction Exception",
    "Covenant Not To Sue",
    "Document Name",
    "Effective Date",
    "Exclusivity",
    "Expiration Date",
    "Governing Law",
    "Insurance",
    "Ip Ownership Assignment",
    "Irrevocable Or Perpetual License",
    "Joint Ip Ownership",
    "License Grant",
    "Liquidated Damages",
    "Minimum Commitment",
    "Most Favored Nation",
    "No-Solicit Of Customers",
    "No-Solicit Of Employees",
    "Non-Compete",
    "Non-Disparagement",
    "Non-Transferable License",
    "Notice Period To Terminate Renewal",
    "Parties",
    "Post-Termination Services",
    "Price Restrictions",
    "Renewal Term",
    "Revenue/Profit Sharing",
    "Rofr/Rofo/Rofn",
    "Source Code Escrow",
    "Termination For Convenience",
    "Third Party Beneficiary",
    "Uncapped Liability",
    "Unlimited/All-You-Can-Eat-License",
    "Volume Restriction",
    "Warranty Duration",
)
"""As the dataset writes them, in alphabetical order."""


def kind_of(name: str) -> str:
    """Return the kind for a question: ``passage.cap_on_liability`` for "Cap On Liability"."""
    return "passage." + "".join(c if c.isalnum() else "_" for c in name.lower())


KINDS: Final = {name: kind_of(name) for name in NAMES}
