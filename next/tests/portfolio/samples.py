"""Invented contracts, and readers that misbehave on purpose."""

from __future__ import annotations

import os
import time
from pathlib import Path

from lexnext.portfolio import Cell, Finding, KeyDate, Row, Source

SUPPLY = """SUPPLY AGREEMENT

This Agreement is made on 1 May 2026 between Northwind Tools Ltd (the "Supplier") and \
Beta Ltd (the "Buyer").

1. Delivery. The Supplier shall deliver the goods by 30 June 2027.

2. Price. The Buyer shall pay a fee of £20,000 per month. The Buyer shall pay each invoice \
within 30 days of receipt.

3. Ending. Either party may terminate this Agreement at any time without cause on 60 days' \
written notice to the other party.

4. Liability. The total liability of the Supplier under this Agreement shall not exceed £500,000.
"""

LEASE = """LEASE

This Lease is made on 3 March 2025 between Harbour Estates LLC (the "Landlord") and \
Quill Books Inc. (the "Tenant").

1. Rent. The Tenant shall pay rent of $4,000 per month.

2. Default. The Landlord may terminate this Lease if the Tenant fails to pay the rent.
"""

RENEWING = """ALDER SUPPLY AGREEMENT

This Supply Agreement (this "Agreement") is made on 1 March 2024 (the "Effective Date") between \
Alder Limited ("Alder") and Birch Ltd ("Birch").

1. Term. The initial term of this Agreement shall commence on the Effective Date and continue \
for a period of two (2) years.

2. Renewal. Thereafter this Agreement shall automatically renew for successive one (1) year \
periods unless either party gives written notice of non-renewal at least ninety (90) days before \
the end of the then-current term.

3. Law. This Agreement is governed by the laws of England and Wales.
"""


def row(file: str = "a.txt", **more: object) -> Row:
    """A small row that was read without trouble."""
    source = Source(3, 14, "made on 1 May 2026", "1.2", 4)
    cells = {
        "parties": Cell("Northwind Tools Ltd; Beta Ltd", "found", (), (source,)),
        "date": Cell("1 May 2026", "found", (), (source,), "2026-05-01"),
        "largest": Cell("20,000", "check", ("two currencies",), (source,), None, "20000"),
    }
    dates = (KeyDate("Due: by 30 June 2027", "2027-06-30", True, (), source),)
    return Row(file, "read", **{"cells": cells, "dates": dates, **more})  # type: ignore[arg-type]


def risks() -> tuple[Finding, ...]:
    """One sure point with two quotes, and a doubtful one with none."""
    places = (Source(3, 9, "=limited", "4", 2), Source(20, 29, "to nothing"))
    return (
        Finding("limit_one_sided", "One-sided terms", "Only A is safe.", "See.", True, 80, places),
        Finding("missing_clause", "Gaps", "No law was found.", "Ask.", False, 20),
    )


def misbehave(path: str | Path, name: str, *, locale: str = "en", review: bool = True) -> Row:
    """Stand in for the reader: crash, hang or answer, as the file name says."""
    base = Path(name).name
    if base.startswith("crash"):
        os._exit(3)
    if base.startswith("slow"):
        time.sleep(600)
    return Row(name, "read", problems=(locale, str(review)))
