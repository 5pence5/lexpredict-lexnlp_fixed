# SPDX-License-Identifier: MIT
"""Keep a party's labels and later mentions with the party that owns them."""

from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties


@pytest.mark.parametrize("name", ["South Alder LLC", "MacAlder LLC", "South\nAlder LLC"])
@pytest.mark.parametrize("first", [True, False])
def test_a_shorter_name_cannot_take_a_longer_names_role(name: str, first: bool) -> None:
    buyer, seller = 'Alder LLC ("Buyer")', f'{name} (the "Seller")'
    names = [buyer, seller] if first else [seller, buyer]
    text = f"This Agreement is between {' and '.join(names)}. Buyer shall pay Seller."
    result = extract_parties(text)
    by_role = {p.role: p for p in result.parties}
    assert by_role["Seller"].name == " ".join(name.split())
    assert by_role["Buyer"].name == "Alder LLC"
    for role in ("Buyer", "Seller"):
        assert [m.party_ids for m in result.mentions if text[m.start : m.end] == role] == [
            (by_role[role].id,),
            (by_role[role].id,),
        ]
