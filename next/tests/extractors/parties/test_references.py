# SPDX-License-Identifier: MIT
"""Party references are resolved in the order in which the words appear."""

from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.mentions import find_references
from lexnext.extractors.parties.records import Mention

HEAD = 'This Agreement is between Alder LLC ("Buyer") and Birch Inc. ("Seller"). '


def targets(clause: str, words: str) -> tuple[str, ...]:
    text = HEAD + clause
    result = extract_parties(text)
    at = text.rindex(words)
    item = next((r for r in result.references if r.start == at), None)
    if item is None:
        return ()
    names = {p.id: p.role or "" for p in result.parties}
    return tuple(names[pid] for pid in item.party_ids)


@pytest.mark.parametrize("who", ["each Party", "either Party", "the Affected Party"])
def test_such_party_uses_the_latest_reference(who: str) -> None:
    clause = f"Buyer shall tell the other Party if {who} objects and such Party must respond."
    assert targets(clause, "such Party") == ("Buyer", "Seller")


def test_such_party_uses_a_later_name() -> None:
    assert targets("Each Party shall ask Seller if such Party objects.", "such Party") == (
        "Seller",
    )


@pytest.mark.parametrize("ids", [["buyer"], ["buyer", "seller", "agent"]])
def test_a_named_party_cannot_be_its_own_counterparty(ids: list[str]) -> None:
    text = "Buyer shall notify the other Party."
    (reference,) = find_references(text, [Mention(0, 5, ("buyer",), "alias")], ids, set())
    assert text[reference.start : reference.end] == "the other Party"
    assert reference.party_ids == ()


@pytest.mark.parametrize("who", ["Seller", "the other Party"])
def test_competing_parties_do_not_establish_who_must_pay(who: str) -> None:
    assert targets(f"Buyer shall tell {who} that it must pay.", "it") == ()
    assert targets(f"Buyer shall ask {who} if its balance is overdue.", "its") == ()


@pytest.mark.parametrize(
    "wording", ["warrants to Seller", "represents and warrants to Seller", "covenants with Seller"]
)
def test_the_named_party_gives_its_own_warranty(wording: str) -> None:
    assert targets(f"Buyer {wording} that it is solvent.", "it") == ("Buyer",)


@pytest.mark.parametrize("join", ["and", "(and", "and each    of", "and all   of   "])
def test_the_nearest_party_owns_its_affiliates(join: str) -> None:
    end = ")" if join.startswith("(") else ""
    assert targets(f"Buyer shall notify Seller {join} its agents{end}.", "its") == ("Seller",)
