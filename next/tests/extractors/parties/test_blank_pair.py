# SPDX-License-Identifier: MIT
"""Two empty places on a form. All forms are invented."""

import pytest

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.template import template_parties

_CHOICES = "[Name of person] of [address]\n\nor\n[Name of firm] of [registered office]"


@pytest.mark.parametrize(
    ("opening", "left", "right"),
    [
        ("PARTIES", _CHOICES, _CHOICES),
        ("Parties:", "[INSERT FULL LEGAL NAME]", "[INSERT FULL LEGAL NAME]"),
        ("between", "[Party name]", _CHOICES),
        ("BETWEEN:", "[Name of the organisation]", "[Name of company]"),
    ],
)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_two_unnamed_parties_keep_their_own_slots(opening, left, right, newline):
    text = (
        f"Exchange terms\n{opening}\n\n {left}\n AnD \n\n {right}\n\n"
        "1. Each party lends a drawing (the Plan) for testing (the Project).\n"
        "2. Each party is called the Borrower when it receives a plan.\n"
        "3. The Borrower shall return the Plan."
    ).replace("\n", newline)
    first, second = extract_parties(text).parties
    assert first.id != second.id
    assert first.end < second.start
    for party, line in ((first, left), (second, right)):
        assert party.name is party.role is None
        assert not party.aliases
        assert text[party.start : party.end] == line.split("]")[0] + "]"


def test_only_a_stated_role_belongs_to_a_side():
    text = (
        f"Parties:\n{_CHOICES}\n(the Supplier)\n\nand\n{_CHOICES}\n"
        "1. The parties will share plans (the Drawings).\n2. The Supplier shall print them."
    )
    first, second = extract_parties(text).parties
    assert [first.role, second.role] == ["Supplier", None]
    assert [a.text for a in first.aliases] == ["Supplier"]
    assert not second.aliases


@pytest.mark.parametrize(
    "form",
    [
        "[Name of witness]\nand\n[Name of witness]",
        "[Name of individual]\nor\n[Name of company]",
        "[Name] of [address]\nand\n[Name] of [address]\nand\n[Name] of [address]",
        "[Name] of [address]\nand\n[Name]\n[Name]",
        "[Name] of [address]\nand\n[Name of director]",
        "[Name] of [address]\nand\nWillow Corporation",
        "[Name] of [address]\nand\nManaging director [Name]",
    ],
)
def test_only_a_separate_pair_of_party_names_qualifies(form):
    assert not template_parties(f"Parties:\n{form}\n\n1. Each party shall attend the opening.")
