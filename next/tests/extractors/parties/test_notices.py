# SPDX-License-Identifier: MIT
"""An address needs a recipient and supporting text from one notice block."""

from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties

HEAD = (
    'This Agreement is between Alder Tools LLC ("Buyer") and Birch Works Inc. ("Seller").\n\n'
    "Notices must be sent to the following addresses:\n"
)
BUYER = "12 River Road\nOmaha, NE 68102"
SELLER = "45 Market Street\nChicago, IL 60607"


def addresses(text: str) -> list[str | None]:
    return [
        text[p.address.start : p.address.end] if p.address else None
        for p in extract_parties(text).parties
    ]


@pytest.mark.parametrize("cue", ["If to Seller:", "Birch Works Inc.:", "In the case of Seller:"])
@pytest.mark.parametrize("blank", ["", "To be confirmed.", "[***]\nEmail: ____"])
def test_empty_field_ends_at_the_next_recipient(cue: str, blank: str) -> None:
    assert addresses(HEAD + f"{cue}\n{blank}\nBuyer:\n{BUYER}") == [BUYER, None]


@pytest.mark.parametrize(
    "cue", ["With a copy to:", "With copies to:", "Copies to:", "cc:", "Copy (for information) to:"]
)
def test_copy_recipient_is_not_the_primary_recipient(cue: str) -> None:
    text = HEAD + f"If to Seller:\n[***]\n{cue} Alder Tools LLC\n{BUYER}"
    assert addresses(text) == [None, None]


def test_mixed_inline_and_multiline_headers() -> None:
    text = HEAD + f"In the case of Buyer: {BUYER}; Birch Works Inc.:\n{SELLER}"
    assert addresses(text) == [BUYER, SELLER]


def test_repeated_name_cannot_hide_the_end_of_a_blank_field() -> None:
    text = HEAD + f"Seller:\nBirch Works Inc.\n[***]\nBuyer:\n{BUYER}"
    assert addresses(text) == [BUYER, None]


def test_redaction_followed_by_a_law_firm_copy() -> None:
    text = HEAD + f"Buyer:\n[***]\nCopy (for information) to: Pine Counsel LLP\n{SELLER}"
    assert addresses(text) == [None, None]


def test_cannot_unmix_columns_when_the_text_loses_the_layout() -> None:
    text = (
        HEAD + "Buyer: Seller:\n12 River Road 45 Market Street\nOmaha, NE 68102 Chicago, IL 60607"
    )
    assert addresses(text) == [None, None]


@pytest.mark.parametrize("other", ["Birch Works LLC", "Birch Works Holdings Inc."])
def test_a_contact_under_an_explicit_heading_preserves_the_recipient(other: str) -> None:
    assert addresses(HEAD + f"Seller:\n{other}\n{SELLER}") == [None, SELLER]
    assert addresses(HEAD + f"Seller:\n{other}:\n{BUYER}") == [None, None]
    assert addresses(HEAD + f"Seller:\n[***]\n{other}\n{BUYER}") == [None, None]


@pytest.mark.parametrize("name", ["Alder Holdings LLC", "Alder Tools Capital, Inc."])
def test_an_alias_at_the_start_of_another_company_name(name: str) -> None:
    text = HEAD.replace('"Buyer"', '"Alder"') + f"If to {name}:\n{BUYER}"
    assert addresses(text) == [None, None]


def test_an_alias_can_introduce_the_full_recipient_on_the_next_line() -> None:
    text = HEAD.replace('"Buyer"', '"Alder"') + f"If to Alder\nAlder Tools LLC\n{BUYER}"
    assert addresses(text) == [BUYER, None]


def test_one_address_for_an_explicit_group() -> None:
    text = (
        'This Agreement is among Alder Tools LLC ("Alder"), Birch Works Inc. ("Birch" and '
        'together with Alder, the "Sellers") and Cedar Capital LLC ("Buyer").\n'
        f"Notices:\nIf to the Sellers:\nBirch Works Inc.\n{SELLER}\nIf to Buyer:\n{BUYER}"
    )
    assert addresses(text) == [SELLER, SELLER, BUYER]
