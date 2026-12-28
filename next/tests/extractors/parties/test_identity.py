# SPDX-License-Identifier: MIT
"""Keep a party's labels and later mentions with the party that owns them."""

from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.legal_forms import same_name

SISTERS = 'This Agreement is between Alder Labs LLC ("Buyer") and Alder Labs Inc. ("Seller"). '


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


@pytest.mark.parametrize(
    ("short", "long"),
    [
        ("LLC", "Limited Liability Company"),
        ("LLP", "Limited Liability Partnership"),
        ("LP", "Limited Partnership"),
        ("Inc.", "Incorporated"),
        ("Co., Ltd.", "Company Limited"),
    ],
)
def test_company_ending_is_checked_before_its_words_are_shortened(short: str, long: str) -> None:
    for form in (long, long.upper()):
        assert same_name(f"Birch {short}", f"Birch, {form}")
        assert not same_name("Birch Ltd.", f"Birch, {form}")


@pytest.mark.parametrize(
    ("name", "owner"),
    [
        ("Alder Labs, Inc.", 1),
        ("Alder Labs Incorporated", 1),
        ("Alder Labs, L.L.C.", 0),
        ("ALDER LABS LIMITED LIABILITY COMPANY", 0),
    ],
)
def test_company_ending_selects_one_mention_recipient_and_signer(name: str, owner: int) -> None:
    text = (
        SISTERS
        + f"{name} shall deliver the goods.\n"
        + f"Notices must be sent as follows:\nIf to {name}:\n12 Main Street\nOmaha, NE 68102\n"
        + f"\nIN WITNESS WHEREOF the parties sign below.\n\n{name}\nBy: /s/ Ava Reed\n"
    )
    result = extract_parties(text)
    assert len(result.parties) == 2
    party, other = result.parties[owner], result.parties[1 - owner]
    assert [
        (text[m.start : m.end], m.party_ids, m.kind)
        for m in result.mentions
        if m.start >= len(SISTERS)
    ] == [(name, (party.id,), "name")] * 3
    assert party.address is not None
    assert text[party.address.start : party.address.end] == "12 Main Street\nOmaha, NE 68102"
    assert [s.name for s in party.signatories] == ["Ava Reed"]
    assert other.address is None
    assert not other.signatories


@pytest.mark.parametrize("words", ["Alder Labs", "Alder Labs, Ltd.", "Alder Labs GmbH"])
def test_unresolved_stem_does_not_make_a_joint_party(words: str) -> None:
    text = (
        SISTERS
        + f"{words} shall pay. Notices must be sent as follows:\n"
        + f"If to {words}:\n12 Main Street\nOmaha, NE 68102"
    )
    result = extract_parties(text)
    assert not [m for m in result.mentions if m.start >= len(SISTERS)]
    assert all(p.address is None for p in result.parties)


@pytest.mark.parametrize("name", ["Alder Labs", "Alder Labs Corp."])
def test_unmatched_signer_does_not_belong_to_either_sister(name: str) -> None:
    text = SISTERS + f"\nIN WITNESS WHEREOF the parties sign below.\n\n{name}\nBy: /s/ Ava Reed\n"
    assert not any(p.signatories for p in extract_parties(text).parties[:2])


def test_express_label_settles_the_short_name() -> None:
    text = SISTERS.replace('"Seller"', '"Alder Labs"') + "Alder Labs shall deliver."
    result = extract_parties(text)
    last = result.mentions[-1]
    assert last.party_ids == (result.parties[1].id,)
    assert last.kind == "alias"


def test_compound_ending_in_a_later_mention() -> None:
    text = SISTERS.replace("LLC", "Co., Ltd.") + "Alder Labs Co. Ltd. shall pay."
    result = extract_parties(text)
    last = result.mentions[-1]
    assert last.party_ids == (result.parties[0].id,)
    assert text[last.start : last.end] == "Alder Labs Co. Ltd."


def test_a_company_stem_can_also_be_a_different_partys_full_name() -> None:
    text = (
        'This Agreement is between Harbor AB ("Provider") and Harbor ("Client"). '
        "Harbor shall pay Harbor AB."
    )
    result = extract_parties(text)
    provider, client = result.parties
    assert [m.party_ids for m in result.mentions[-2:]] == [(client.id,), (provider.id,)]


def test_common_word_requires_a_company_ending() -> None:
    text = SISTERS.replace("Alder Labs", "North") + "North, Incorporated shall travel North."
    result = extract_parties(text)
    last = result.mentions[-1]
    assert text[last.start : last.end] == "North, Incorporated"
    assert last.party_ids == (result.parties[1].id,)


def test_express_nickname_with_a_different_legal_ending() -> None:
    text = (
        'This Agreement is between Alder Labs Ltd. ("Alder") and Birch Systems Inc. ("Seller"). '
        "Alder Corp. shall pay Alder Ltd."
    )
    result = extract_parties(text)
    assert [m.start for m in result.mentions if text[m.start : m.end] == "Alder"] == [
        text.index('"Alder"') + 1,
        text.rindex("Alder"),
    ]


def test_part_of_another_partys_name_is_not_an_inferred_short_name() -> None:
    result = extract_parties(SISTERS + "Buyer shall pay Seller.")
    assert not [a for p in result.parties for a in p.aliases if not a.stated]


def test_use_the_first_independent_occurrence_as_evidence() -> None:
    text = (
        'This Agreement is between ALDER TOOLS, INC. ("ALDER TOOLS") and Birch LLC ("Buyer"). '
        "Alder shall issue the invoice. Alder shall also deliver the goods."
    )
    result = extract_parties(text)
    first = result.parties[0]
    (short,) = [a for a in first.aliases if not a.stated]
    assert short.text == text[short.start : short.end] == "Alder"
    assert short.start == text.index("Alder shall")
    assert [m.start for m in result.mentions_of(first.id) if text[m.start : m.end] == "Alder"] == [
        short.start,
        text.rindex("Alder"),
    ]


def test_no_alias_is_inferred_from_the_addressee_of_a_notice() -> None:
    text = (
        'This Agreement is between Alder Labs Inc. ("Buyer") and Birch Ltd. ("Seller"). '
        "Notices must be sent to Alder Labs LLC: 12 Main Street, Omaha, NE 68102"
    )
    buyer, _ = extract_parties(text).parties
    assert buyer.address is None
    assert [a.text for a in buyer.aliases] == ["Buyer"]


@pytest.mark.parametrize(
    ("term", "use"),
    [
        ("Buyer Records", "BUYER RECORDS"),
        ("Records of Buyer", "Records of    Buyer"),
        ("Records of\nBuyer", "RECORDS OF BUYER"),
        ("Records of Buyer", "RECORDS OF\n   BUYER"),
        ("Former Buyer Record", "FORMER BUYER RECORDS"),
    ],
)
def test_a_longer_defined_term_keeps_its_extent(term: str, use: str) -> None:
    text = SISTERS + f'"{term}" means the listed files. {use} shall be stored. Buyer shall file.'
    result = extract_parties(text)
    assert [m.start for m in result.mentions if text[m.start : m.end].lower() == "buyer"] == [
        text.index("Buyer"),
        text.rindex("Buyer"),
    ]


def test_quoted_name_with_an_extra_parenthesis_remains_a_name() -> None:
    text = 'This Agreement is between ALDER TOOLS ("Alder Tools)" and Birch LLC ("Seller").'
    result = extract_parties(text)
    assert text.index("Alder Tools") in [m.start for m in result.mentions_of(result.parties[0].id)]
