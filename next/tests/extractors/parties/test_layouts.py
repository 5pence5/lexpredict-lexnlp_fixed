# SPDX-License-Identifier: MIT
"""Parties in lists, labels, treaties and other layouts than one sentence. All invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.introduction import kind_of


def _read(text: str) -> dict[str | None, str | None]:
    return {p.name: p.role for p in extract_parties(text, title="", picker=False).parties}


def _names(text: str) -> list[str | None]:
    return list(_read(text))


def test_labels_before_names():
    text = (
        "BILL OF SALE\n\nSeller: Mara Quill\nBuyer: Fenwick Boats Ltd\n\n"
        "The Seller sells the boat to the Buyer.\n"
    )
    assert _read(text) == {"Mara Quill": "Seller", "Fenwick Boats Ltd": "Buyer"}


def test_numbered_list_of_parties():
    text = (
        "THIS DEED is made on 3 June 2031\n"
        '(1) Corvale District Council of 2 Mill Road, Corvale ("the Council")\n'
        '(2) Pellow Estates Limited of 9 Dock Street, Corvale ("the Developer")\n\n'
        "1. The Developer shall build the road.\n"
    )
    assert _read(text) == {
        "Corvale District Council": "Council",
        "Pellow Estates Limited": "Developer",
    }


def test_numbered_clauses_are_not_a_list_of_parties():
    text = (
        '1. The Dock Office acts under the Harbour Act 2009 (the "Act").\n'
        '2. On March 4, 2030 the Dock Office received a letter (the "Complaint").\n'
    )
    assert not any(n and n.startswith("On March") for n in _names(text))


def test_countries_of_a_treaty():
    text = (
        "TREATY ON RIVERS\n\nThe Governments of Ghana, Togo and Benin, wishing to share it,\n"
        "have agreed as follows:\n"
    )
    names = _names(text)
    assert len(names) == 3
    assert [n.split()[-1] for n in names if n] == ["Ghana", "Togo", "Benin"]


def test_label_with_called():
    text = (
        "THIS INDENTURE between CORVALE STRATA LTD., herein called the Grantor, and "
        "PELLOW HOMES LTD., herein called the Grantee, witnesses that:\n"
    )
    assert _read(text) == {"CORVALE STRATA LTD.": "Grantor", "PELLOW HOMES LTD.": "Grantee"}


def test_german_opening():
    text = (
        "KAUFVERTRAG\n\nzwischen\n\nDeichbau GmbH, Norden, als Käufer\n\n"
        "und\n\nMeerkran AG, Leer, als Verkäufer\n"
    )
    assert _read(text) == {"Deichbau GmbH": "Käufer", "Meerkran AG": "Verkäufer"}


@pytest.mark.parametrize(
    "minister", ["the Minister of Roads", "the Minister of Ports and the Minister of Labour"]
)
def test_people_who_act_for_a_party_are_no_party(minister: str):
    text = (
        f'BETWEEN: THE PROVINCE OF CORVANIA ("Corvania"), as represented by {minister}\n'
        'AND: PELLOW FERRIES LTD. ("Operator")\n'
    )
    names = _names(text)
    assert names == ["THE PROVINCE OF CORVANIA", "PELLOW FERRIES LTD."]


def test_two_people_share_one_label():
    text = (
        'This lease is between Fenwick Homes Ltd ("Landlord") and Mara Quill and Tobin Ash '
        '("Tenant").\n'
    )
    assert _read(text) == {
        "Fenwick Homes Ltd": "Landlord",
        "Mara Quill": "Tenant",
        "Tobin Ash": "Tenant",
    }


def test_label_of_an_unnamed_group_is_not_given_to_the_company_before_it():
    text = (
        'CREDIT AGREEMENT among PELLOW MILLS INC. (the "Borrower"), the several banks from time '
        'to time parties hereto (the "Lenders"), and CORVALE BANK, N.A. (the "Agent").\n'
    )
    parties = {p.name: [a.text for a in p.aliases] for p in extract_parties(text, title="").parties}
    assert "Lenders" not in " ".join(parties["PELLOW MILLS INC."])


def test_company_named_after_a_town():
    text = (
        "Lease by and between CITY OF CORVALE, a municipal corporation (Lessor) and "
        "SLATE QUARRY COMPANY OF PELLOW, a corporation (Lessee).\n"
    )
    assert _names(text) == ["CITY OF CORVALE", "SLATE QUARRY COMPANY OF PELLOW"]


def test_by_law_binds_no_named_side():
    text = (
        "BY-LAW ON DOGS\n\nThe Owner shall keep the dog on a lead. The Owner shall pay the fee. "
        "The Owner shall carry the tag.\n"
    )
    assert _names(text) == []


def test_heading_words_are_no_party():
    text = (
        "7. FORMATION OF NEW COMPANY\n\nThe work starts in May. The cost is shared.\n\n"
        "8. INSURANCE\n\nCover is bought from a reputable insurance company.\n"
    )
    assert _names(text) == []


def test_address_and_next_sentence_are_no_party():
    text = "Letter between Corvale Rail Ltd. and the people of Pellow PL4 6GA. Company number 12.\n"
    assert not any(n and "6GA" in n for n in _names(text))


def test_treaty_with_one_state_a_line():
    text = (
        "TREATY ON FERRIES\n\nThe Kingdom of Corvania,\nthe Pellow Republic,\n"
        "the Republic of Tern,\n\nhave agreed as follows:\n"
    )
    assert [n.removeprefix("The ") for n in _names(text) if n] == [
        "Kingdom of Corvania",
        "Pellow Republic",
        "Republic of Tern",
    ]


def test_subject_of_a_treaty_is_not_in_the_name():
    text = (
        "AGREEMENT BETWEEN THE GOVERNMENT OF CHILE AND THE GOVERNMENT OF KENYA CONCERNING PORTS\n\n"
        "Article 1. Ports are open.\n"
    )
    assert _names(text) == ["GOVERNMENT OF CHILE", "GOVERNMENT OF KENYA"]


def test_union_of_several_trades():
    text = (
        'This Agreement is between Fenwick Coaches, Inc. (the "Company") and the Weavers, Dyers '
        'and Hatters Union, Local 12 (the "Union").\n'
    )
    assert _names(text) == ["Fenwick Coaches, Inc.", "Weavers, Dyers and Hatters Union, Local 12"]


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Shire of Pellow", "government"),
        ("Ayuntamiento de Pellow", "government"),
        ("Universidad de Pellow", "company"),
        ("PT Angin Timur", "company"),
        ("Mara Quill", "individual"),
    ],
)
def test_kind_from_the_name(name: str, kind: str):
    assert kind_of(name, False) == kind


def test_roles_of_either_party_in_turn_are_no_parties():
    text = (
        'If a party (the "Supplier") makes a supply to another party (the "Recipient"), '
        "the Recipient must pay the tax. The Supplier must keep records. "
        "The Supplier must send a bill. The Recipient must pay in time. "
        "The Recipient must keep the bill.\n"
    )
    assert _names(text) == []


def test_address_stops_before_the_register():
    text = (
        "Contract between Meerkran GmbH, having its office at 9 Dock Street, 26789 Leer "
        'and entered in the register of Leer ("Seller") and Fenwick Boats Ltd ("Buyer").\n'
    )
    address = extract_parties(text, title="").parties[0].address
    assert address
    assert address.text == "9 Dock Street, 26789 Leer"


def test_witness_signs_for_nobody():
    text = (
        "DEED between PELLOW WATER LIMITED and FENWICK BOATS LIMITED\n\n"
        "EXECUTED as a deed by PELLOW WATER LIMITED acting by\nTobin Ash, Director\n"
        "and witnessed by:\nName: Mara Quill\nOccupation: Clerk\n"
    )
    people = [s.name for p in extract_parties(text, title="").parties for s in p.signatories]
    assert people == ["Tobin Ash"]


def test_table_with_a_tab_between_role_and_name():
    text = "Job sheet\n\nClient\tMara Quill\nSupplier\tFenwick Paints Ltd\nPrice\t90\n"
    assert _read(text) == {"Mara Quill": "Client", "Fenwick Paints Ltd": "Supplier"}


def test_blank_side_with_a_choice_of_forms():
    text = (
        "This Contract is made by and between the United States of America, acting in this matter "
        "by the Warden of the Canal Service, through the Canal Service Regional Warden, Region 9, "
        "hereinafter referred to as the “Warden”, and [Boatman Name], (hereinafter referred to as "
        "“Boatman”), a [Corporation, Partnership, Sole Proprietorship, Limited Liability Company], "
        "organized under the laws of the State of [state name].\n\n"
        "The Warden may close the canal. The Boatman must keep the boats clean.\n"
    )
    result = extract_parties(text, title="")
    assert [(p.name, [a.text for a in p.aliases]) for p in result.parties] == [
        ("United States of America", ["Warden"]),
        (None, ["Boatman"]),
    ]
    said = [text[m.start : m.end] for m in result.mentions_of(result.parties[0].id)]
    assert sum("Warden" in words for words in said) >= 1


def test_contracts_with_an_optional_plural_are_no_short_name():
    text = (
        "Deed between Fenwick Boats Ltd and Pellow Mills Ltd on all contracts between them "
        "(“the Contract(s)”).\n"
    )
    assert not any(p.aliases for p in extract_parties(text, title="").parties)
