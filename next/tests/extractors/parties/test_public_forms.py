# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - contract text in long lines
"""State agreements, undertakings, forms and terms of hire. All names are invented."""

from __future__ import annotations

import time

import pytest

from lexnext.extractors.parties import extract_parties


def _names(text: str) -> list[tuple[str | None, str | None]]:
    return [(p.name, p.role) for p in extract_parties(text).parties]


def test_state_is_bound_by_its_premier():
    text = (
        "THIS AGREEMENT is made the 3rd day of May 1984 BETWEEN THE HONOURABLE ANN ROSE REED, "
        "M.L.A., Premier of the State of North Alder, acting for and on behalf of the said State "
        "and its instrumentalities from time to time (hereinafter called “the State”) of the one "
        "part AND BIRCH REFINERY LIMITED a company incorporated in the State of North Alder "
        "(hereinafter called “the Company”) of the other part.\n\nWHEREAS:\n(a) the parties agree.\n"
    )
    assert _names(text) == [
        ("State of North Alder", "State"),
        ("BIRCH REFINERY LIMITED", "Company"),
    ]


def test_companies_listed_without_commas():
    text = (
        "THIS AGREEMENT is made BETWEEN ALDER MINING LIMITED a company incorporated in Victoria "
        "and having its office at 1 High Street Booral BIRCH SMELTING LIMITED a company "
        "incorporated in Victoria and having its office at 2 High Street Booral and CEDAR "
        "CORPORATION a company incorporated in Japan (hereinafter called “the Company”).\n\nWHEREAS:\n"
    )
    names = [name for name, _ in _names(text)]
    assert names == ["ALDER MINING LIMITED", "BIRCH SMELTING LIMITED", "CEDAR CORPORATION"]


def test_undertaking_given_to_a_regulator():
    text = (
        "Undertaking to the Alder Trade Commission\n\nGiven under section 7 of the Trade Act by "
        "Birch Network Limited\n\n(Birch).\n\n1. This Undertaking is given to the Alder Trade "
        "Commission\n\n(Commission) by Birch.\n\n2. Birch will pay the Commission.\n"
    )
    assert {name for name, _ in _names(text)} == {"Alder Trade Commission", "Birch Network Limited"}


def test_deed_in_favour_of():
    text = (
        "DEED OF INDEMNITY\n\nTHIS DEED is made on the day of 2025\n\nBy THE SOVEREIGN IN RIGHT OF "
        "NEW ZEALAND acting by and through the Minister for Parks (NZ Government) in favour of:\n\n"
        "BIRCH CORPORATION OF NEW ZEALAND LIMITED (Birch)\n\nBACKGROUND\n\nA. Birch asked.\n"
    )
    assert [name for name, _ in _names(text)] == [
        "THE SOVEREIGN IN RIGHT OF NEW ZEALAND",
        "BIRCH CORPORATION OF NEW ZEALAND LIMITED",
    ]


def test_council_of_a_hall_and_a_blank_licensee():
    text = (
        "THIS LICENCE dated: (date)\n\nis made between\n\nALDER & BIRCH CITY COUNCIL of Alder Town "
        "Hall, High Road, Alder (Council)\n\nand: (Licensee)\n\nof: (Home Address)\n\nThe Licensee "
        "shall pay the Council.\n"
    )
    assert _names(text) == [("ALDER & BIRCH CITY COUNCIL", "Council"), (None, "Licensee")]


def test_heading_parties_on_its_own_line():
    text = (
        "Settlement Agreement\n\nParties\n\nTrade Commission a statutory body established under the "
        "Trade Act\n\n(Commission)\n\nBirch Bank Limited an incorporated company (Birch)\n\n"
        "(collectively, the Parties)\n\n1 Introduction\n\n1.1 Birch must pay.\n"
    )
    assert _names(text) == [("Trade Commission", "Commission"), ("Birch Bank Limited", None)]


def test_order_form_with_empty_name_fields():
    text = (
        "Order Form\n\nCUSTOMER DETAILS\n\nCustomer name: ABN: Contact name: Phone:\n\n"
        "SUPPLIER DETAILS\n\nSupplier name: Contact name: Phone:\n"
    )
    assert _names(text) == [(None, "Customer"), (None, "Supplier")]


def test_details_page_with_place_holders():
    text = (
        "Details\n\nDepartment: <Department Name>\n\nRecipient: <Organisation Name>\n\nThis is a "
        "contract between the Recipient and the Department. You must report. You must pay. You will "
        "keep records.\n"
    )
    assert _names(text) == [(None, "Department"), (None, "Recipient")]


def test_office_in_capitals_with_and_inside():
    text = (
        "Terms for Filming\n\n(1) THE KEEPER OF THE MAPS OF ALDER AND THE REGISTRAR OF BOATS, RAFTS "
        "AND FERRIES FOR ALDER, whose office is at 1 High Street (“KMA”)\n\nand\n\n(2) Any applicant "
        "who submits a form (the “Client”).\n\nA. These terms apply.\n\nThe Client shall pay.\n"
    )
    keeper, client = extract_parties(text).parties
    assert (
        keeper.name
        == "KEEPER OF THE MAPS OF ALDER AND THE REGISTRAR OF BOATS, RAFTS AND FERRIES FOR ALDER"
    )
    assert client.role == "Client"


def test_terms_of_hire_name_the_host_in_the_title():
    text = (
        "Terms and conditions of hall hire (Alder Town Council)\n\nHirers should lock the door. "
        "Hirers are not allowed to cook. The hirer must pay. Hirers will be charged.\n"
    )
    assert _names(text) == [("Alder Town Council", None), (None, "hirer")]


def test_who_the_reader_books_with():
    text = (
        "Booking terms - Alder Ceremony Service\n\nBy booking a ceremony with Alder County Council "
        "you are agreeing to these terms.\n\nYou must pay. You must arrive early. You will bring "
        "papers.\n"
    )
    parties = extract_parties(text).parties
    assert parties[0].name == "Alder County Council"
    assert parties[1].aliases[0].text == "you"


@pytest.mark.parametrize(
    "piece",
    [
        "THE HONOURABLE A, ",
        "on behalf of the State ",
        "ALDER BIRCH ",
        "of the first part ",
        "Undertaking to the ",
        "By A ",
        "Customer name: ",
        "Parties\n",
        "Department: <a b>\n",
        "(1) ALDER BIRCH\n",
        "in favour of A ",
    ],
)
def test_repeated_text_is_read_quickly(piece: str):
    start = time.perf_counter()
    extract_parties(piece * 6000)
    assert time.perf_counter() - start < 5
