# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - contract text keeps its own line lengths
from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.registers import (
    CompaniesHouse,
    Edgar,
    Gleif,
    fetch_json,
    link_party,
)

TEXT = (
    "This Agreement is between Harbor Tooling, Inc., a Delaware corporation located at 410 Mill Road, "
    'Dayton, OH 45402 ("Supplier"), and Isla Macrae, an individual ("Consultant").'
)


def lei(code, name, place, street="1 Elsewhere Way"):
    address = {"addressLines": [street], "city": "X", "postalCode": None}
    entity = {
        "legalName": {"name": name},
        "otherNames": [],
        "jurisdiction": place,
        "registeredAs": "1",
        "status": "ACTIVE",
        "legalAddress": address,
        "headquartersAddress": address,
    }
    return {"id": code, "attributes": {"entity": entity}}


def link(*items):
    party = extract_parties(TEXT).parties[0]
    return link_party(party, [Gleif(lambda url, headers: {"data": list(items)})])


def test_name_and_place_link():
    found = link(lei("A", "HARBOR TOOLING INC", "US-DE"), lei("B", "Harbor Tooling Ltd", "GB"))
    assert found.status == "linked"
    assert found.match.record.id == "A"
    assert found.match.reasons == ("same name", "same place of formation")


def test_same_name_elsewhere_is_not_linked():
    assert link(lei("A", "Harbor Tooling, Inc.", "US-NY")).status == "ambiguous"


def test_two_equal_entries_are_ambiguous():
    items = (lei("A", "Harbor Tooling, Inc.", "US-DE"), lei("B", "Harbor Tooling Inc", "US-DE"))
    assert link(*items).status == "ambiguous"


def test_similar_name_or_other_type_is_not_linked():
    street = "410 Mill Road"
    assert link(lei("A", "Harbor Toolings Inc", "US-DE", street)).status == "ambiguous"
    assert link(lei("A", "Harbor Tooling Corporation", "US-DE", street)).status == "ambiguous"


def test_unrelated_entries_are_dropped():
    assert link(lei("A", "Harbor Foods, Inc.", "US-DE")).status == "not_found"


def test_people_are_never_looked_up():
    def refuse(url, headers):
        raise AssertionError("looked up a person")

    person = extract_parties(TEXT).parties[1]
    assert link_party(person, [Gleif(refuse)]).status == "not_looked_up"


def test_companies_house_matches_number():
    text = (
        "BETWEEN: (1) NORTHGATE RAIL LIMITED incorporated in England and Wales with company number 01234567 "
        'whose registered office is at 8 Quay Street, Leeds, LS1 4DY (the "Customer"); and (2) Oak Ltd (the "Supplier").'
    )
    seen = []

    def fetch(url, headers):
        seen.append((url, headers))
        return {"items": [{"title": "NORTHGATE RAIL LTD", "company_number": "01234567"}]}

    found = link_party(extract_parties(text).parties[0], [CompaniesHouse("key", fetch)])
    assert found.match.reasons[:2] == ("same registration number", "same name")
    assert seen[0][1]["Authorization"] == "Basic a2V5Og=="


def test_only_https():
    with pytest.raises(ValueError, match="https"):
        fetch_json("file:///etc/passwd", {})


EDGAR = [
    "HARBOR TOOLING INC /DE/:0000123456:",
    "HARBOR TOOLING INC /TX/:0000999999:",
    "QUILL FOODS CORP:0000222222:",
    "TERN BAKERY LTD:0000333333:",
    "TERN BISCUITS LTD:0000333333:",
]


def test_edgar_file():
    text = (
        'This Agreement is between Harbor Tooling, Inc., a Texas corporation ("Harbor"), Quill '
        'Foods Corporation ("Quill"), Tern Biscuits Ltd. ("Tern") and Quill Foods LLC ("Unit").'
    )
    links = [link_party(p, [Edgar(EDGAR)]) for p in extract_parties(text).parties]
    assert [link.match.record.id if link.match else None for link in links] == [
        "999999",
        "222222",
        "333333",
        None,
    ]
