# SPDX-License-Identifier: MIT
"""Names that were cut short, and signature blocks without "By:" or "Name:". All invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.extract import complete
from lexnext.extractors.parties.introduction import Draft, kind_of


def _names(text: str) -> list[str | None]:
    return [p.name for p in extract_parties(text, title="").parties]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Corporation of the Town of Eastmere", "Larkspur (1994) Limited"),
        ("Corporation of the County of North Tarn", "Tern Foods Ltd"),
        ("Marlow Fund for Roads, Lakes and Bridges", "Eastmere Workers and Rowers Union"),
        ("Alder Foundation for Health", "Harbour Mills Ltd"),
        ("Alder Association for Science", "Birch University"),
    ],
)
def test_whole_name_is_read(first: str, second: str):
    text = f"This Agreement is made between the {first} and the {second} on 1 May 2031.\n"
    assert _names(text) == [first, second]


def test_bank_for_two_things_in_capitals():
    text = (
        "LOAN AGREEMENT\nbetween\nREPUBLIC OF LOMARIA\nand\n"
        "INTERNATIONAL BANK FOR ROADS AND BRIDGES\n"
    )
    assert _names(text) == ["REPUBLIC OF LOMARIA", "INTERNATIONAL BANK FOR ROADS AND BRIDGES"]


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Office of the State Prosecutor", "government"),
        ("Corporation of the Town of Eastmere", "government"),
        ("Alder County Council", "government"),
        ("Alder Prosecutor Software Ltd", "company"),
    ],
)
def test_kind(name: str, kind: str):
    text = f"This Agreement is made between the {name} and Tern Foods Ltd.\n"
    assert extract_parties(text).parties[0].kind == kind


def _signers(text: str) -> dict[str | None, list[tuple[str, str | None]]]:
    return {
        p.name: [(s.name, s.title) for s in p.signatories] for p in extract_parties(text).parties
    }


_OPENING = (
    'AGREEMENT between:\n(1) Harbour Mills Ltd ("Mills"); and\n'
    '(2) the State of Lomaria, represented by the Minister of Lakes (the "State").\nSIGNED\n'
)
_EXPECTED = {
    "Harbour Mills Ltd": [("John Example", "Manager")],
    "State of Lomaria": [("Mary Sample", "Minister of Lakes")],
}


def test_person_above_the_party():
    blocks = (
        "John Example\nManager\nHarbour Mills Ltd\n"
        "Mary Sample\nMinister of Lakes\nState of Lomaria\n"
    )
    assert _signers(_OPENING + blocks) == _EXPECTED


def test_person_below_the_party():
    blocks = (
        "Harbour Mills Ltd\nJohn Example\nManager\n"
        "State of Lomaria\nMary Sample\nMinister of Lakes\n"
    )
    assert _signers(_OPENING + blocks) == _EXPECTED


def test_person_beside_another_body_is_left_out():
    blocks = "John Example\nManager\nEastmere Water Company\nHarbour Mills Ltd\nState of Lomaria\n"
    assert _signers(_OPENING + blocks) == {"Harbour Mills Ltd": [], "State of Lomaria": []}


@pytest.mark.parametrize(
    "text",
    [
        "SIGNED\n" + "John Example\nManager\n" * 4000,
        "Fund for " + "Roads, " * 12000,
        "Corporation of the Town of " + "Eastmere " * 9000,
        "between Alder and " * 5000,
    ],
)
def test_long_texts_are_read_quickly(text: str):
    extract_parties("This Agreement is made between " + text)


@pytest.mark.parametrize(
    ("name", "place"),
    [("Transport for Leeds", "Leeds"), ("Eastmere City Council", "Eastmere")],
)
def test_place_in_a_name_is_no_short_name(name: str, place: str):
    text = (
        f"This letter is from {name}.\n\n{place} is a growing city. "
        f"Transport matters to it. Notices go to 1 Mill Road, {place}. {name} shall reply.\n"
    )
    start = text.index(name)
    draft = Draft(name, start, start + len(name), kind_of(name, described=False))
    found = complete(text, [draft])
    body = found.parties[0]
    assert (body.name, body.kind, body.aliases) == (name, "government", ())
    assert [text[m.start : m.end] for m in found.mentions_of(body.id)] == [name, name]


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Office for River Safety", "government"),
        ("River and Mine Safety Executive", "government"),
        ("Smith and Jones Agency", "company"),
        ("Law Office of Ann Alder", "company"),
        ("Friends of Eastmere", "company"),
        ("Ann Alder", "individual"),
    ],
)
def test_name_with_of_or_for_is_no_person(name: str, kind: str):
    assert kind_of(name, described=False) == kind
