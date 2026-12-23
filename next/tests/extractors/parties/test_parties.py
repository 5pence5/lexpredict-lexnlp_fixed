# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import lexnext
from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.legal_forms import strip_form
from lexnext.extractors.parties.names import read_name
from lexnext.extractors.parties.places import place_code
from lexnext.extractors.parties.plugin import PartyExtractor, PartyRecord, register
from lexnext.testing import check_extractor, check_hostile, check_scaling

_spec = importlib.util.spec_from_file_location("samples", Path(__file__).with_name("samples.py"))
assert _spec
assert _spec.loader
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def words(text, items):
    return [text[i.start : i.end] for i in items]


def test_full_record():
    supplier, buyer = extract_parties(S.US).parties
    assert supplier.name == "Harbor Tooling, Inc."
    assert supplier.kind == "company"
    assert [a.text for a in supplier.aliases if a.stated] == ["Supplier", "Harbor"]
    assert (supplier.role, supplier.capacity, supplier.capacity_source) == (
        "Supplier",
        "supplier",
        "role",
    )
    assert supplier.entity_type.text == "corporation"
    assert (supplier.jurisdiction.text, supplier.jurisdiction_code) == ("Delaware", "US-DE")
    assert supplier.address.text == "410 Mill Road, Suite 12, Dayton, OH 45402"
    assert [(s.name, s.title) for s in supplier.signatories] == [("Dana Whitlow", "President")]
    assert buyer.entity_type.text == "limited liability company"
    assert buyer.address.text == "77 Pine Street, Austin, TX 78701"
    assert [(s.name, s.title) for s in buyer.signatories] == [("Omar Reyes", "Managing Director")]


def test_values_point_at_their_text():
    for text in S.ALL:
        for party in extract_parties(text).parties:
            if party.name:
                assert " ".join(text[party.start : party.end].split()) == party.name
            for value in (
                party.entity_type,
                party.jurisdiction,
                party.address,
                party.registration_number,
            ):
                if value:
                    assert " ".join(text[value.start : value.end].split()) == value.text
            for alias in party.aliases:
                assert " ".join(text[alias.start : alias.end].split()) == alias.text


def test_united_kingdom_parties():
    company, person = extract_parties(S.UK).parties
    assert company.name == "NORTHGATE RAIL LIMITED"
    assert company.jurisdiction_code == "GB-EAW"
    assert company.registration_number.text == "01234567"
    assert company.address.text == "8 Quay Street, Leeds, LS1 4DY"
    assert (person.name, person.kind, person.role) == ("ISLA MACRAE", "individual", "Consultant")
    assert person.address.text == "14 Shore Road, Oban, PA34 4AB"


def test_letter_without_between():
    parties = extract_parties(S.LETTER).parties
    assert [(p.name, p.role) for p in parties] == [
        ("Copper Vale Bancorp, Inc.", "Company"),
        ("Copper Vale Savings Bank", "Bank"),
        ("Larch, Moon & Co.", "Agent"),
    ]


def test_form_layout():
    parties = extract_parties(S.FORM).parties
    assert [(p.name, p.role) for p in parties] == [
        ("Lotus Data Technology Co., Ltd.", "Party A"),
        ("Riverstone Leasing Co., Ltd.", "Party B"),
    ]


def test_stacked_signatures_in_another_order():
    sponsor, speedway = extract_parties(S.STACKED).parties
    assert [(s.name, s.title) for s in sponsor.signatories] == [
        ("Peter Lindqvist", "Chief Financial Officer")
    ]
    assert [(s.name, s.title) for s in speedway.signatories] == [("Ruth Okafor", "President")]
    assert speedway.capacity == "sponsored_party"
    assert speedway.capacity_source == "text"


def test_blank_name_is_unknown_not_invented():
    licensor, licensee = extract_parties(S.BLANK).parties
    assert licensor.name == "Quill Software, Inc."
    assert licensee.name is None
    assert licensee.role == "Licensee"


def test_joint_label_covers_its_parties():
    result = extract_parties(S.JOINT)
    alder, birch, cedar = result.parties
    joint = [m for m in result.mentions if len(m.party_ids) == 2]
    assert {S.JOINT[m.start : m.end] for m in joint} == {"Sellers"}
    assert joint[0].party_ids == (alder.id, birch.id)
    assert "Sellers" not in [a.text for a in cedar.aliases]


def test_defined_terms_are_not_mentions():
    result = extract_parties(S.US)
    at = S.US.index("Supplier Warranty")
    assert not any(m.start == at for m in result.mentions)
    assert "Supplier" in words(S.US, result.mentions_of("party-1"))


@pytest.mark.parametrize(
    ("phrase", "word", "expected"),
    [
        ("Either Party may end", "Either Party", ("party-1", "party-2")),
        ("fails to pay, the other Party", "the other Party", ("party-1",)),
        ("provided that it remains", "it", ("party-1",)),
        ("Buyer and its affiliates", "its", ("party-2",)),
    ],
)
def test_references(phrase, word, expected):
    at = S.US.index(phrase) + phrase.index(word)
    found = [r for r in extract_parties(S.US).references if r.start == at]
    assert [r.party_ids for r in found] == [expected]


@pytest.mark.parametrize(
    "text", ["", " ", "No contract here.", "between", "by and between (", "()"]
)
def test_nothing_to_find(text):
    assert extract_parties(text).parties == ()


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Keefe, Birch & Woods, Inc. and", "Keefe, Birch & Woods, Inc."),
        ("Alma Laboratories, (Bermuda) Ltd., a", "Alma Laboratories, (Bermuda) Ltd."),
        ("Fenton (USA) Inc., a California", "Fenton (USA) Inc."),
        ("e.l.k. Beauty, Inc., a Delaware", "e.l.k. Beauty, Inc."),
        ("iHarbor, Inc.", "iHarbor, Inc."),
        ("John Smith and Acme, Inc.", "John Smith"),
        ("TOWN OF ELMTON, VIRGINIA, a", "TOWN OF ELMTON, VIRGINIA"),
        ("Platinum Arbitrage Fund I LP (", "Platinum Arbitrage Fund I LP"),
        ("Müller Maschinen GmbH & Co. KG, a", "Müller Maschinen GmbH & Co. KG"),
    ],
)
def test_names(text, name):
    span = read_name(text, 0, len(text))
    assert span
    assert text[slice(*span)] == name


def test_small_helpers():
    assert strip_form("Acme Trading Co., Ltd.") == "Acme Trading"
    assert strip_form("Limited") == "Limited"
    assert place_code("State of Delaware") == "US-DE"
    assert place_code("England and Wales") == "GB-EAW"
    assert place_code("Atlantis") is None


def test_plugin_through_the_engine():
    result = lexnext.extract(S.US, locale="en-US", extractors=["parties.contract"])
    parties = [e for e in result if e.kind == "party"]
    assert [e.value.role for e in parties] == ["Supplier", "Buyer"]
    assert isinstance(parties[0].value, PartyRecord)
    assert [p.role for p in parties[0].parts][:2] == ["name", "role"]
    assert all(e.confidence is None for e in result)


def test_plugin_rules():
    check_extractor(PartyExtractor(), S.ALL, "en", setup=register)


def test_plugin_scales():
    check_scaling(PartyExtractor(), S.US, setup=register)


def test_plugin_survives_hostile_text():
    extra = [
        'between A, Inc. ("B") and ',
        "By: /s/ A B ",
        "the other party ",
        "a Delaware ",
        "Name: ",
        'Co., ("',
    ]
    check_hostile(PartyExtractor(), setup=register, extra=extra)


def test_title_page_names_the_parties_when_no_sentence_does():
    state, hire = extract_parties(S.TITLE_PAGE).parties
    assert (state.name, state.kind) == ("THE UNITED STATES OF AMERICA", "government")
    assert hire.name == "HARBOR CAR HIRE SYSTEMS, INC."
    assert [a.text for a in hire.aliases if a.stated] == ["Harbor"]


def test_companies_that_differ_only_in_their_ending_stay_apart():
    result = extract_parties(S.SISTER_COMPANIES)
    assert [p.name for p in result.parties] == [
        "Quill Biotech LLC",
        "Quill Biotech Limited",
        "Tern Clinics, Inc.",
    ]
    assert [p.signatories[0].name for p in result.parties] == [
        "Mara Lindqvist",
        "Owen Achterberg",
        "Priya Castellanos",
    ]
    assert ["Sponsor" in {a.text for a in p.aliases} for p in result.parties] == [True, True, False]


def test_company_printed_under_the_signature():
    quill, tern = extract_parties(S.SIGNED_ABOVE).parties
    assert (quill.signatories[0].name, quill.signatories[0].title) == (
        "Owen Achterberg",
        "Director",
    )
    assert (tern.signatories[0].name, tern.signatories[0].title) == ("Mara Lindqvist", "President")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (S.OFFER_LETTER, {"Mara Lindqvist": [], "Quill Foods Inc.": ["Company"]}),
        (S.NOTE, {"Tern Bakery Ltd.": ["Borrower"], "Quill Lending LLC": ["Lender"]}),
        (S.AWARD, {"Priya Castellanos": ["Participant"], "Quill Foods Inc.": ["Company"]}),
        (S.MEMO, {"Priya Castellanos": [], "Quill Foods Inc.": ["Company"]}),
        (S.PLAN, {"Quill Foods Inc.": []}),
    ],
    ids=["letter", "note", "award", "memo", "plan"],
)
def test_documents_that_never_say_between(text, expected):
    found = {p.name: [a.text for a in p.aliases if a.stated] for p in extract_parties(text).parties}
    assert found == expected


def test_quotes_left_as_control_characters():
    result = extract_parties(S.OLD_WEB_QUOTES)
    assert [[a.text for a in p.aliases if a.stated] for p in result.parties] == [
        ["Quill"],
        ["Tern"],
    ]
    assert S.OLD_WEB_QUOTES[slice(result.mentions[-1].start, result.mentions[-1].end)] == "Tern"


def test_trust_with_a_series_number():
    names = [p.name for p in extract_parties(S.SERIES_TRUST).parties]
    assert names == ["HARBOR AUTO LEASE TRUST 2031-A", "QUILL SERVICING LLC"]


def test_uk_company_data_processor_and_amended_licence():
    buyer, processor = extract_parties(
        "This Agreement is between Quill Foods plc, a company registered in Scotland "
        '(the "Buyer"), and Tern Cloud GmbH (the "Processor").'
    ).parties
    assert (buyer.name, buyer.jurisdiction_code) == ("Quill Foods plc", "GB-SCT")
    assert (processor.role, processor.capacity == "manufacturer") == ("Processor", False)
    amended = extract_parties(
        'This Amendment is made between Tern Software Ltd ("Licensor") and Quill Press Ltd '
        '("Licensee") and amends the Licence Agreement dated 12 January 2022 (the "Licence").'
    )
    assert [a.text for a in amended.parties[1].aliases if a.stated] == ["Licensee"]


def test_parties_that_only_the_signature_pages_name():
    result = extract_parties(S.SIGNATURE_PAGE_LENDERS)
    assert [(p.name, p.role) for p in result.parties] == [
        ("Quill Foods Inc.", "Borrower"),
        ("Tern National Bank", "Administrative Agent"),
        ("HARBOR SAVINGS BANK", "Lender"),
        ("ORCHARD CREDIT UNION, LLC", "Lenders"),
        ("MILL ROAD FUND II, L.P.", "Lenders"),
    ]
    assert not result.parties[2].in_introduction


def test_name_broken_by_a_blank_line():
    names = [p.name for p in extract_parties(S.WRAPPED_LINES).parties]
    assert names == ["Quill Foods Inc.", "Tern National Bank"]


@pytest.mark.parametrize(
    "name",
    [
        "Port Authority of New York and New Jersey",
        "Harbor Hotels and Resorts, Inc.",
        "Quill Bottling Co. Consolidated",
        "Harbor Bank, Dayton, NA",
        "HARBOR OPERATING LIMITED PARTNERSHIP",
        "Harbor Auto Receivables 2031-4 Owner Trust",
        'Priya "Pip" Castellanos',
        "2quill bio, Inc.",
    ],
)
def test_harder_names(name):
    text = f"{name}, with an office in Dayton"
    assert text[slice(*read_name(text, 0, len(text)))] == name


def roles(text):
    return [
        (p.name, [a.text for a in p.aliases if a.stated]) for p in extract_parties(text).parties
    ]


def test_roles_given_with_as():
    assert roles(
        "This Agreement is among Alder Funding LLC, as Transferor, Alder US, Inc., as Performance "
        "Guarantor, and Birch Bank, as Administrative Agent and Collateral Agent.\n\nWHEREAS"
    ) == [
        ("Alder Funding LLC", ["Transferor"]),
        ("Alder US, Inc.", ["Performance Guarantor"]),
        ("Birch Bank", ["Administrative Agent", "Collateral Agent"]),
    ]


def test_job_title_is_not_a_party():
    assert roles(
        'This Agreement is between Quill Foods Inc. (the "Company") and John Q. Sample, Chairman '
        'and Chief Executive Officer of the Company (the "Executive").\n\nWHEREAS'
    ) == [("Quill Foods Inc.", ["Company"]), ("John Q. Sample", ["Executive"])]


def test_two_labels_in_a_letter():
    assert roles(
        "May 3, 2021\n\nAnn Reed\n4 Mill Road\n\nDear Ann:\n\nWe offer you the position of Vice "
        'President of Alder Holdings, Inc. ("Alder" or the "Company").'
    ) == [("Ann Reed", []), ("Alder Holdings, Inc.", ["Alder", "Company"])]


def test_farm_credit_lenders_share_a_label():
    assert roles(
        'This Loan Agreement is made between Cedar Farms, Inc. ("Borrower") and Alder Bank, PCA '
        'and Birch Bank, FLCA (collectively, "Lender").\n\nWHEREAS'
    ) == [
        ("Cedar Farms, Inc.", ["Borrower"]),
        ("Alder Bank, PCA", ["Lender"]),
        ("Birch Bank, FLCA", ["Lender"]),
    ]


def test_news_has_no_parties():
    text = 'FOR IMMEDIATE RELEASE\n\nQuill Foods Inc. (the "Company") today said sales rose.'
    assert not extract_parties(text).parties


def test_initials_on_a_form_give_a_clean_span():
    text = 'Employee:M G\nGrant Date: May 1\n\nQuill Foods Inc. (the "Company") grants shares.'
    found = lexnext.extract(text, locale="en-US", kinds={"party"})
    assert len(found.extractions) == 2


def test_form_that_only_uses_roles():
    text = (
        "PROMISSORY NOTE\n\nBorrower must pay the Loan monthly. Borrower must keep records. "
        "Borrower will insure the Collateral. Lender may inspect the records. Lender may demand "
        "payment. Without notice, Lender will not waive a default. An Affiliate may not object."
    )
    assert [(p.name, p.role) for p in extract_parties(text).parties] == [
        (None, "Borrower"),
        (None, "Lender"),
    ]


def test_blank_where_a_name_goes():
    text = (
        "THIS LEASE is entered into by and between the United States of America (Lessor), acting "
        "through the River Survey Service (RSS), and (Lessee).\n\nWITNESSETH THAT: rent is due."
    )
    assert roles(text) == [("United States of America", ["Lessor", "RSS"]), (None, ["Lessee"])]


@pytest.mark.parametrize(
    "name",
    [
        "SECRETARY OF STATE FOR RIVERS, CULTURE, MEDIA AND SPORT",
        "Homes and Communities Agency",
        "National Institute of Standards and Technology",
        "United States Department of Justice, Civil Rights Division, Employee Rights Section",
    ],
)
def test_long_names_of_public_bodies(name):
    text = f'{name} ("Agency"), with an office in Dayton'
    assert text[slice(*read_name(text, 0, len(text)))] == name


def test_public_body_and_a_company_stay_apart():
    text = "Department of Energy and Trade Winds, Inc."
    assert text[slice(*read_name(text, 0, len(text)))] == "Department of Energy"


def test_lenders_with_similar_names_all_count():
    text = (
        'This Loan Agreement is between Quill Foods Inc. (the "Borrower") and the lenders party '
        'hereto (the "Lenders").\n\nIN WITNESS WHEREOF, the parties sign.\n\nQUILL FOODS INC.\n\n'
        "By: /s/ Ann Reed\nName: Ann Reed\nTitle: Chairman & CEO\n\n"
        "TERN HARBOR HOLDINGS LLC\n\nTERN HILL HOLDINGS LLC\n\nTULIP HOLDINGS LLC\n\n"
        "By: /s/ Bo Lee\nName: Bo Lee\n"
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "Quill Foods Inc.",
        "TERN HARBOR HOLDINGS LLC",
        "TERN HILL HOLDINGS LLC",
        "TULIP HOLDINGS LLC",
    ]


def test_place_of_residence_is_not_a_party():
    assert roles(
        'This Agreement is between Quill Foods Inc., a Florida corporation (the "Company"), and '
        'Linda Reed, an individual resident in the State of Florida (the "Executive").\n\nWHEREAS'
    ) == [("Quill Foods Inc.", ["Company"]), ("Linda Reed", ["Executive"])]


def test_letter_to_a_nickname():
    text = (
        "QUILL FOODS INC.\n\nJune 30, 2003\n\nMr. Robert P. Reed\n\n20 Mill Road\n\nDear Bob:\n\n"
        'You are an employee of Quill Foods Inc. (the "Company"). We agree as follows.'
    )
    assert {p.name for p in extract_parties(text).parties} == {
        "Robert P. Reed",
        "Quill Foods Inc.",
    }


@pytest.mark.parametrize(
    "name",
    [
        "HARBOR GUARANTY TRUST COMPANY OF NEW YORK",
        "HARBOR BANK TRUST COMPANY AMERICAS",
        "HARBOR BANK LIMITED, MACAU BRANCH",
        "Quill (2010) Inc.",
        "SEVENTH STREET PROPERTIES II",
    ],
)
def test_names_that_were_cut_short(name):
    assert roles(f'This Lease is between {name} (the "Lessor") and Tern Ltd. ("Tern").')[0] == (
        name,
        ["Lessor"],
    )


@pytest.mark.parametrize(
    "name",
    [
        "THE SECRETARY OF STATE FOR TRANSPORT",
        "THE SCOTTISH MINISTERS",
        "His Majesty's Revenue and Customs",
        "THE COAL AUTHORITY",
    ],
)
def test_public_bodies_as_parties(name):
    assert roles(
        f'This Contract is made between:\n\n(1) {name} (the "Authority"); and\n\n'
        '(2) Birch Limited (the "Supplier").\n\nBACKGROUND'
    ) == [(name, ["Authority"]), ("Birch Limited", ["Supplier"])]


def test_employer_without_a_company_ending():
    text = (
        "May 1, 2020\n\nMs. Ann Reed\n\nDear Ann:\n\nThis letter confirms your employment as the "
        'President and Chief Executive Officer of Alder (the "Company"). You start in June.'
    )
    assert roles(text) == [("Ann Reed", []), ("Alder", ["Company"])]


def test_third_party_named_in_passing_keeps_its_own_label():
    assert roles(
        'This subcontract is made between Ashgrove Construction Limited (the "Contractor") and '
        'Pell & Marsh Groundworks Limited (the "Subcontractor"), for work at the new building of '
        'Harbor Hospitals NHS Trust (the "Employer").\n\n1 Definitions'
    ) == [
        ("Ashgrove Construction Limited", ["Contractor"]),
        ("Pell & Marsh Groundworks Limited", ["Subcontractor"]),
        ("Harbor Hospitals NHS Trust", ["Employer"]),
    ]


def test_postcode_before_a_company():
    text = (
        "This Agreement is by and between INSTITUTE OF MOORLAND AND  ENVIRONMENTAL RESEARCH "
        '("IMER"), having an office at Mill Road, Leith, EH6 7AB, United Kingdom '
        'and TERN, INC. ("TERN").\n\nWHEREAS'
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "INSTITUTE OF MOORLAND AND ENVIRONMENTAL RESEARCH",
        "TERN, INC.",
    ]
