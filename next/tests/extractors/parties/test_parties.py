# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import lexnext
from lexnext.extractors.parties import extract_parties
from lexnext.extractors.parties.introduction import Draft
from lexnext.extractors.parties.legal_forms import strip_form
from lexnext.extractors.parties.mentions import find_mentions
from lexnext.extractors.parties.names import read_name
from lexnext.extractors.parties.places import place_code
from lexnext.extractors.parties.plugin import PartyExtractor, PartyRecord, register
from lexnext.extractors.parties.records import Alias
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
    parties = extract_parties(text).parties
    found = {p.name: [a.text for a in p.aliases if a.stated] for p in parties}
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


def test_list_of_public_bodies_without_labels():
    text = (
        "This document sets out the partnership agreement between the Home Office (HO), Alder "
        "Health Security Agency, the Department of Health and Social Care and NHS England.\n\n"
        "1. Purpose\n\nHO will share data. The Department will pay."
    )
    result = extract_parties(text)
    assert [p.name for p in result.parties] == [
        "Home Office",
        "Alder Health Security Agency",
        "Department of Health and Social Care",
        "NHS England",
    ]
    assert "HO" in [a.text for a in result.parties[0].aliases]


def test_institutes_named_after_a_nation():
    text = (
        "MEMORANDUM OF UNDERSTANDING\n\nBETWEEN\n\nTHE DEPARTMENT FOR THE ECONOMY AND\n\n"
        "THE INSTITUTE OF CHARTERED SURVEYORS IN ENGLAND AND WALES; and, THE INSTITUTE OF "
        "CHARTERED SURVEYORS OF SCOTLAND\n\n1. Purpose"
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "DEPARTMENT FOR THE ECONOMY",
        "INSTITUTE OF CHARTERED SURVEYORS IN ENGLAND AND WALES",
        "INSTITUTE OF CHARTERED SURVEYORS OF SCOTLAND",
    ]


def test_names_left_to_an_appendix():
    text = (
        "THIS AGREEMENT is made BETWEEN THE GAS COUNCIL (hereinafter called “the Council”) of the "
        "one part and the TRADE UNIONS whose names are set out in the Appendix 1 to this Agreement "
        "of the other part\n\nWHEREAS:\n\n1. The Council shall pay.\n\nAPPENDIX 1\n\n"
        "Alder Workers Union\n\nBirch and Cedar Officers Association\n\nAPPENDIX 2\n\n"
        "Dale Staff Union\n"
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "THE GAS COUNCIL",
        "Alder Workers Union",
        "Birch and Cedar Officers Association",
    ]


def test_roles_printed_one_on_each_line():
    text = (
        "MODEL TENANCY AGREEMENT\n\n1 This Agreement is between:\n\nThe Landlord\n\n"
        "The Tenant or Tenants\n\nThe Guarantor (if applicable)\n\n1.1 Start Date\n\n"
        "The tenant must pay the rent. The landlord must repair the roof."
    )
    result = extract_parties(text)
    assert [p.role for p in result.parties] == ["Landlord", "Tenant", "Guarantor"]
    assert "landlord" in [text[m.start : m.end] for m in result.mentions]


def test_agency_known_by_its_initials():
    text = (
        "The Customer shall pay AHA. “AHA” shall mean the Alder Health Agency. AHA shall test the "
        "samples. AHA may refuse them. AHA will report. The Customer shall send samples. The "
        "Customer must label them. The Customer may complain."
    )
    parties = extract_parties(text).parties
    assert [(p.name, p.role) for p in parties] == [
        (None, "Customer"),
        ("Alder Health Agency", None),
    ]


def test_template_with_names_in_brackets():
    text = (
        "Between [local authority's name] and [childminder agency's name].\n\n"
        "[Local authority's name] agrees to send a pack to [childminder agency's name]. "
        "[Childminder agency's name] agrees to send a list to [local authority's name]."
    )
    parties = extract_parties(text).parties
    assert [p.role for p in parties] == ["local authority", "childminder agency"]


def test_public_body_writing_to_you():
    text = (
        "Dale Homes England makes this grant offer. You must keep records. You must insure. You "
        "will report each year. Homes England may stop paying. Homes England will visit. Homes "
        "England may audit."
    )
    parties = extract_parties(text).parties
    assert [p.name for p in parties] == ["Homes England", None]
    assert [a.text for a in parties[1].aliases] == ["you"]


def test_the_borough_stands_for_its_full_name():
    text = (
        'This Agreement is between the Borough of Alder and Tern Limited (the "Contractor").\n\n'
        "The Borough shall pay. The Borough may inspect. The Contractor shall work for the Borough."
    )
    result = extract_parties(text)
    assert "Borough" in [a.text for a in result.parties[0].aliases]


def test_initials_two_labels_and_later_label():
    assert roles(
        "This agreement is between R. C. Tern Enterprises, LLC, a Texas limited liability company, "
        'referred to in this Agreement as "Company" or "Tern", and Alder Oil, Inc., a Delaware '
        'corporation, referred to in this agreement as "Sponsor" or "Alder".\n\nWHEREAS'
    ) == [
        ("R. C. Tern Enterprises, LLC", ["Company", "Tern"]),
        ("Alder Oil, Inc.", ["Sponsor", "Alder"]),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "made between Sy and(“Grantee)",
        "between Company and(“Participant)",
        "between Mo“y)and(“Participant)",
        "\n\nset forth\nby(“Holder)",
    ],
)
def test_label_with_no_name_has_a_place(text: str):
    assert all(p.start < p.end for p in extract_parties(text).parties)


def test_party_named_in_the_definitions():
    text = (
        "FRAMEWORK TERMS\n\n1.1. “Authority” means the Secretary of State for Work and "
        "Pensions.\n\n1.2. “Contractor” means Tern Limited.\n\nThe Authority shall pay. The "
        "Authority may audit. "
        "The Contractor shall work. The Contractor must report."
    )
    assert roles(text) == [
        ("Secretary of State for Work and Pensions", ["Authority"]),
        ("Tern Limited", ["Contractor"]),
    ]


def test_title_page_with_a_blank_for_one_side():
    text = "THE COAL AUTHORITY\n\n AND\n\n [TENANT]\n\n MINING\n LEASE\n\nThe Tenant shall pay."
    parties = extract_parties(text).parties
    assert [(p.name, p.role) for p in parties] == [("THE COAL AUTHORITY", None), (None, "Tenant")]


def test_one_company_on_each_line():
    text = (
        "This Guaranty is made by and among\n\nAlder Oil, Inc.\nBirch Gas Holdings, LLC\n"
        'Cedar Pipe, L.P.\n\nand Tern Bank, N.A. (the "Lender").\n\nWHEREAS'
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "Alder Oil, Inc.",
        "Birch Gas Holdings, LLC",
        "Cedar Pipe, L.P.",
        "Tern Bank, N.A.",
    ]


def test_label_belongs_to_the_name_before_it():
    text = (
        "AGREEMENT\n\nBETWEEN THE ALDER DEPARTMENT OF ROADS,\n\nTHE BIRCH AID SOCIETY, INC. "
        "AND\n\nTERN HOLDINGS, INC.\n\n1. Under the Access Act of 1990 (“AA”), the Alder "
        "Department of Roads (“AlDOT”), the Birch Aid Society, Inc. (“BAS”) and Tern "
        "Holdings, Inc. (“Tern”) enter into this Agreement."
    )
    parties = extract_parties(text).parties
    found = {p.name: [a.text for a in p.aliases if a.stated] for p in parties}
    assert sorted(found.values()) == [["AlDOT"], ["BAS"], ["Tern"]]


def test_two_blanks_with_alternatives_are_two_parties():
    text = (
        "Parties:\n\n[NAME OF INDIVIDUAL] of [address]\n\nOR\n\n[NAME OF COMPANY], a company\n\n"
        "(the Recipient)\n\nand\n\n[NAME OF INDIVIDUAL] of [address]\n\nOR\n\n[NAME OF COMPANY], "
        "a company\n\n(the Discloser)\n\n1. The Discloser will share data with the Recipient."
    )
    assert [p.role for p in extract_parties(text).parties] == ["Recipient", "Discloser"]


def test_department_of_justice_speaks_for_the_united_states():
    text = (
        "SETTLEMENT AGREEMENT\n\nBETWEEN\n\nTHE UNITED STATES OF AMERICA\n\nAND\n\n"
        "THE CITY OF ALDER\n\n1. A complaint was filed with the United States "
        'Department of Justice, Civil Rights Division ("the Department"). It may inspect. '
        "The City shall report to the Department. The Department of Energy may object."
    )
    result = extract_parties(text)
    assert [p.name for p in result.parties] == ["THE UNITED STATES OF AMERICA", "THE CITY OF ALDER"]
    spots = [text[m.start : m.end] for m in result.mentions_of(result.parties[0].id)]
    assert spots.count("Department") == 2


def test_minister_named_only_in_the_definitions():
    text = (
        "“Agreement” means the agreement between the Secretary of State and the Customer.\n\n"
        "“Secretary of State” means the Secretary of State for Transport.\n\nThe Customer shall "
        "pay. The Customer must insure. The Customer may complain to the Secretary of State."
    )
    parties = extract_parties(text).parties
    assert sorted(p.name or p.role or "" for p in parties) == [
        "Customer",
        "Secretary of State for Transport",
    ]


def test_minister_and_licensee_named_in_model_clauses():
    text = (
        "“the Licensee” means the person to whom this licence is granted;\n\n"
        "“the Minister” means the Secretary of State for Trade and Industry;\n\n"
        "The Licensee shall pay. The Licensee shall keep records. The Licensee must report. "
        "The Minister may revoke this licence. The Minister may inspect. The Minister shall reply."
    )
    parties = extract_parties(text).parties
    assert [(p.name, p.role) for p in parties] == [
        (None, "Licensee"),
        ("Secretary of State for Trade and Industry", "Minister"),
    ]


def test_security_form_with_roles_only():
    text = (
        "SECURITY AGREEMENT\n\nFor value received, the Debtor grants to Secured Party a security "
        "interest. Debtor shall insure. Debtor must pay. Debtor will report. Secured Party may "
        "inspect. Secured Party may sell. Secured Party shall give notice."
    )
    assert [p.role for p in extract_parties(text).parties] == ["Debtor", "Secured Party"]


@pytest.mark.parametrize("group", ["the persons who have signed", "each Person identified below"])
def test_anybody_is_not_a_party(group: str):
    text = (
        'This Agreement is made by and between Alder Oil, Inc., a corporation (the "Company"), '
        f"and {group}.\n\nWHEREAS"
    )
    assert [p.name for p in extract_parties(text).parties] == ["Alder Oil, Inc."]


def test_board_in_a_definition_is_not_a_party():
    text = (
        "Alder Oil, Inc. Severance Plan\n\n“Administrator” means the Board of Directors of Alder "
        "Oil, Inc. The Administrator shall decide. The Administrator may delegate."
    )
    assert [p.name for p in extract_parties(text).parties] == ["Alder Oil, Inc."]


def test_collectively_is_not_a_name():
    text = (
        "This Agreement is between ALDER OIL, INC. AND BIRCH OIL, INC., COLLECTIVELY, AS SELLER, "
        "and TERN LIMITED, as Buyer.\n\nWHEREAS"
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "ALDER OIL, INC.",
        "BIRCH OIL, INC.",
        "TERN LIMITED",
    ]


def test_country_and_company_are_two_parties():
    text = (
        "This Agreement is made between the Commonwealth of Australia and Tern Bay Pty Limited "
        '(the "Company").\n\nWHEREAS'
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "Commonwealth of Australia",
        "Tern Bay Pty Limited",
    ]


def test_name_broken_over_a_line_is_read_once():
    text = (
        "IN WITNESS WHEREOF\n\nALDER BANK\nINC., AS AGENT FOR THE FIRST LIEN LENDERS\n\n"
        "By: /s/ Ann Reed\nName: Ann Reed\nTitle: Director\n"
    )
    assert [p.name for p in extract_parties(text).parties] == ["ALDER BANK INC."]


def test_end_of_a_name_on_the_next_line_is_not_a_party():
    text = (
        "This Severance Agreement is entered into by and between Ann Reed (“you” or “your”) and\n"
        "TERNCO Pharmaceuticals, Inc. (the “Company”) pursuant to the TERNCO\n"
        "Pharmaceuticals, Inc. Severance Plan (“Plan”).\n\nYou shall sign."
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "Ann Reed",
        "TERNCO Pharmaceuticals, Inc.",
    ]


def test_a_name_before_as_the_representative_ends_cleanly():
    """Signature blocks set in columns pad every line with spaces."""
    lines = (
        "ALDER ACQUISITION CORP.",
        "By:        /s/ Dana Example",
        "           Title:   Chief Executive Officer",
        "BIRCH CAPITAL MARKETS, LLC,",
        "",
        "AS THE REPRESENTATIVE OF THE",
        "UNDERWRITERS",
        "",
        "By:        /s/ Robin Example",
    )
    text = "\n".join(f"  {line:75}" for line in lines)
    found = lexnext.extract(text, kinds=["party"]).of_kind("party")
    assert [e.value.name for e in found] == [
        "ALDER ACQUISITION CORP.",
        "BIRCH CAPITAL MARKETS, LLC",
    ]


def test_a_short_form_that_ends_in_a_space_is_still_found():
    text = "Alder Stock Transfer shall keep the register."
    form = Alias("Alder Stock Transfer ", 0, 21, is_role=False)
    draft = Draft("Alder Stock Transfer & Trust Company", 0, 20)
    (mention,) = find_mentions(text, [draft], ["party-1"], [[form]])
    assert text[mention.start : mention.end] == "Alder Stock Transfer"
