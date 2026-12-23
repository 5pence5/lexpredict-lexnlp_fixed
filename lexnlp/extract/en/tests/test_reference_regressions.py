"""Regression tests for citations, statutes, identifiers, marks, companies and places with wrong values or positions."""

import pytest

from lexnlp.extract.en.acts import get_acts_annotations
from lexnlp.extract.en.citations import get_citation_annotations
from lexnlp.extract.en.copyright import get_copyright_annotations
from lexnlp.extract.en.cusip import get_cusip_annotations
from lexnlp.extract.en.definitions import get_definition_annotations
from lexnlp.extract.en.dict_entities import DictionaryEntry, DictionaryEntryAlias, find_dict_entities
from lexnlp.extract.en.entities.nltk_maxent import get_company_annotations
from lexnlp.extract.en.pii import get_ssn_annotations, get_us_phone_annotations
from lexnlp.extract.en.regulations import get_regulation_annotations
from lexnlp.extract.en.trademarks import get_trademark_annotations
from lexnlp.extract.es.copyrights import get_copyright_annotations as get_es_copyright_annotations


def spans(annotations, text: str) -> list[str]:
    return [text[a.coords[0] : a.coords[1]] for a in annotations]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("413 U. S. 496, 500 (1973)", [(413, "U.S.", 496, "500", None, 1973)]),
        ("100 F.Supp.2d 200 (S.D.N.Y. 2000)", [(100, "F. Supp. 2d", 200, None, "S.D.N.Y.", 2000)]),
        (
            "1 F.2d 1, 2 F.2d 3 (2d Cir. 1990)",
            [(1, "F.2d", 1, None, None, None), (2, "F.2d", 3, None, "2d Cir.", 1990)],
        ),
        (
            "410 U.S. 113, 93 S. Ct. 705, 35 L. Ed. 2d 147 (1973)",
            [
                (410, "U.S.", 113, None, None, None),
                (93, "S. Ct.", 705, None, None, None),
                (35, "L. Ed. 2d", 147, None, None, 1973),
            ],
        ),
        ("5 F.3d 1 (foo) and the later one (1995)", [(5, "F.3d", 1, None, None, None)]),
    ],
)
def test_citations(text, expected):
    found = list(get_citation_annotations(text, engine="regex"))
    assert [(a.volume, a.reporter, a.page, a.page_range, a.court, a.year) for a in found] == expected
    assert spans(found, text) == [a.source for a in found]

    pytest.importorskip("eyecite")
    # eyecite gives the court and year at the end to all parallel citations
    if len(expected) > 1:
        expected = [(*citation[:4], *expected[-1][4:]) for citation in expected]
    found = list(get_citation_annotations(text, engine="eyecite"))
    assert [(a.volume, a.reporter, a.page, a.page_range, a.court, a.year) for a in found] == expected
    assert spans(found, text) == [a.source for a in found]


@pytest.mark.parametrize(
    ("text", "name", "source"),
    [
        ("under 17 CFR 240.10b-5.", "17 CFR 240.10b-5", "Code of Federal Regulations"),
        ("under 17 CFR Part 240,", "17 CFR Part 240", "Code of Federal Regulations"),
        ("under 42 U.S.C. §§ 1981-1983", "42 USC §§ 1981-1983", "United States Code"),
        ("under 15 U.S.C. § 78j(b)", "15 USC § 78j(b)", "United States Code"),
        ("under 19 cfr 351", "19 CFR 351", "Code of Federal Regulations"),
    ],
)
def test_regulations(text, name, source):
    assert [(a.name, a.source) for a in get_regulation_annotations(text)] == [(name, source)]


def test_regulation_title_is_a_whole_number():
    assert list(get_regulation_annotations("item A117 CFR 5")) == []


@pytest.mark.parametrize(
    ("text", "section", "act_name", "year"),
    [
        ("Section 12 of the Securities Act of 1933", "12", "Securities Act", 1933),
        ("§ 7 of the Clayton Act", "7", "Clayton Act", None),
        ("Sections 5, 6 and 7 of the Act", "5, 6 and 7", "Act", None),
        ("Companies Act 2006", "", "Companies Act", 2006),
        ("Freedom of Information Act", "", "Freedom of Information Act", None),
    ],
)
def test_acts(text, section, act_name, year):
    source = f"as provided in {text}, and so on"
    found = list(get_acts_annotations(source))
    assert [(a.section, a.act_name, a.year) for a in found] == [(section, act_name, year)]
    assert spans(found, source) == [text]


def test_ssn_needs_its_form_or_context():
    assert list(get_ssn_annotations("order 123456789, NHS number 943 476 5919, acct 1234-078-05-1120")) == []
    assert list(get_ssn_annotations("900-12-3456, 666-12-3456 and 000-12-3456")) == []
    assert [a.number for a in get_ssn_annotations("SSN: 123456789")] == ["123-45-6789"]
    assert [a.number for a in get_ssn_annotations("Social Security No. 123 45 6789")] == ["123-45-6789"]


@pytest.mark.parametrize("phone", ["212.555.1234", "(212)555-1234", "212-555-1234", "(212) 555-1234"])
def test_phones(phone):
    text = f"call {phone}."
    found = list(get_us_phone_annotations(text))
    assert [a.phone for a in found] == ["(212) 555-1234"]
    assert spans(found, text) == [phone]


def test_nhs_number_is_not_a_phone():
    assert list(get_us_phone_annotations("NHS number 943 476 5919")) == []


def test_neighbouring_trademarks_are_separate():
    text = "We sell Foo™ Bar™ and Baz(R)"
    found = list(get_trademark_annotations(text))
    assert spans(found, text) == ["Foo™", "Bar™", "Baz(R)"]


def test_cusips():
    text = "CUSIP: 037833100 17275R102"
    assert spans(get_cusip_annotations(text), text) == text.split()[1:]
    (tba,) = get_cusip_annotations("trade 01F0406B8 settles")
    assert tba.tba["settlement_month_name"] == "November"


def test_copyright_owner_ends_with_its_name():
    (english,) = get_copyright_annotations("Copyright © 2019 Foo Corp. All rights reserved.")
    assert english.name == "Foo Corp"
    (spanish,) = get_es_copyright_annotations("Copyright © 2019 Acme S.A. Todos los derechos reservados.")
    assert spanish.name == "Acme S.A."


def test_companies_are_separate_and_in_place():
    text = "This is made by\n\n\n   EKR THERAPEUTICS, INC.\n\n and Foo   Bar LLC, a Delaware company."
    found = list(get_company_annotations(text))
    assert [a.name for a in found] == ["EKR THERAPEUTICS", "Foo Bar"]
    assert spans(found, text) == ["EKR THERAPEUTICS, INC.", "Foo   Bar LLC"]
    assert [a.name for a in get_company_annotations("Acme, Inc. and Foo Bar LLC agree.")] == ["Acme", "Foo Bar"]
    assert [a.name for a in get_company_annotations("Johnson and Johnson, Inc. sells")] == ["Johnson and Johnson"]


def test_definition_position_after_characters_with_long_ascii_forms():
    text = "Pay ½ of 5€ or … “Foo Bar” means a bar."
    found = list(get_definition_annotations(text))
    assert spans(found, text) == ["Foo Bar"]


def test_entity_at_the_end_of_the_text_is_whole():
    text = "laws of New York"
    entry = DictionaryEntry(1, "New York", 0, aliases=[DictionaryEntryAlias("New York")])
    assert spans(find_dict_entities(text, [entry], "en"), text) == ["New York"]
