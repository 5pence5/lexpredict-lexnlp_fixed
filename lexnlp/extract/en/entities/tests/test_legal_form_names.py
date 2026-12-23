"""Company names which are read backwards from their legal form."""

import time

import pytest

from lexnlp.config.en.company_types import COMPANY_TYPES
from lexnlp.extract.en.entities.legal_form_names import compile_legal_forms, find_legal_form_names
from lexnlp.extract.en.entities.nltk_maxent import get_companies, get_company_annotations


def _companies(text: str) -> list[tuple[str, str]]:
    return [(ant.name, ant.company_type) for ant in get_company_annotations(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Barclays Services Limited shall pay the fee.", [("Barclays Services", "Limited")]),
        ("The fee is payable by Nestlé S.A. on demand.", [("Nestlé", "S.A")]),
        ("L'Oréal S.A. and Müller Handels GmbH & Co. KG", [("L'Oréal", "S.A"), ("Müller Handels", "GmbH & Co. KG")]),
        ("X Corp. and Amazon.com, Inc. agree.", [("X", "Corp"), ("Amazon.com", "Inc")]),
        ("Yahoo! Inc. and eBay Inc. agree.", [("Yahoo!", "Inc"), ("eBay", "Inc")]),
        ("Rio Tinto Pty. Ltd. and Acme Sdn. Bhd. sign", [("Rio Tinto", "Pty. Ltd"), ("Acme", "Sdn. Bhd")]),
        ("Nanjing Tuniu Technology Co., Ltd. pays", [("Nanjing Tuniu Technology", "Co., Ltd")]),
        ("Cemex S.A. de C.V. sold", [("Cemex", "S.A. de C.V")]),
        ("between APOLLO MANAGEMENT GP, LLC and others", [("APOLLO MANAGEMENT GP", "LLC")]),
        ("Associated Bank, N.A. agrees", [("Associated Bank", "N.A")]),
        ("a Delaware company, XIMAGE corporation,", [("XIMAGE", "corporation")]),
    ],
)
def test_names_and_forms(text, expected):
    assert _companies(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "12 Main Street, Boulder, CO 80301",
        "The Grand Hotel Spa is open.",
        "The Tax Year NA column",
        "The Limited Warranty applies to the Acme limited warranty.",
        "a Delaware Corporation and A DELAWARE LIMITED LIABILITY COMPANY",
        "under Section 3.2 Limited Liability Company Interests",
        "The LLC and the Limited Partnership",
    ],
)
def test_not_a_name(text):
    assert _companies(text) == []


def test_neighbouring_companies_are_separate():
    text = "Acme Inc., Beta LLC, Gamma Corp. and Delta L.P. agree"
    assert _companies(text) == [("Acme", "Inc"), ("Beta", "LLC"), ("Gamma", "Corp"), ("Delta", "L.P")]


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("made between John A. Smith and Acme Holdings, Inc.", "Acme Holdings"),
        ("made between Liquidmetal and DongGuan Eontec Inc.", "DongGuan Eontec"),
        ('Twentieth Century ("Fox"). Fox and Vodafone Group Limited agree', "Vodafone Group"),
        ("Irvine, California 92618 and TrueLink, Inc.", "TrueLink"),
        ("New York Life Insurance and Annuity Corporation", "New York Life Insurance and Annuity"),
        ("Chief Compliance Officer D-Beta One EQ, Ltd.", "D-Beta One EQ"),
        ("Finance Manager MERCK SERONO SA", "MERCK SERONO"),
    ],
)
def test_words_before_the_name(text, name):
    assert [company[0] for company in _companies(text)] == [name]


def test_signature_block_lines_are_not_joined():
    text = "ACME, INC.\n\nBy: John Smith\nTitle: Chief Executive Officer\nBETA LLC\n\nBy: Mary Jones"
    assert _companies(text) == [("ACME", "INC"), ("BETA", "LLC")]


def test_name_wrapped_over_two_lines():
    text = "This agreement is made on the first day of June by Acme\nHoldings, Inc. and its lenders."
    assert _companies(text) == [("Acme Holdings", "Inc")]


def test_coordinates_cover_the_name_and_its_form():
    text = 'Between "ACME,   Inc.", Beta\u00a0LLC. It owns Gamma Corporation. It pays the Bank of New York.'
    spans = [text[slice(*ant.coords)] for ant in get_company_annotations(text)]
    assert spans == ["ACME,   Inc.", "Beta\u00a0LLC", "Gamma Corporation", "Bank of New York"]


def test_abbreviated_name():
    (ant,) = get_company_annotations("AMERICAN GAP LLC (ARG), a Michigan company")
    assert ant.name_abbr == "ARG"


def test_source_is_the_name_in_the_text():
    text = "We met. The deal is between Acme  Holdings, Inc. and others. It ended."
    assert list(get_companies(text, return_source=True)) == [("Acme Holdings", "Inc", "Acme  Holdings, Inc.")]


def test_long_text_is_read_in_linear_time():
    text = "This agreement binds Acme Holdings, Inc. and its lenders.\n" * 20_000
    start = time.perf_counter()
    assert sum(1 for _ in find_legal_form_names(text, compile_legal_forms(COMPANY_TYPES))) == 20_000
    assert time.perf_counter() - start < 30
