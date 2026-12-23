"""Texts that used to crash an extractor or keep it busy for minutes."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import time
from collections.abc import Callable
from decimal import Decimal
from unittest.mock import patch

import pytest
from num2words import num2words

from lexnlp.extract.common.annotations.phrase_position_finder import PhrasePositionFinder
from lexnlp.extract.common.date_parsing.datefinder import DateFinder, find_dates
from lexnlp.extract.common.preprocessing.html_cleaner import clean_html, extract_clauses, html_to_text
from lexnlp.extract.de.court_citations import get_court_citation_list
from lexnlp.extract.de.dates import get_date_annotation_list as get_de_dates
from lexnlp.extract.de.definitions import get_definition_list as get_de_definitions
from lexnlp.extract.de.durations import get_duration_list as get_de_durations
from lexnlp.extract.de.percents import get_percent_list as get_de_percents
from lexnlp.extract.en.acts import get_act_list
from lexnlp.extract.en.amounts import cleanup, find_unit, get_amount_annotation_list, get_amount_list, get_np, text2num
from lexnlp.extract.en.copyright import get_copyright_list
from lexnlp.extract.en.durations import get_duration_list
from lexnlp.extract.en.entities.nltk_maxent import get_companies, get_parties_as
from lexnlp.extract.en.money import get_money_list
from lexnlp.extract.en.percents import get_percent_list
from lexnlp.extract.en.regulations import get_regulation_list
from lexnlp.extract.en.trademarks import get_trademark_list
from lexnlp.extract.en.urls import get_url_list
from lexnlp.extract.es.definitions import get_definition_list as get_es_definitions
from lexnlp.extract.es.numbers import get_amount_annotations as get_es_amounts
from lexnlp.extract.pt.amounts import get_amount_list as get_pt_amounts
from lexnlp.extract.pt.definitions import get_definition_list as get_pt_definitions
from lexnlp.extract.pt.money import get_money_list as get_pt_money
from lexnlp.extract.pt.trademarks import get_entity_suffix_list
from lexnlp.nlp.en.segments.paragraphs import get_paragraph_list
from lexnlp.nlp.en.segments.sections import get_sections_re

# Every case below takes well under a second. Before the fixes they took from ten
# seconds to effectively forever.
TIME_LIMIT = 6.0

HANGS: list[tuple[str, Callable, str, int | None]] = [
    ("url-dot-leader", get_url_list, "See www.example.com" + "." * 40 + " 12", 1),
    ("de-percent-digits", get_de_percents, "1" * 3000 + " und 5 Prozent", 1),
    ("de-percent-dots", get_de_percents, "Anlage " + "." * 3000 + " 5 Prozent", 1),
    ("en-duration-dots", get_duration_list, "Schedule " + "." * 3000 + " within 5 days", 1),
    ("en-percent-dots", get_percent_list, "Schedule " + "." * 3000 + " is 5 percent", 1),
    ("en-money-digits", get_money_list, "1" * 3000 + " or 5 dollars", 1),
    ("de-date-digits", get_de_dates, "1" * 2000 + " am 5. Oktober 2011", 1),
    ("es-quotes", get_es_definitions, '"a ' * 3000, 0),
    ("de-im-sinne", get_de_definitions, "a " * 3000, 0),
    ("pt-spaces", get_pt_definitions, " " * 4000, 0),
    ("de-duration-words", get_de_durations, "ein " * 2000 + "und dann 5 Tage", 1),
    ("en-duration-words", get_duration_list, "one " * 2000 + "and then 5 days", 1),
    ("pt-money-words", get_pt_money, "um " * 2500 + "; R$ 5,00", 1),
    ("en-amount-digits", get_amount_list, "1" * 12000, 0),
    ("en-amount-headings", get_amount_list, "\n1. " * 1000, 1000),
    ("en-act-titles", get_act_list, "Aa   " * 2000 + "; the Clean Air Act of 1970", 1),
    ("en-regulation-digits", get_regulation_list, "1" * 40000 + "; 123 Stat. 45", 1),
    ("en-company-banks", lambda text: list(get_companies(text)), "Bank " * 2000 + "; Acme, Inc.", None),
    ("en-trademark-letters", get_trademark_list, "A" * 12000 + " (Widget™)", 1),
    ("en-copyright-percents", get_copyright_list, "% " * 5000 + "© 2019 Acme Corp", None),
    ("en-url-dots", get_url_list, "a." * 8000 + " www.example.com", 1),
    ("number-table", lambda text: list(find_dates(text)), "1.5 " * 2500, 0),
    ("pt-company-letters", get_entity_suffix_list, "A" * 12000 + " Acme Ltda.", 1),
    ("paragraph-one-line", get_paragraph_list, "a" * 20000, 1),
    ("de-citation-brackets", get_court_citation_list, "(" * 20000, 0),
    ("en-section-blank-lines", lambda text: list(get_sections_re(text)), "Terms:\n" + "\n" * 15000 + "1. Term", None),
    ("en-party-spaces", lambda text: list(get_parties_as(text)), " " * 6000, 0),
]


@pytest.mark.parametrize(("extractor", "text", "found"), [case[1:] for case in HANGS], ids=[case[0] for case in HANGS])
def test_long_runs_finish_quickly(extractor: Callable, text: str, found: int | None) -> None:
    start = time.perf_counter()
    results = extractor(text)
    elapsed = time.perf_counter() - start
    assert elapsed < TIME_LIMIT
    assert found is None or len(results) == found


def test_number_next_to_its_unit_is_still_one_match() -> None:
    assert get_url_list("Visit www.example.com/a(b)c. Or not") == ["www.example.com/a(b)c"]
    assert [a.text for a in get_amount_annotation_list("The fee is 1,000.50 dollars.")] == ["1,000.50 dollars"]


def test_amount_unit_is_taken_from_the_adjacent_text() -> None:
    # The unit used to be the last phrase in the whole document that the text
    # after the amount happened to start with, here the lone "year".
    text = "a term of ten year terms. The first year ends. Each year counts."
    assert get_amount_annotation_list(text)[0].text == "ten year terms"


def test_unit_window_does_not_cut_words() -> None:
    from lexnlp.extract.en.amounts import following_text, preceding_text

    text = "5 " + "word " * 200
    assert following_text(text, 1).endswith(" word")
    assert len(following_text(text, 1)) <= 400
    assert following_text("5" + "x" * 1000, 1) == "x" * 400
    assert len(preceding_text(text, 900)) == 400


def test_portuguese_numbers_longer_than_decimal_precision() -> None:
    digits = "9" * 40
    assert get_pt_amounts(digits) == [Decimal(digits)]
    assert [m["amount"] for m in get_pt_money(f"R$ {digits}")] == [Decimal(digits)]


def test_lone_dot_is_not_a_number() -> None:
    assert cleanup(".") == ""


def test_html_with_lone_surrogates() -> None:
    html = "<p>caf\udce9 contract</p>"
    assert html_to_text(html) == "caf\ufffd contract"
    assert "caf\ufffd contract" in clean_html(html)
    assert extract_clauses(html) == ["caf\ufffd contract"]


def test_phrase_position_after_the_last_visible_character() -> None:
    found = PhrasePositionFinder.find_phrase_in_source_text("ab   ", ["ab", "zz"])
    assert found == [("ab", 0, 2), ("zz", 0, 0)]


def test_find_dates_without_a_base_date() -> None:
    dates = list(find_dates("Signed on January 15, 2024."))
    assert [(d.year, d.month, d.day) for d in dates] == [(2024, 1, 15)]


def test_find_dates_with_an_oversized_number() -> None:
    assert list(find_dates("9" * 23)) == []


def test_empty_text_has_no_dates() -> None:
    from lexnlp.extract.es.dates import get_date_annotation_list

    assert get_date_annotation_list("") == []


def test_spanish_numbers_longer_than_decimal_precision() -> None:
    digits = "9" * 40
    assert [a.value for a in get_es_amounts(digits)] == [Decimal(digits)]


def test_the_longest_written_numbers_stay_whole() -> None:
    words = num2words(999_999_999_999_999).replace(",", "")
    assert [a.value for a in get_amount_annotation_list(words)] == [Decimal(999_999_999_999_999)]
    assert get_pt_amounts(num2words(999_999_999_999, lang="pt_BR").replace(",", "")) == [Decimal(999_999_999_999)]


@pytest.mark.parametrize("text", ["", " ", "k"])
def test_text2num_without_a_number(text: str) -> None:
    assert text2num(text) is None


@pytest.mark.parametrize("text", ["1.2.3", "1.2.3 million", "1/0"])
def test_text2num_refuses_malformed_digits(text: str) -> None:
    with pytest.raises(ValueError):
        text2num(text)


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("", ""),
        (" shares of stock", ""),
        ("of stock", ""),
        ("shares of stock", "shares"),
        ("common shares which the holder of the notes may sell at any time", "common shares"),
        ("year\nterm", ""),
        ("cash " * 14 + "flow", "cash " * 14 + "flow"),
    ],
)
def test_unit_is_the_phrase_which_touches_the_number(text: str, unit: str) -> None:
    assert find_unit(text) == unit


def test_noun_phrases() -> None:
    assert list(get_np("The holder sells common shares.")) == ["holder", "common shares"]


def test_dates_are_not_looked_for_in_long_tables() -> None:
    finder = DateFinder()
    assert finder.parse_date_string("1 " * 101, {}) is None
    assert finder.parse_date_string("3.5.7.9.1", {}) is None
    with patch("lexnlp.extract.common.date_parsing.datefinder.dateparser.parse") as parse:
        assert finder.parse_date_string("3.5.7.9.1", {}) is None
    parse.assert_not_called()
