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

import pytest

from lexnlp.extract.common.annotations.phrase_position_finder import PhrasePositionFinder
from lexnlp.extract.common.date_parsing.datefinder import find_dates
from lexnlp.extract.common.preprocessing.html_cleaner import clean_html, extract_clauses, html_to_text
from lexnlp.extract.de.dates import get_date_annotation_list as get_de_dates
from lexnlp.extract.de.definitions import get_definition_list as get_de_definitions
from lexnlp.extract.de.percents import get_percent_list as get_de_percents
from lexnlp.extract.en.amounts import cleanup, get_amount_annotation_list
from lexnlp.extract.en.durations import get_duration_list
from lexnlp.extract.en.entities.nltk_maxent import get_parties_as
from lexnlp.extract.en.money import get_money_list
from lexnlp.extract.en.percents import get_percent_list
from lexnlp.extract.en.urls import get_url_list
from lexnlp.extract.es.definitions import get_definition_list as get_es_definitions
from lexnlp.extract.pt.amounts import get_amount_list as get_pt_amounts
from lexnlp.extract.pt.definitions import get_definition_list as get_pt_definitions
from lexnlp.extract.pt.money import get_money_list as get_pt_money

# Every case below takes well under a second. Before the fixes they took from ten
# seconds to effectively forever.
TIME_LIMIT = 6.0

HANGS: list[tuple[str, Callable, str, int]] = [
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
    ("en-party-spaces", lambda text: list(get_parties_as(text)), " " * 6000, 0),
]


@pytest.mark.parametrize(("extractor", "text", "found"), [case[1:] for case in HANGS], ids=[case[0] for case in HANGS])
def test_long_runs_finish_quickly(extractor: Callable, text: str, found: int) -> None:
    start = time.perf_counter()
    results = extractor(text)
    elapsed = time.perf_counter() - start
    assert elapsed < TIME_LIMIT
    assert len(results) == found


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
