# SPDX-License-Identifier: MIT
"""Draft repair suggestions must resolve to actual words without changing any input."""

import re

import pytest

from .. import records, spans


def suggest(text: str, reference: str) -> list[str]:
    quotes = spans.Quotes(text)
    with pytest.raises(spans.QuoteError) as caught:
        quotes.find(reference)
    options = re.findall(r"\d+#\d+\|", str(caught.value).partition("Check exact matches at ")[2])
    assert len(options) <= 4
    words = reference.split("|", 1)[1]
    for option in options:
        start, end = quotes.find(option + words)
        assert text[start:end]
    return options


def test_cross_unit_words_preserve_original_positions_and_fold_typography() -> None:
    text = "\U0001f4c4 Service —\r\n\r\n“cost” is due.\n\nAn unrelated clause."
    quotes = spans.Quotes(text)
    start, end = quotes.find('1|- "cost"')
    assert text[start:end] == "—\r\n\r\n“cost”"
    assert suggest(text, '3|- "cost"') == ["1#1|"]
    assert suggest(text, '0|Service - "cost"') == ["1#1|"]


def test_occurrences_are_numbered_in_their_actual_units() -> None:
    text = "Buyer Buyers Buyer\n\nSellers\n\nBuyer."
    assert suggest(text, "2|Buyer") == ["1#1|", "1#2|", "3#1|"]
    assert suggest(text, "8|Buy") == []
    assert suggest(text, "3|Buyerx") == []
    assert suggest(text, "1|Seller") == []


def test_locations_omit_unusable_ends_and_partial_words() -> None:
    text = "shall pay\n\nthe fee\n\nshall pay feeSimple"
    assert suggest(text, "3|shall >> fee") == ["1#1|"]
    assert suggest(text, "2|shall >> no such ending") == []
    assert suggest(text, "0|shall >> fees") == []


def test_one_unit_slips_prioritise_neighbours_even_late_in_a_long_contract() -> None:
    text = "Buyer.\n\n" * 25 + "Nobody.\n\nBuyer."
    options = suggest(text, "26|Buyer")
    assert len(options) == 4
    assert options[:2] == ["25#1|", "27#1|"]
    assert len(set(options)) == 4


def test_repeated_phrases_surface_the_nearest_units_even_when_neither_is_adjacent() -> None:
    text = "Buyer.\n\n" * 24 + "Buyer Buyer.\n\nOne.\n\nTwo.\n\nThree.\n\nBuyer."
    assert suggest(text, "27|Buyer") == ["25#1|", "25#2|", "29#1|", "24#1|"]


def test_nearby_heads_still_need_an_exact_later_ending() -> None:
    text = "shall pay.\n\n" * 20 + "shall pay, shall pay.\n\nfee.\n\nOther.\n\nOther.\n\nshall pay."
    assert suggest(text, "23|shall >> fee") == ["21#1|", "21#2|", "20#1|", "19#1|"]


def test_a_unique_alternative_is_still_an_error_with_the_field_name() -> None:
    draft = {"norms": [{"id": "n2", "type": "obligation", "action": "1|pay the fee"}]}
    _, problems = records.build(draft, "Summary.\n\nBuyer shall pay the fee.")
    assert any("norms n2 action" in p and "2#1|" in p for p in problems)
    assert draft["norms"][0]["action"] == "1|pay the fee"


def test_a_quote_may_start_at_the_last_character_of_a_unit() -> None:
    text = "Pay A\n\nB\n\nC\n\nA\n\nB"
    quotes = spans.Quotes(text)
    for number in [1, 4]:
        start, end = quotes.find(f"{number}|A B")
        assert text[start:end] == "A\n\nB"
    assert suggest(text, "2|A B") == ["1#1|", "4#1|"]
