"""Regression tests for German, Spanish and Portuguese values which were misread or missed."""

from decimal import Decimal

import pytest

from lexnlp.extract.all_locales.amounts import get_amount_annotations
from lexnlp.extract.all_locales.money import get_money_annotations
from lexnlp.extract.all_locales.percents import get_percent_annotations
from lexnlp.extract.de.court_citations import get_court_citation_annotations
from lexnlp.extract.pt.distances import get_distance_annotations
from lexnlp.extract.pt.durations import get_duration_annotations
from lexnlp.extract.pt.regulations import get_regulation_annotations


@pytest.mark.parametrize(
    ("locale", "text", "amount", "currency"),
    [
        ("es", "1.500 euros", "1500", "EUR"),
        ("es-ES", "€ 2,5 millones", "2500000", "EUR"),
        ("es", "5 mil millones de euros", "5000000000", "EUR"),
        ("es-MX", "$1,500.50", "1500.50", "MXN"),
        ("pt", "R$ 5 milhões", "5000000", "BRL"),
        ("pt", "R$5 mil", "5000", "BRL"),
        ("pt", "R$ 1,5 bilhão", "1500000000", "BRL"),
        ("pt", "5 milhões de reais", "5000000", "BRL"),
        ("pt", "dez mil reais", "10000", "BRL"),
    ],
)
def test_money(locale, text, amount, currency):
    source = f"xx {text}, yy"
    found = list(get_money_annotations(locale, source))
    assert [(a.amount, a.currency, source[slice(*a.coords)]) for a in found] == [(Decimal(amount), currency, text)]


def test_sum_repeated_in_words_is_reported_once():
    assert len(list(get_money_annotations("pt", "R$ 1.000,00 (mil reais)"))) == 1
    assert len(list(get_percent_annotations("pt", "10% (dez por cento)"))) == 1


def test_word_which_starts_like_a_unit():
    assert list(get_money_annotations("pt", "100 realizados")) == []
    assert list(get_duration_annotations("10 diaristas")) == []


@pytest.mark.parametrize(
    ("locale", "text", "amount"),
    [("es", "5,5 % anual", "5.5"), ("es-MX", "5.5% anual", "5.5"), ("pt", "dez por cento", "10")],
)
def test_percents(locale, text, amount):
    assert [a.amount for a in get_percent_annotations(locale, text)] == [Decimal(amount)]


@pytest.mark.parametrize(
    ("text", "value"),
    [("um terço", "0.3333"), ("dois terços", "0.6667"), ("três quartos", "0.75"), ("um milhão e meio", "1500000")],
)
def test_portuguese_fractions(text, value):
    assert [a.value for a in get_amount_annotations("pt", text)] == [Decimal(value)]


def test_portuguese_ordinal_is_not_a_fraction():
    assert list(get_amount_annotations("pt", "o quarto dia")) == []


@pytest.mark.parametrize(
    ("text", "days"), [("30 (trinta) dias", 30), ("trinta dias", 30), ("dois anos", 730), ("doze (12) meses", 360)]
)
def test_portuguese_durations_in_words(text, days):
    assert [(a.duration_days, a.text) for a in get_duration_annotations(f"prazo de {text}.")] == [(days, text)]


def test_portuguese_distance_in_words():
    assert [(a.amount, a.distance_type) for a in get_distance_annotations("dez quilômetros")] == [(10, "kilometer")]


@pytest.mark.parametrize("name", ["Lei 8.666/93", "Lei nº 8.666, de 21 de junho de 1993", "Lei 8666/93"])
def test_portuguese_laws_are_whole_and_reported_once(name):
    assert [a.name for a in get_regulation_annotations(f"nos termos da {name}.")] == [name]


def test_german_court_citation_at_the_end_of_the_text_is_whole():
    text = "BFH VI R 1/09"
    assert [text[slice(*a.coords)] for a in get_court_citation_annotations(text)] == ["VI R 1/09"]
