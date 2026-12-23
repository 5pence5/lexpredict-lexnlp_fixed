"""Every extractor of ``all_locales`` in every language it claims to read, with real values and positions."""

from decimal import Decimal

import pytest

from lexnlp.extract.all_locales import (
    citations,
    court_citations,
    courts,
    distances,
    durations,
    identifiers,
    laws,
    money,
    pii,
    ratios,
    trademarks,
    urls,
)
from lexnlp.extract.all_locales.languages import UnsupportedLocaleError


def _texts(extract, locale: str, text: str) -> list[str]:
    return [text[slice(*annotation.coords)] for annotation in extract(locale, text)]


@pytest.mark.parametrize(
    "extract,locale,text,expected",
    [
        (laws.get_law_annotations, "de", "Es gilt § 5 Abs. 2 Satz 1 BGB.", ["§ 5 Abs. 2 Satz 1 BGB"]),
        (laws.get_law_annotations, "de-CH", "Nach Art. 41 OR haftet er.", ["Art. 41 OR"]),
        (laws.get_law_annotations, "es", "según el artículo 1124 del Código Civil.", ["artículo 1124 del Código Civil"]),
        (laws.get_law_annotations, "pt", "nos termos do art. 421 do Código Civil.", ["art. 421 do Código Civil"]),
        (court_citations.get_court_citation_annotations, "de", "BGH, Urteil vom 12.05.2016 - VII ZR 171/15", ["VII ZR 171/15"]),
        (citations.get_citation_annotations, "es", "la STC 31/2010 declaró", ["STC 31/2010"]),
        (identifiers.get_identifier_annotations, "de", "Amtsgericht Charlottenburg, HRB 12345 B", ["HRB 12345 B"]),
        (urls.get_url_annotations, "es", "publicado en https://www.boe.es hoy", ["https://www.boe.es"]),
    ],
)  # fmt: skip
def test_references_are_whole(extract, locale: str, text: str, expected: list[str]) -> None:
    assert _texts(extract, locale, text) == expected


@pytest.mark.parametrize(
    "locale,text,days,unit",
    [
        ("de", "binnen zehn Arbeitstagen", "14", "business day"),
        ("de", "binnen sechs Werktagen", "7", "business day"),
        ("de", "innerhalb von 14 Tagen", "14", "day"),
        ("es", "en treinta (30) días hábiles", "42", "business day"),
        ("es", "en 15 días naturales", "15", "day"),
        ("pt", "no prazo de 10 (dez) dias úteis", "14", "business day"),
        ("pt", "no prazo de 10 dias corridos", "10", "day"),
    ],
)
def test_business_days_are_spread_over_whole_weeks(locale: str, text: str, days: str, unit: str) -> None:
    found = [(a.duration_days, a.duration_type_en) for a in durations.get_duration_annotations(locale, text)]
    assert found == [(Decimal(days), unit)]


@pytest.mark.parametrize(
    "locale,text,expected",
    [
        ("de-CH", "Der Preis beträgt CHF 1'234'567.50.", [("CHF", "1234567.50")]),
        ("de-CH", "Der Preis beträgt CHF 1’234’567.50.", [("CHF", "1234567.50")]),
        ("de", "Der Preis beträgt 2,5 Mio. Euro.", [("EUR", "2500000")]),
        ("es-MX", "paga $1,500.50 al mes", [("MXN", "1500.50")]),
        ("es-CO", "paga $1.500.000 al mes", [("COP", "1500000")]),
        ("es", "paga $1.500 al mes", [(None, "1500")]),
        ("pt-PT", "paga 1.500,00 € por mês", [("EUR", "1500")]),
        ("pt", "paga dois mil milhões de euros", [("EUR", "2000000000")]),
    ],
)
def test_money_follows_the_region(locale: str, text: str, expected: list) -> None:
    found = [(a.currency, a.amount) for a in money.get_money_annotations(locale, text)]
    assert found == [(currency, Decimal(amount)) for currency, amount in expected]


@pytest.mark.parametrize(
    "locale,text,name",
    [
        ("de", "Der Bundesgerichtshof hat entschieden.", "Bundesgerichtshof"),
        ("es", "El Tribunal Supremo ha declarado.", "Tribunal Supremo"),
        ("pt-PT", "O Supremo Tribunal de Justiça decidiu.", "Supremo Tribunal de Justiça"),
    ],
)
def test_courts_need_no_dictionary(locale: str, text: str, name: str) -> None:
    assert _texts(courts.get_court_annotations, locale, text) == [name]


@pytest.mark.parametrize(
    "extract",
    [
        citations.get_citation_annotations,
        court_citations.get_court_citation_annotations,
        courts.get_court_annotations,
        distances.get_distance_annotations,
        durations.get_duration_annotations,
        identifiers.get_identifier_annotations,
        laws.get_law_annotations,
        money.get_money_annotations,
        pii.get_pii_annotations,
        ratios.get_ratio_annotations,
        trademarks.get_trademark_annotations,
        urls.get_url_annotations,
    ],
)
def test_no_extractor_reads_french_with_the_rules_of_another_language(extract) -> None:
    with pytest.raises(UnsupportedLocaleError):
        list(extract("fr", "Le prix est de 5,125 euros."))
