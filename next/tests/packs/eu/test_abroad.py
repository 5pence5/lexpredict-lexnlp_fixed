"""Texts in a language of the pack, from a country whose law the pack does not hold."""

from __future__ import annotations

import pytest

from lexnext import extract
from lexnext.packs.eu import find_companies, find_identifiers, find_references
from lexnext.packs.eu.abroad import abroad
from lexnext.packs.eu.values import values

TUNISIA = "Journal officiel de la République tunisienne. "


@pytest.mark.parametrize(
    ("language", "text", "country"),
    [
        ("fr", "RÉPUBLIQUE DU CONGO. Vu le code minier.", "cg"),
        ("fr", "REPUBLIQUE DEMOCRATIQUE DU CONGO. Le code forestier du Congo. Au Congo, 1.", "cd"),
        ("fr", "Vu la loi, à Tunis, en Tunisie, le ministre tunisien.", "tn"),
        ("fr", "La France et la Tunisie. Le Conseil d'État et un arrêté tunisien.", None),
        ("fr", "Le voyage en Tunisie. Vu le code minier.", None),
        ("es", "República de Bolivia. Ley de Hidrocarburos.", "bo"),
        ("es", "Una empresa de Perú con sede en España.", None),
        ("pt", "República de Moçambique. Lei n.º 21/2014.", "mz"),
        ("pt", "Diário da República, 2.ª série. Uma empresa de Angola.", None),
        ("it", "Confederazione Svizzera. Codice civile.", "ch"),
        ("de", "Republik Tunesien", None),
    ],
)  # fmt: skip
def test_country_of_a_text(language: str, text: str, country: str | None) -> None:
    found = abroad(language).where(text)
    assert (found.code if found else None) == country


@pytest.mark.parametrize(
    ("language", "text", "jurisdiction"),
    [
        ("fr", TUNISIA + "Vu le code minier", "tn"),
        ("fr", TUNISIA + "Vu la loi n° 92-70 du 27 juillet 1992", "tn"),
        ("es", "República de Bolivia. Ley 34/1998 y Ley de Hidrocarburos", "bo"),
        ("pt", "República Federativa do Brasil. Código Civil", "br"),
    ],
)
def test_no_law_of_the_wrong_country(language: str, text: str, jurisdiction: str) -> None:
    found = [m.value for m in find_references(text, language)]
    assert found
    for value in found:
        assert (value.jurisdiction, value.status) == (jurisdiction, "unresolved")
        assert value.id is value.work_id is value.url is value.title is None


def test_the_word_beside_a_law_decides() -> None:
    text = "l'article 3 du code civil belge et l'article 1240 du code civil"
    assert [(m.value.jurisdiction, m.value.work_id) for m in find_references(text, "fr")] == [
        ("be", None),
        ("fr", "frleg:code/civil"),
    ]
    text = TUNISIA + "L'article 5 du code civil français"
    assert [m.value.work_id for m in find_references(text, "fr")] == ["frleg:code/civil"]


def test_eu_law_stays() -> None:
    found = find_references(TUNISIA + "Le règlement (UE) 2016/679", "fr")
    assert [m.value.work_id for m in found] == ["celex:32016R0679"]


def test_courts() -> None:
    result = extract("República del Perú. El Tribunal Constitucional", locale="es")
    courts = [e.value for e in result.extractions if e.kind == "citation.court"]
    assert [(c.jurisdiction, c.court) for c in courts] == [("pe", None)]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("fr", "République du Congo, 15 Millions F", "15000000 XAF"),
        ("fr", "République du Congo, 15 francs français", "15 FRF"),
        ("fr", "15 Millions F", "15000000 FRF"),
        ("es", "República de Colombia, $ 5.000 y mil pesos y US$ 7", "5000 COP, 1000 COP, 7 USD"),
        ("es", "mil pesos", ""),
        ("es", "US$ 27'725,000", "27725000 USD"),
        ("es", "S/. 1'023,300.50", "1023300.50 PEN"),
        ("de", "CHF 27'725.50", "27725.50 CHF"),
        ("pt", "dez reais e sessenta e cinco centavos", "10.65 BRL"),
        ("pt", "República Federativa do Brasil, sessenta centavos", "0.60 BRL"),
        ("pt", "garantias reais 5", ""),
        ("es", "cincuenta y cinco millones cuatrocientos cincuenta millones de euros", ""),
        ("es", "cinco mil millones doscientos mil euros", "5000200000 EUR"),
    ],
)
def test_money(language: str, text: str, expected: str) -> None:
    found = [f.value for f in values(language).money(text)]
    assert ", ".join(f"{m.amount} {m.currency}" for m in found) == expected


def test_annex_of_a_contract_is_no_law() -> None:
    assert find_references("los Anexos B, C, D y E", "es") == []


def test_a_word_after_a_decree_number_is_no_bank() -> None:
    assert find_identifiers("DECRETO LEGISLATIVO NO 797 Y NORMAS MODIFICATORIAS.", "es") == []
    text = "NO 797 Y NORMAS MODIFICATORIAS"
    assert not [e for e in extract(text, locale="es").extractions if "bank" in e.kind]


def test_company_never_begins_with_a_line_break() -> None:
    text = "la crédibilité de ces Sociétés Affiliées ou\nAffiliés.\n"
    for company in find_companies(text, "fr"):
        assert text[company.start : company.end].strip() == text[company.start : company.end]
