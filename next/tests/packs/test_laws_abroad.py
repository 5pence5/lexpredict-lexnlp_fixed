# ruff: noqa: E501  # the examples read best on one line
"""Laws of a third country, and names that only look like a law. The texts are invented."""

from __future__ import annotations

import pytest

import lexnext

LAWS = ["citation.legislation", "citation.treaty"]


def _found(text: str, locale: str) -> list[tuple[str, str]]:
    return [
        (e.text, getattr(e.value, "status", ""))
        for e in lexnext.extract(text, locale=locale, kinds=LAWS).extractions
    ]


@pytest.mark.parametrize(
    ("locale", "text"),
    [
        ("en", "Disputes go to the International Court of Justice."),
        (
            "en",
            'It is made with the Amateur Pentathlon Association ("APA"). The APA shall send its accounts.',
        ),
        (
            "en",
            '"Code" means the Rowing Code of Conduct. Athletes shall follow the Code.',
        ),
        (
            "fr",
            "Article 12\nLe Titulaire paie la redevance.\nArticle 13\n"
            "En cas de retard prévu à l'article 12, l'État informe le Titulaire.",
        ),
        (
            "es",
            "Artículo 5\nEl Prestatario aplicará el Artículo 4.02 de las Normas Generales. "
            "La Constitución del Tribunal se hará en Lima.",
        ),
    ],
)
def test_no_law_of_the_wrong_country(locale: str, text: str) -> None:
    assert _found(text, locale) == []


@pytest.mark.parametrize(
    ("locale", "text"),
    [
        ("en-AU", "The Contractor must comply with the Privacy Act."),
        ("en-IN", "The Employer shall comply with section 5 of the Minimum Wages Act."),
        ("en-NA", "The holder shall comply with section 46 of the Companies Act."),
        ("en-ZA", "The holder shall comply with the Arbitration Act 42 of 1965."),
        ("en-ZA", "The holder shall follow the Occupational Health and Safety Act 85 of 1993."),
        ("en", "The Employer follows the Mines and Works Health and Safety Act."),
    ],
)
def test_a_law_of_a_third_country_gets_no_id(locale: str, text: str) -> None:
    assert [status for _, status in _found(text, locale)] in ([], ["unresolved"])


def test_a_title_that_two_countries_share() -> None:
    text = "The parties shall comply with the Data Protection Act 2018."
    assert _found(text, "en-IE") == [("Data Protection Act 2018", "unresolved")]
    assert _found(text, "en-GB") == [("Data Protection Act 2018", "resolved")]


def test_the_countries_own_laws_are_still_found() -> None:
    assert _found("It shall comply with the Privacy Act of 1974.", "en-US")
    assert _found("It shall comply with the Companies Act 2006.", "en-GB")
    assert _found("It shall comply with the Charter of Fundamental Rights.", "en")


def test_a_gap_in_a_number_is_in_doubt() -> None:
    found = lexnext.extract(
        "The aid falls under Regulation (EU) 2019/2 034.",
        locale="en",
        kinds=["citation.legislation"],
    ).extractions
    assert [e.value.status for e in found] == ["ambiguous"]
    assert set(found[0].value.candidates) == {"celex:32019R2034", "celex:32019R0002"}


@pytest.mark.parametrize(
    ("text", "law", "country"),
    [
        ("It shall obey the UK Bribery Act.", "Bribery Act", "gb"),
        ("It shall obey the Bribery Act of the United Kingdom.", "Bribery Act", "gb"),
        ("It shall obey the English Arbitration Act.", "Arbitration Act", "gb"),
        ("It shall obey the United Kingdom Companies Act.", "Companies Act", "gb"),
        ("It shall obey the U.S. Securities Act.", "Securities Act", "us"),
        ("It shall obey the United States Privacy Act.", "Privacy Act", "us"),
    ],
)
@pytest.mark.parametrize("locale", ["en-AU", "en-SG"])
def test_a_law_whose_country_is_named(text: str, law: str, country: str, locale: str) -> None:
    found = lexnext.extract(text, locale=locale, kinds=["citation.legislation"]).extractions
    assert [(e.text, e.value.jurisdiction) for e in found] == [(law, country)]


def test_two_foreign_laws_in_one_contract() -> None:
    text = (
        "This Agreement is governed by the laws of Singapore. The Supplier shall not breach the "
        "US Foreign Corrupt Practices Act, the UK Bribery Act, or any other law against bribes."
    )
    assert [name for name, _ in _found(text, "en")] == [
        "Foreign Corrupt Practices Act",
        "Bribery Act",
    ]
