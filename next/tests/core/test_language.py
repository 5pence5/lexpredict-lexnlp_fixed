from __future__ import annotations

from pathlib import Path

import pytest

from lexnext import ExtractionResult, UnknownKindError, UnknownLanguageError, extract, extract_many
from lexnext.core.language import guess_language

from .fakes import batch_engine, engine, finder

SENTENCES = {
    "en": "The Supplier shall deliver the Goods to the Buyer within thirty days.",
    "de": "Der Lieferant hat die Ware innerhalb von dreißig Tagen zu liefern.",
    "fr": "Le fournisseur livre les marchandises à l'acheteur dans les trente jours.",
    "es": "El proveedor entregará los bienes al comprador en un plazo de treinta días.",
    "pt": "O fornecedor entregará os bens ao comprador no prazo de trinta dias.",
    "it": "Il fornitore consegna la merce all'acquirente entro trenta giorni dalla data.",
    "nl": "De leverancier levert de goederen binnen dertig dagen na de bestelling.",
}


@pytest.mark.parametrize(("language", "text"), SENTENCES.items())
def test_known_languages(language, text):
    assert guess_language(text) == language
    assert guess_language(text.upper() * 500) == language


@pytest.mark.parametrize("text", ["", "12345", "ACME GMBH", "Подрядчик обязан", "契約書"])
def test_no_guess(text):
    assert guess_language(text) is None


@pytest.mark.parametrize(
    ("text", "kind", "unit"),
    [
        ("Pay $5 per share.", "money", "share"),
        ("Fee: £5 per user\r\nper month.", "money", "user per month"),
        ("USD 25 per Ordinary Share.", "money", "ordinary share"),
        ("Pay £15 per week.", "money", "week"),
        ("Rate: 3% per month.", "percent", "month"),
        ("Interest: 2% per month.", "percent", "month"),
        ("75 bps per year.", "percent", "year"),
    ],
)
def test_english_prices_use_the_reader_that_knows_the_unit(text, kind, unit):
    assert guess_language(text.upper()) == "en"
    result = extract(text, kinds={kind})
    assert result.locale == "en"
    (item,) = result
    assert item.attribute("per") == unit


def test_per_can_be_the_only_common_word_in_a_price_list():
    prices = "\r\n".join(
        f"{i}. Pay GBP {700 + i} per Ordinary Share per month." for i in range(225)
    )
    assert guess_language(prices) == "en"
    assert guess_language("Price list: $5 per share and $20 per month.") == "en"
    assert extract("Pay $5 per share.", locale="it", kinds={"money"}).locale == "it"


@pytest.mark.parametrize(
    "text",
    [
        "Tariffa €5 per mese.",
        "Paga USD 10 per azione.",
        "Il prezzo è €5 per share.",
        "Prezzo €5 per share.",
        "€5 per share, IVA inclusa.",
        "€5 per share. €10 per mese.",
    ],
)
def test_an_english_term_does_not_turn_italian_prices_into_english(text):
    assert guess_language(text) == "it"


@pytest.mark.parametrize("text", ["€5 per week", "€5 per maand", "10% per annum", "per share"])
def test_ambiguous_units_are_not_evidence_of_english(text):
    assert guess_language(text) != "en"


def test_extract_without_a_locale():
    english = engine(finder("t.en", "days", locale="en"))
    result = extract(SENTENCES["en"], engine=english)
    assert result.locale == "en"
    assert result == extract(SENTENCES["en"], locale="en", engine=english)
    assert ExtractionResult.from_dict(result.to_dict(), SENTENCES["en"]).locale == "en"
    with pytest.raises(UnknownLanguageError):
        extract("12345", engine=english)
    with pytest.raises(UnknownKindError):
        extract("12345", engine=english, kinds=["nope"])


def test_uncovered_language_is_reported():
    english = engine(finder("t.en", "x", locale="en"), finder("t.any", "x", "any"))
    for options in ({}, {"locale": "de"}):
        result = extract(SENTENCES["de"], engine=english, **options)
        assert [i.code for i in result.issues] == ["language_not_covered"]
    assert not extract(SENTENCES["en"], engine=english).issues


def test_batches_without_a_locale():
    texts = [SENTENCES["en"], "12345", SENTENCES["de"]]
    options = {"engine_factory": batch_engine, "on_error": "collect"}
    for workers in (1, 2):
        results = list(extract_many(texts, workers=workers, **options))
        assert [r.locale for r in results] == ["en", None, "de"]
        assert results[1].issues[0].code == "language_unknown"


def test_a_file_name_in_place_of_text_is_noticed():
    with pytest.raises(UnknownLanguageError, match="open_document"):
        extract("contracts/supply.docx")
    result = extract("contracts/supply.docx", locale="en")
    assert [issue.code for issue in result.issues] == ["looks_like_a_path"]
    with pytest.raises(TypeError, match="open_document"):
        extract(Path("supply.docx"))


def test_the_country_code_of_the_uk():
    with pytest.raises(ValueError, match="use 'en-GB'"):
        extract("The Buyer shall pay.", locale="en-UK")
