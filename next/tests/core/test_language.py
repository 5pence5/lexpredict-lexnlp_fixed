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
