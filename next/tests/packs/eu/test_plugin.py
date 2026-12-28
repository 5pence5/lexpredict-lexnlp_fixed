# ruff: noqa: RUF001
"""The pack inside the core: plug-in rules, hostile text and text cut off anywhere."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import pytest

from lexnext import ExtractionResult, Extractor, Registry, extract
from lexnext.packs.eu import find_identifiers, find_references, languages
from lexnext.packs.eu.plugin import (
    Amounts,
    Companies,
    CompanyName,
    Identifiers,
    References,
    register,
)
from lexnext.testing import _HOSTILE, check_extractor, engine_for
from tests.clock import check_growth

SAMPLES = {
    "de": "Nach § 280 Abs. 1 BGB und Art. 6 DSGVO (BGH, Urteil vom 12. März 2019 – VI ZR 123/18) "
    "zahlt die Muster Handels GmbH, HRB 12345, bis zum 1. Mai 2020 1.500,50 Euro zu 5 %.",
    "fr": "Selon l'article 1240 du code civil et l'article 6 du RGPD (Cass. com., 12 mars 2019, "
    "n° 17-12.345), la société Dupont SAS, SIREN 552 100 554, paie 1 500,50 euros le "
    "1er mai 2020, soit 5 %.",
    "es": "Según el artículo 1902 del Código Civil y el artículo 6 del RGPD (STS 123/2019, de 4 de "
    "marzo), Muebles Pérez, S.L., con CIF A28015865, paga 1.500,50 euros el 1 de mayo de "
    "2020, un 5 %.",
    "pt": "Nos termos do artigo 483.º do Código Civil e do artigo 6.º do RGPD, a sociedade Silva & "
    "Costa, Lda., NIPC 502680474, paga 1.500,50 euros em 1 de maio de 2020, ou seja 5 %.",
    "it": "Ai sensi dell'art. 2043 del codice civile e dell'art. 6 GDPR, la Rossi S.r.l., P.IVA "
    "00743110157, paga 1.500,50 euro il 1 maggio 2020, pari al 5%.",
    "nl": "Op grond van artikel 6:162 BW en artikel 6 AVG betaalt Jansen B.V., KvK-nummer "
    "33011433, op 1 mei 2020 € 1.500,50, ofwel 5%.",
    "en": "Under Article 6(1)(f) GDPR and Case C-131/12 Google Spain, see Regulation (EU) No "
    "1215/2012 (the Regulation). Article 7 of the same Regulation applies.",
}


def _register_values(registry: Registry) -> None:
    registry.add_value("eu.company", CompanyName)


def _extractors() -> list[tuple[str, Callable[[], Extractor]]]:
    out: list[tuple[str, Callable[[], Extractor]]] = []
    for language in SAMPLES:
        makers = [References] if language == "en" else [References, Amounts, Companies]
        out += [(language, lambda make=make, code=language: make(code)) for make in makers]
    out.append(("de", Identifiers))
    out += [(code, lambda code=code: Identifiers(code)) for code in ("de", "fr", "es", "pt")]
    return out


CASES = [pytest.param(code, make, id=make().spec.id) for code, make in _extractors()]


def test_every_language_has_a_sample() -> None:
    assert set(languages()) == set(SAMPLES)


@pytest.mark.parametrize(("code", "make"), CASES)
def test_plugin_rules(code: str, make: Callable[[], Extractor]) -> None:
    samples = [SAMPLES[code], "", "DE136695976 BE0403170701"]
    check_extractor(make(), samples, code, setup=_register_values)


@pytest.mark.parametrize("code", SAMPLES)
def test_text_cut_off_anywhere(code: str) -> None:
    text = SAMPLES[code]
    for at in range(0, len(text), 3):
        extract(text[:at], locale=code)
        extract(text[at:], locale=code)


@pytest.mark.parametrize("code", [c for c in SAMPLES if c != "en"])
def test_a_sentence_gives_everything(code: str) -> None:
    result = extract(SAMPLES[code], locale=code)
    laws = [e.value.work_id for e in result.of_kind("citation.legislation")]
    assert "celex:32016R0679" in laws
    assert len(set(laws)) == 2
    assert [str(e.value.amount) for e in result.of_kind("money")] == ["1500.50"]
    assert [str(e.value.percent) for e in result.of_kind("percent")] == ["5"]
    dates = [e.value for e in result.of_kind("date")]
    assert (2020, 5, 1) in [(d.year, d.month, d.day) for d in dates]
    assert len(result.of_kind("organization")) == 1
    assert len(result.of_kind("identifier")) == 1


def test_antecedent_becomes_a_relation() -> None:
    result = extract(SAMPLES["en"], locale="en")
    # "(the Regulation)" is also a defined term, which the terms plug-in links on its own.
    kinds = [r.kind for r in result.relations if r.kind.startswith("citation.")]
    assert kinds == ["citation.antecedent"]


def test_direct_functions() -> None:
    assert find_references("Art. 6 Abs. 1 DSGVO", "de")[0].value.id == (
        "celex:32016R0679#article_6/paragraph_1"
    )
    assert [i.value.scheme for i in find_identifiers("BE 0403.170.701", "nl")] == ["be.vat"]


def test_registering_adds_every_language() -> None:
    registry = Registry()
    register(registry)
    assert {f"eu.references.{code}" for code in languages()} <= set(registry.extractors)


@cache
def _alone(code: str, make: Callable[[], Extractor]) -> Callable[[str], ExtractionResult]:
    """Run one extractor on any text. Its triggers would keep it away from hostile ones."""
    extractor = make()
    engine = engine_for(extractor, _register_values, triggers=False)
    only = [extractor.spec.id]
    return lambda text: engine.extract(text, locale=code, extractors=only)


@pytest.mark.parametrize(("code", "make"), CASES)
def test_time_grows_with_the_length_of_the_contract(
    code: str, make: Callable[[], Extractor]
) -> None:
    check_growth(
        _alone(code, make), lambda copies: f"{SAMPLES[code]}\n" * copies, 50, "samples", first=1
    )


@pytest.mark.parametrize("name", _HOSTILE)
@pytest.mark.parametrize(("code", "make"), CASES)
def test_repeated_characters_do_not_make_it_slow(
    code: str, make: Callable[[], Extractor], name: str
) -> None:
    unit = _HOSTILE[name]
    check_growth(
        _alone(code, make),
        lambda size: "x " + unit * (size // len(unit) + 1) + " x",
        5000,
        name,
        least=0.0002,
    )
