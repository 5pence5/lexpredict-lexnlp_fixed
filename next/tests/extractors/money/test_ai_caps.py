"""Caps on liability that a language model finds. The models here are scripts."""

from __future__ import annotations

import re

import pytest

from lexnext import Engine, Registry
from lexnext.ai import Destination, ModelError, Reply, Request, SendingNotAllowedError
from lexnext.extractors.money.ai_caps import CapReader, WithModelCaps, register_with_caps
from lexnext.extractors.money.plugin import MoneyExtractor
from lexnext.testing import check_extractor, check_hostile, check_scaling
from tests.ai.fakes import Fake
from tests.extractors.money.test_plugin import _values

ODD = (
    "1. Services. The Supplier shall provide the Services.\n\n"
    "2. Limits. NEITHER PARTY SHALL BE LIABLE FOR ANY AMOUNTS IN EXCESS IN THE AGGREGATE OF THE "
    "FEES PAID UNDER THIS AGREEMENT. The Supplier shall hold insurance with a limit of liability "
    "of $5,000,000.\n\n"
    "3. Damages. The Supplier is not liable for loss of profit, including but not limited to "
    "loss of sales."
)
CAP = "THE FEES PAID UNDER THIS AGREEMENT"


def answer(**words: str) -> object:
    """Copy the given words from every passage that has them. Say null for the rest."""

    def script(request: Request) -> dict[str, str | None]:
        lines = re.findall(r"^\[(\d+)\] (.*)$", request.document, re.MULTILINE)
        return {n: next((w for w in words.values() if w in line), None) for n, line in lines}

    return script


def test_finds_a_cap_in_unusual_words():
    [cap] = CapReader(Fake(answer(cap=CAP))).read(ODD)
    assert ODD[cap.start : cap.end] == CAP
    assert cap.term.is_cap
    assert cap.term.purpose == "liability"
    [fees] = cap.term.inputs
    assert ODD[fees.start : fees.end].startswith("THE FEES PAID")


def test_reads_the_words_as_a_formula():
    limit = "the lesser of $50,000 and 10% of the Fees"
    text = f"The parties agree as follows, in good faith. Total liability is held to up to {limit}."
    [cap] = CapReader(Fake(answer(cap=limit))).read(text)
    assert str(cap.term) == "liability: ≤ min(USD 50,000, 10% × [Fees])"  # noqa: RUF001
    assert text[cap.start : cap.end] == limit


def test_the_dollar_is_the_callers():
    text = "The parties agree as follows, in good faith. Liability is held to a maximum of $50,000."
    [cap] = CapReader(Fake(answer(cap="$50,000"))).read(text, dollar="AUD")
    assert str(cap.term) == "liability: ≤ AUD 50,000"


def test_words_that_are_not_there_are_dropped():
    model = Fake(lambda r: dict.fromkeys(r.schema["required"], "$9,000,000"))
    assert CapReader(model).read(ODD) == ()


def test_a_minimum_is_never_a_cap():
    text = "The policy shall have an aggregate limit of liability of not less than $1,000,000."
    assert CapReader(Fake(answer(cap="$1,000,000"))).read(text) == ()


def test_words_from_another_passage_are_dropped():
    def shifted(request: Request) -> dict[str, str | None]:
        keys = request.schema["required"]
        return {key: CAP if key == keys[-1] else None for key in keys}

    assert CapReader(Fake(shifted)).read(ODD) == ()


def test_part_of_a_figure_is_not_the_figure():
    text = (
        "The parties agree as follows, in good faith. Liability is held to a maximum of $150,000."
    )
    assert CapReader(Fake(answer(cap="50"))).read(text) == ()


@pytest.mark.parametrize("nothing", ["null", "None", "", "  "])
def test_a_word_for_nothing_is_nothing(nothing: str):
    model = Fake(lambda r: dict.fromkeys(r.schema["required"], nothing))
    assert CapReader(model).read(ODD) == ()


def test_spacing_and_quote_marks_may_differ():
    text = "The parties agree as follows.\n\nLiability is held to a maximum of the  “Annual\nFees”."
    model = Fake(lambda _: {"1": 'the "Annual Fees"'})
    [cap] = CapReader(model).read(text)
    assert text[cap.start : cap.end] == "the  “Annual\nFees”"


def test_capitals_may_differ_and_the_contracts_own_are_kept():
    [cap] = CapReader(Fake(answer(cap="THE FEES PAID"))).read(ODD)
    [same] = CapReader(Fake(lambda _: {"1": "the FEES PAID", "2": None, "3": None})).read(ODD)
    assert same == cap
    assert ODD[same.start : same.end] == "THE FEES PAID"


def test_a_sentence_cut_by_a_page_break_is_shown():
    text = "The liability of the Agent, under contract\n\n12\n\nor "
    text += "otherwise, shall not exceed $31,200."
    assert any("$31,200" in r.document for r in CapReader(Fake("{}")).requests(text))


def test_nothing_is_asked_without_a_candidate():
    model = Fake({})
    assert CapReader(model).read("The Supplier shall provide the Services.") == ()
    assert model.requests == []


@pytest.mark.parametrize(
    "said", ["not json", "[]", Reply("{}", "fake-1", finish="length")], ids=str
)
def test_a_failed_reply_is_an_error(said: object):
    with pytest.raises(ModelError):
        CapReader(Fake(said)).read(ODD)


def test_another_machine_needs_consent():
    away = Destination("api.example.com", on_this_machine=False)
    with pytest.raises(SendingNotAllowedError):
        CapReader(Fake({}, destination=away))


def _caps(text: str, model: Fake) -> list[tuple[str, str]]:
    registry = Registry()
    register_with_caps(registry, model)
    found = Engine(registry).extract(text, locale="en-US").extractions
    return [(e.text, e.provenance.rule_id) for e in found if e.kind == "payment.cap"]


def test_added_to_the_rules():
    assert _caps(ODD, Fake(answer(cap=CAP))) == [(CAP, "model")]


def test_the_dollar_follows_the_country():
    text = ODD.replace(CAP, "$50,000")
    registry = Registry()
    register_with_caps(registry, Fake(answer(cap="$50,000")))
    found = Engine(registry).extract(text, locale="en-AU").extractions
    [cap] = [e for e in found if e.kind == "payment.cap" and e.provenance.rule_id == "model"]
    assert str(cap.value) == "liability: ≤ AUD 50,000"


def test_the_rules_version_of_a_cap_stays():
    text = "The parties agree as follows. The Supplier's liability shall not exceed $50,000."
    [(words, rule)] = _caps(text, Fake(answer(cap="$50,000")))
    assert words == "$50,000"
    assert rule != "model"


def _opinions(second: Fake) -> list[object]:
    registry = Registry()
    register_with_caps(registry, Fake(answer(cap=CAP)), second=second)
    found = Engine(registry).extract(ODD, locale="en-US").extractions
    return [dict(e.attributes).get("second_opinion") for e in found if e.kind == "payment.cap"]


def test_a_second_model_agrees_or_differs():
    assert _opinions(Fake(answer(part="FEES PAID"))) == ["agrees"]
    assert _opinions(Fake(answer())) == ["differs"]


def test_the_second_model_sees_only_the_sentence():
    second = Fake(answer(cap=CAP))
    _opinions(second)
    [request] = second.requests
    assert CAP in request.document
    assert "$5,000,000" not in request.document


def test_the_second_model_is_not_asked_about_the_rules_caps():
    text = "The parties agree as follows. The Supplier's liability shall not exceed $50,000."
    registry, second = Registry(), Fake({})
    register_with_caps(registry, Fake(answer(cap="$50,000")), second=second)
    Engine(registry).extract(text, locale="en-US")
    assert second.requests == []


def test_the_second_model_needs_consent_too():
    away = Destination("api.example.com", on_this_machine=False)
    with pytest.raises(SendingNotAllowedError):
        register_with_caps(Registry(), Fake({}), second=Fake({}, destination=away))


def test_no_place_no_agreement():
    model = Fake(answer(cap=CAP))
    assert not CapReader(model).agrees(ODD, 0, 3)
    assert model.requests == []


def test_plug_in_checks():
    extractor = WithModelCaps(MoneyExtractor(), Fake(answer(cap=CAP)))
    check_extractor(extractor, [ODD, "", "Liability"], "en", setup=_values)
    check_scaling(extractor, ODD, setup=_values)
    check_hostile(extractor, setup=_values)


def test_two_models_on_a_long_text():
    model = Fake(answer(cap=CAP))
    check_scaling(WithModelCaps(MoneyExtractor(), model, model), ODD, setup=_values)


def test_a_formula_points_at_its_own_words():
    words = "the greater of $100 and the fees paid by the Customer"
    text = "x" * 500 + f" Liability is limited to {words}."
    [found] = CapReader(Fake(answer(cap=words))).read(text)
    assert text[found.start : found.end] == words
    [fees] = found.term.inputs
    assert text[fees.start : fees.end] == fees.text
