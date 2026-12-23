"""The terms extractor inside the engine."""

import time

import pytest

from lexnext import extract
from lexnext.extractors.terms.plugin import (
    ClauseReferenceValue,
    DraftingFault,
    TermsExtractor,
    register,
)
from lexnext.testing import check_extractor, check_hostile, check_scaling

from .test_terms import BODY, SUPPLY


def _values(registry: object) -> None:
    register(registry)  # type: ignore[arg-type]


def test_plugin_rules() -> None:
    check_extractor(TermsExtractor(), [SUPPLY, BODY], "en", setup=_values)


def test_scaling() -> None:
    check_scaling(TermsExtractor(), SUPPLY, setup=_values)


def test_hostile() -> None:
    extra = (
        "Section 1",
        "Section (a)",
        '("Aa") ',
        "(the Aa) ",
        '"Aa" means ',
        "1.1 Aa ",
        "(a) (i) ",
    )
    more = ("Exhibit A ", "Aa: b ", "Error! ", "of the ", "1. ", "\n(a) Aa", "Schedule ", '"Aa", ')
    check_hostile(TermsExtractor(), setup=_values, extra=(*extra, *more))


def test_links_between_results() -> None:
    result = extract(SUPPLY, locale="en")
    by_id = {x.id: x for x in result}
    reference = next(
        x
        for x in result.of_kind("reference.clause")
        if isinstance(x.value, ClauseReferenceValue) and x.value.label == "4.2(b)"
    )
    target = next(r for r in result.relations if r.source_id == reference.id)
    assert by_id[target.target_id].text.startswith("(b) after 30 days")
    use = next(x for x in result.of_kind("term.use") if x.text == "Goods")
    link = next(r for r in result.relations if r.source_id == use.id)
    assert by_id[link.target_id].kind == "term.definition"


def test_findings_are_values() -> None:
    faults = [x.value for x in extract(SUPPLY, locale="en", kinds=["finding"])]
    assert any(isinstance(f, DraftingFault) and f.subject == "Rebate" for f in faults)


@pytest.mark.parametrize("space", ["\r", "\u2028", "\u2029", "\x85", "\x0b", "\x1c"])
def test_unusual_white_space_at_an_edge(space: str) -> None:
    for text in (
        f"1. In clause (i)L{space}. ",
        f'1. "Fee{space}" means a fee. {space}2. The Fee is due.{space}',
        f"Schedule 22. {space}Schedule 2 {space}.  this Section{space} (a) this Section\r",
    ):
        for found in extract(text, locale="en"):
            assert found.text == found.text.strip()


@pytest.mark.parametrize("blank", [" ", "\t", "\xa0"])
def test_a_long_run_of_blanks_after_a_reference_is_fast(blank: str) -> None:
    text = f"1. Fee. It is paid as set out in clause 5.2(a){blank * 20_000}x. End.\n"
    # The first use loads data and compiles patterns, which is not measured here.
    extract("x", locale="en-GB")
    start = time.perf_counter()
    extract(text, locale="en-GB")
    assert time.perf_counter() - start < 1.0
