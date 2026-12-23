"""The terms extractor inside the engine."""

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
