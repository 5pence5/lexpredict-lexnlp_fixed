# ruff: noqa: E501  # the examples read best on one line
"""Treaties by a well-known name and by their full title. The texts are invented."""

from __future__ import annotations

import pytest

import lexnext
from lexnext.packs.world.plugin import Treaties, register
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling

CASES = [
    ("en", "The Vessel is kept in line with SOLAS and MARPOL.", ["int:solas", "int:marpol"]),
    ("en", "Workers may organise under ILO Convention No. 87.", ["int:ilo-c087"]),
    ("en", "The parties recall Chapter VII of the Charter of the United Nations.", ["int:un-charter"]),
]  # fmt: skip


def _treaties(text: str, locale: str) -> list[lexnext.Extraction[lexnext.ReferenceValue]]:
    return list(lexnext.extract(text, locale=locale, kinds=["citation.treaty"]).extractions)


@pytest.mark.parametrize(("locale", "text", "works"), CASES)
def test_known_treaties(locale: str, text: str, works: list[str]) -> None:
    found = _treaties(text, locale)
    assert [e.value.work_id for e in found] == works
    assert all(e.value.jurisdiction == "int" for e in found)


@pytest.mark.parametrize(
    "text",
    [
        "ADR of the dispute costs $300 a side.",
        "The annual convention of the Lions Club is in May.",
    ],
)
def test_what_is_no_treaty(text: str) -> None:
    assert _treaties(text, "en") == []


def test_a_french_title() -> None:
    text = "Il suit la Convention relative aux phares, signée à Oslo le 4 mai 1961."
    (found,) = _treaties(text, "fr")
    assert found.text == text[text.index("Convention") : -1]
    assert (found.value.date, found.value.status) == ("1961-05-04", "unresolved")


def test_rules_for_plug_ins() -> None:
    samples = [text for locale, text, _ in CASES if locale == "en"]
    check_extractor(Treaties(), samples, "en", setup=register)
    check_fragments(Treaties(), samples, locale="en", setup=register, cuts=40)
    check_scaling(Treaties(), " ".join(samples), locale="en", setup=register)
    check_hostile(
        Treaties(),
        locale="en",
        setup=register,
        samples=samples,
        extra=["Convention on the ", "ILO ", "Protocol to ", "Treaty between "],
    )
