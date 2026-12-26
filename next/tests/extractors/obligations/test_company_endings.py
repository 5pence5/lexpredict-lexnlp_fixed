# SPDX-License-Identifier: MIT
"""Keep the complete party name when a company ending is a dotted abbreviation."""

import pytest

from lexnext import extract as core_extract
from lexnext.extractors.obligations import extract


@pytest.mark.parametrize("form", ["L.L.C", "L.L.P", "L.P", "P.L.C", "B.V", "N.V", "S.A"])
@pytest.mark.parametrize("stop", ["", "."])
@pytest.mark.parametrize("separator", [", ", " "])
def test_dotted_form_stays_with_the_name(form: str, stop: str, separator: str) -> None:
    name = f"Alder Labs{separator}{form}{stop}"
    text = f"After delivery, {name} shall send the invoice."
    (norm,) = extract(text).norms
    assert norm.subject == norm.bearer
    assert norm.bearer is not None
    assert norm.bearer.text == text[norm.bearer.start : norm.bearer.end] == name
    assert norm.bearer.start == text.index("Alder")
    assert norm.action.text == "send the invoice"


def test_the_engine_quotes_the_whole_actor_after_another_company() -> None:
    text = "Birch Ltd. shall pay. Alder Labs, L.L.C. must deliver the goods."
    first, second = core_extract(text, kinds={"obligation"}, locale="en")
    assert first.value.actor == "Birch Ltd."
    assert second.value.actor == "Alder Labs, L.L.C."
    assert second.text == "Alder Labs, L.L.C. must deliver the goods"
    assert [text[p.start : p.end] for p in second.parts if p.role == "actor"] == [
        second.value.actor
    ]


@pytest.mark.parametrize("form", ["L.L.C.", "L.P.", "B.V.", "LLC", "Inc."])
def test_a_comma_after_the_name_does_not_hide_the_ending(form: str) -> None:
    name = f"Alder Labs, {form}"
    (norm,) = extract(f"{name}, shall give notice.").norms
    assert norm.bearer is not None
    assert norm.bearer.text == name
    assert norm.subject == norm.bearer


def test_an_inserted_phrase_still_ends_outside_the_name() -> None:
    (norm,) = extract("Alder Labs, L.L.C., acting in good faith, shall give notice.").norms
    assert norm.bearer is not None
    assert norm.bearer.text == "Alder Labs, L.L.C."
