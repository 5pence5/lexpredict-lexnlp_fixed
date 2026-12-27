# SPDX-License-Identifier: MIT
"""Keep the complete party name when a company ending is an abbreviation."""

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


@pytest.mark.parametrize(
    "actor",
    [
        "Elder Services plc",
        "Sander Products plc.",
        "North Network, ltd.",
        "Elder Services, llc",
        "Linden Holdings gmbh",
        "Elder Services PLC",
        "North Network plc and Eastport Group ltd",
    ],
)
def test_the_abbreviation_completes_the_name_even_after_a_common_noun(actor: str) -> None:
    text = f"If the Buyer defaults, {actor} may suspend access."
    (norm,) = extract(text).norms
    assert norm.subject == norm.bearer
    assert norm.bearer is not None
    assert norm.bearer.text == text[norm.bearer.start : norm.bearer.end] == actor
    assert [part.text for part in norm.conditions] == ["If the Buyer defaults"]
    assert norm.action.text == "suspend access"


@pytest.mark.parametrize(
    ("phrase", "actor"),
    [
        ("Willow Services plc, trading as Cypress House,", "Willow Services plc"),
        ("Willow Services plc, of 88 Cedar Street, Leeds,", "Willow Services plc"),
        ("The Tenant, with offices at Willow Services plc,", "The Tenant"),
        ("The Agent, trading as Willow Services plc,", "The Agent"),
        ("Graham Dale, Jr.,", "Graham Dale"),
        ("The Agent trading as Willow Services plc", "The Agent trading as Willow Services plc"),
    ],
)
def test_address_trading_name_and_personal_suffix_do_not_become_actors(
    phrase: str, actor: str
) -> None:
    (norm,) = extract(f"{phrase} shall send notice.").norms
    assert norm.bearer is not None
    assert norm.bearer.text == actor


@pytest.mark.parametrize(
    "phrase", ["plc", "the plc", "the services limited", "the goods incorporated"]
)
def test_a_suffix_alone_is_no_evidence_of_a_name(phrase: str) -> None:
    assert not extract(f"{phrase} shall send notice.").norms
