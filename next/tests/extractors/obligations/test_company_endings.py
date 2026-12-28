# SPDX-License-Identifier: MIT
"""Keep the complete party name when a company ending is an abbreviation."""

import pytest

from lexnext import extract as core_extract
from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.plugin import NormValue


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
    assert isinstance(first.value, NormValue)
    assert isinstance(second.value, NormValue)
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
        "Cedar Services SA",
        "Eastport Network SAS",
        "Cedar Services SARL",
        "Cedar Services BV",
        "Cedar Services NV",
        "Cedar Services AB",
        "Ash & Vale LLP and Cedar Services SA",
        "The Buyer & May Holdings SA",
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
        ("The Agent, trading as Ash & Vale Services SA,", "The Agent"),
        ("The Tenant, with offices at Pine & Ash Ltd,", "The Tenant"),
        ("The Tenant, with offices in Reno, NV,", "The Tenant"),
        ("The Broker, based in Calgary, AB,", "The Broker"),
        ("Graham Dale, Jr.,", "Graham Dale"),
        ("The Agent trading as Willow Services plc", "The Agent trading as Willow Services plc"),
        ("The Agent trading as Ash & Vale SA", "The Agent trading as Ash & Vale SA"),
        ("The Buyer trading as Elm Services SA", "The Buyer trading as Elm Services SA"),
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


@pytest.mark.parametrize(
    "name",
    [
        "Ash & Vale AG",
        "Élan & Soleil SA",
        "A & D BV",
        "D & A Services AB",
        "Cedar & Vale, LLC",
        "Violet & Grey Network plc",
        "Amber & Stone Limited",
        "Linden & May Corporation",
        "Will & Harper Limited",
        "Pearl & Ash Incorporated",
        "Rook & Palm Company",
    ],
)
def test_an_ampersand_inside_a_company_name_keeps_the_duty(name: str) -> None:
    text = f"2.3 {name} shall calculate the adjustment within twelve days."
    (norm,) = extract(text).norms
    assert norm.bearer is not None
    assert norm.subject == norm.bearer
    assert norm.bearer.text == text[norm.bearer.start : norm.bearer.end] == name
    assert norm.action.text == "calculate the adjustment"
    assert [part.text for part in norm.timing] == ["within twelve days"]


def test_only_the_second_may_grants_permission() -> None:
    text = "Alder & May Services SA may appoint an auditor."
    (norm,) = extract(text).norms
    assert norm.kind == "right"
    assert norm.bearer is not None
    assert norm.bearer.text == "Alder & May Services SA"
    assert norm.trigger.start == text.index("may")
    assert norm.action.text == "appoint an auditor"


@pytest.mark.parametrize(
    "recipient",
    [
        "Pine & Reed AG",
        "May & Sky BV",
        "Vine & Will Inc.",
        "June & Ray LLP",
        "Shale Services Limited",
        "Sky & Mist Incorporated",
    ],
)
def test_a_passive_transfer_keeps_the_full_recipient_and_agent(recipient: str) -> None:
    text = f"Notice shall be sent to {recipient} by Shore Services SA within five days."
    (norm,) = extract(text).norms
    assert norm.bearer is not None
    assert norm.bearer.text == "Shore Services SA"
    assert [part.text for part in norm.counterparties] == [recipient]
    assert [part.text for part in norm.timing] == ["within five days"]


def test_a_month_is_a_recipient_only_when_a_company_ending_confirms_it() -> None:
    text = "The Seller shall deliver the report to May & Cloud Ltd by May 5."
    (norm,) = extract(text).norms
    assert [part.text for part in norm.counterparties] == ["May & Cloud Ltd"]
    assert [part.text for part in norm.timing] == ["by May 5"]
    (rent,) = extract("The Buyer shall pay the rent from April to June.").norms
    assert not rent.counterparties


def test_a_company_appointing_the_recipient_is_not_the_sender() -> None:
    text = "Notice shall be sent to the Buyer designated by June & Grey Ltd."
    (norm,) = extract(text).norms
    assert norm.bearer is None
    assert [part.text for part in norm.counterparties] == ["the Buyer"]


@pytest.mark.parametrize(
    "words", ["Costs & Expenses", "Oak & LLC", "Ash & Oak limited", "Cedar Services sa"]
)
def test_an_ampersand_or_lowercase_initials_do_not_establish_a_company(words: str) -> None:
    assert not extract(f"{words} shall calculate the adjustment.").norms
