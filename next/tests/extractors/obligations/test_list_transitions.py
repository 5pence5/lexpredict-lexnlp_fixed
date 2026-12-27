# SPDX-License-Identifier: MIT
"""Keep the actor and force of each list within the scope of its own lead-in."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [("1", "2", "3"), ("a)", "b)", "c)"), ("A.", "B.", "C."), ("(i)", "(ii)", "(iii)")],
)
def test_a_restarted_list_loses_the_previous_permission(a: str, b: str, c: str) -> None:
    lead = f"The Broker may:\n{a} sell the seeds.\n{b} keep the receipt.\n\nFurther details\n"
    old = extract(lead + f"{a} file the records.\n{b} share the records.").norms
    assert [n.action.text for n in old] == ["sell the seeds", "keep the receipt"]
    continued = extract(lead + f"{c} file the records.").norms
    assert len(continued) == 3
    assert continued[-1].action.text == "file the records"
    for norm in (*old, *continued):
        assert norm.bearer
        assert norm.bearer.text == "The Broker"
        assert norm.kind == "right"


@pytest.mark.parametrize(
    "lead", ["commits to the following", "pledges to", "agrees to the following"]
)
@pytest.mark.parametrize("marks", [("1", "2", "3"), ("(a)", "(b)", "(c)")])
@pytest.mark.parametrize("qualifier", ["", "sole ", "absolute "])
def test_only_the_promisors_own_discretion_confers_a_right(
    lead: str, marks: tuple[str, str, str], qualifier: str
) -> None:
    a, b, c = marks
    opening = "The Broker may:\n1 sell the seeds.\n2 keep the receipt.\n\n"
    own = f"at the Dealer\u2019s {qualifier}discretion"
    other = f"at the Broker's {qualifier}discretion"
    text = (
        f"{opening}The Dealer {lead}:\n"
        f"{a} to inspect the goods.\n"
        f"{b} {own}, to replace the seals.\n"
        f"{c} {other}, to return the bags."
    )
    _, _, inspect, replace, send = extract(text).norms
    assert inspect.kind == send.kind == "obligation"
    assert replace.kind == "right"
    assert replace.trigger.text == own
    assert not replace.conditions
    assert [s.text for s in send.conditions] == [other]
    assert [n.verb.text for n in (inspect, replace, send)] == ["inspect", "replace", "return"]
    for n in inspect, replace, send:
        assert n.bearer
        assert n.bearer.start == len(opening)
        assert n.bearer.text == "The Dealer"
        assert text[n.span.start : n.span.end] == n.span.text


@pytest.mark.parametrize(
    "intro", ["No Dealer commits", "The Dealer never commits", "The Dealer does not commit"]
)
@pytest.mark.parametrize("marks", [("1", "2"), ("(a)", "(b)")])
def test_to_deny_a_commitment_is_not_to_forbid_the_actions(
    intro: str, marks: tuple[str, str]
) -> None:
    text = (
        f"{intro} to the following:\n{marks[0]} to inspect the yard.\n{marks[1]} to seal the gate."
    )
    assert not extract(text).norms


def test_the_current_promisor_and_period_govern_the_steps() -> None:
    text = (
        "The Broker must:\nA. close the door.\nB. lock the gate.\n\n"
        "The Dealer agrees that within six weeks of signing it will take the following steps "
        "to keep its stock dry:\nA. inspect the seals.\nB. replace the bags."
    )
    close, lock, inspect, replace = extract(text).norms
    assert not close.timing
    assert not lock.timing
    for n in inspect, replace:
        assert n.bearer
        assert n.bearer.text == "The Dealer"
        assert [s.text for s in n.timing] == ["within six weeks of signing"]


@pytest.mark.parametrize(
    "intro", ["The Dealer states", "The Dealer never agrees", "No Dealer agrees"]
)
def test_steps_without_the_dealers_promise(intro: str) -> None:
    text = (
        f"{intro} that within three days it will take the following steps:\n"
        "A. inspect the seals.\nB. replace the bags."
    )
    assert not extract(text).norms


@pytest.mark.parametrize(
    "trigger", ["shall have no obligation to replace", "has no duty to replace"]
)
def test_exempt_objects_keep_their_shared_negative_and_local_qualifiers(trigger: str) -> None:
    text = (
        "The Broker must:\n(a) inspect the gate.\n(b) keep the receipt.\n\n"
        f"The Dealer {trigger}:\n(a) seats;\n(b) rails damaged by use;\n"
        "(c) parts other than the immediately previous model; the Broker must file a receipt."
    )
    _, _, seats, rails, parts, file = extract(text).norms
    assert [n.verb.text for n in (seats, rails, parts)] == ["seats", "rails", "parts"]
    assert [n.action.text for n in (seats, rails, parts)] == [
        "seats",
        "rails damaged by use",
        "parts",
    ]
    for n in seats, rails, parts:
        assert n.kind == "exemption"
        assert n.bearer
        assert n.bearer.text == "The Dealer"
        assert n.trigger.text == trigger
        assert not n.timing
        assert n.span.end <= text.index("the Broker must file")
    assert not seats.exceptions
    assert not rails.exceptions
    assert [s.text for s in parts.exceptions] == ["other than the immediately previous model"]
    assert file.kind == "obligation"
    assert file.bearer
    assert file.bearer.text == "the Broker"


def test_an_exception_on_one_object_does_not_extend_to_its_sibling() -> None:
    text = "The Dealer has no duty to replace: (a) glass and (b) parts other than brass if damaged."
    glass, parts = extract(text).norms
    assert not glass.exceptions
    assert not glass.conditions
    assert [s.text for s in parts.exceptions] == ["other than brass"]
    assert [s.text for s in parts.conditions] == ["if damaged"]


def test_an_object_can_resume_after_an_exception() -> None:
    text = (
        "The Dealer has no duty to replace: (a) seats; "
        "(b) parts damaged by use other than as specified, or other defects."
    )
    _, parts = extract(text).norms
    assert [s.text for s in parts.exceptions] == ["other than as specified"]
    assert parts.action.text.endswith("or other defects")


def test_multiple_adjectives_modify_the_same_object() -> None:
    text = "The Dealer has no duty to replace: (a) cracked, chipped or broken panes; (b) hinges."
    panes, hinges = extract(text).norms
    assert panes.verb.text == "panes"
    assert panes.action.text == "cracked, chipped or broken panes"
    assert hinges.verb.text == "hinges"


def test_a_new_duty_with_its_own_actor_is_not_an_exempt_object() -> None:
    text = "The Dealer has no duty to replace: (a) seats; (b) the Broker shall file the report."
    seats, file = extract(text).norms
    assert seats.kind == "exemption"
    assert file.bearer
    assert file.bearer.text == "the Broker"
    assert file.kind == "obligation"
    assert file.action.text == "file the report"
