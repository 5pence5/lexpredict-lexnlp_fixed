# SPDX-License-Identifier: MIT
"""Who defaulted when a contract speaks of 'you', 'we' or 'the other party'."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import party
from .test_any_breach import garden
from .test_duty_terms import saved
from .test_graph_links import contract, duty

PERSONAL = [
    "if you breach this Agreement",
    "where we are in breach of this Agreement",
    "if Orla considers that you breach this Agreement",
    "if Orla considers that you have not complied with the terms of this Agreement",
    "upon any breach of this Agreement by you",
    "in the event of your material breach of this Agreement",
    "upon our serious breach of this Agreement",
]
LIST = "if it considers that you have not complied with:\n\nany of the terms and conditions"


def claim(event, *, tagged=True, aliases=(), first=False, third=True):
    grant = "Orla may recover damages"
    if first:
        event = event[0].upper() + event[1:]
    phrase = f"{event}, {grant}" if first else f"{grant} {event}"
    items = []
    if third:
        items.append(duty("milk", "Lark must supply milk", "Lark", action="supply milk"))
    if tagged:
        items.append(
            duty(
                "claim", phrase, "Orla", kind="right", action="recover damages", conditions=[event]
            )
        )
    if not third:
        return saved(garden(phrase, *items))
    facts = garden(f"Lark Ltd agrees. Lark must supply milk. {phrase}", *items)
    parties = (*facts.parties, party(facts.text, "l", "Lark Ltd", "Lark"))
    pronoun = "we" if " we " in event or " our " in event else "you"
    named = tuple(
        replace(p, aliases=(*p.aliases, pronoun)) if p.id in aliases else p for p in parties
    )
    return saved(replace(facts, parties=named))


def stated(graph):
    return {
        source
        for source in ("pay", "mow", "milk")
        if any(c.stated for c in describe(graph, source).consequences)
    }


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize("event", [*PERSONAL, LIST])
def test_an_unknown_or_ambiguous_addressee_never_means_every_other_party(event, tagged):
    for aliases in ((), ("p", "l")):
        graph = claim(event, tagged=tagged, aliases=aliases)
        assert not list(graph.edges("on_breach"))
        assert not stated(graph)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("event", PERSONAL)
def test_the_mapped_party_alone_is_responsible_even_if_another_party_decides(event, first):
    graph = claim(event, first=first, aliases=("p",))
    (edge,) = graph.into("claim", "on_breach")
    assert edge.source == "mow"
    assert edge.attrs == {"scope": "agreement", "certain": True}
    assert graph.quote(edge.evidence[0]) == (event[0].upper() + event[1:] if first else event)
    assert stated(graph) == {"mow"}


@pytest.mark.parametrize(
    ("event", "why"),
    [
        (LIST, "you have not complied with:\n\nany of the terms and conditions"),
        ("upon any breach of this Agreement by you", "breach of this Agreement by you"),
        ("if Orla considers that you breach this Agreement", "you breach this Agreement"),
        ("upon our serious breach of this Agreement", "our serious breach of this Agreement"),
    ],
)
def test_an_untagged_remedy_quotes_the_responsible_party_together_with_the_trigger(event, why):
    graph = claim(event, tagged=False, aliases=("l",))
    assert stated(graph) == {"milk"}
    (answer,) = describe(graph, "milk").consequences
    assert answer.why[0].text == why
    assert answer.why[0].span.start == graph.documents["d"].index(why)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "event",
    [
        "if the other party breaches this Agreement",
        "if the other materially breaches this Agreement",
        "if the other party is materially in breach of the terms of this Agreement",
        "upon the other party\u2019s breach of this Agreement",
        "upon any material breach by the other party",
        "upon any breach of this Agreement by the other party",
    ],
)
def test_the_other_party_means_one_counterparty_and_never_the_holder(event, first):
    graph = claim(event, first=first, third=False)
    (edge,) = graph.into("claim", "on_breach")
    assert edge.source == "mow"
    assert graph.quote(edge.evidence[0]) == (event[0].upper() + event[1:] if first else event)
    assert not any(c.stated for c in describe(graph, "pay").consequences)
    assert any(c.stated for c in describe(graph, "mow").consequences)
    ambiguous = claim(event, first=first)
    assert not ambiguous.into("claim", "on_breach")
    assert not stated(ambiguous)


@pytest.mark.parametrize("first", [True, False])
def test_the_plural_can_identify_both_other_parties(first):
    graph = claim("if the other parties breach this Agreement", first=first)
    assert {e.source for e in graph.into("claim", "on_breach")} == {"mow", "milk"}
    assert stated(graph) == {"mow", "milk"}


@pytest.mark.parametrize(
    "event",
    [
        "if the other party's staff breach this Agreement",
        "if Pike's agents breach this Agreement",
        "upon Pike\u2019s representative\u2019s breach of this Agreement",
        "where its contractor breaches this Agreement",
        "if a customer commits a material breach of this Agreement",
        "upon any breach of this Agreement by your subcontractors",
    ],
)
def test_a_partys_staff_are_not_the_party_in_default(event):
    graph = claim(event, aliases=("p",))
    assert not graph.into("claim", "on_breach")
    assert not stated(graph)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("tagged", [True, False])
def test_either_of_two_named_parties_can_act_against_the_other_but_not_a_third(first, tagged):
    event = ("If" if first else "if") + " the other party breaches this Agreement"
    grant = ("either" if first else "Either") + " the Buyer or the Seller may recover damages"
    phrase = f"{event}, {grant}" if first else f"{grant} {event}"
    items = [
        duty("milk", "Lark must supply milk", "Lark"),
        duty("light", "Lighting must be installed", None),
    ]
    if tagged:
        # The supplied bearer begins at the name, omitting "either the".
        items.append(
            duty(
                "claim",
                phrase,
                "Buyer or the Seller",
                kind="right",
                action="recover damages",
                conditions=[event],
            )
        )
    facts = garden(
        f"Lark Ltd agrees. Lark must supply milk. Lighting must be installed. {phrase}", *items
    )
    parties = (
        party(facts.text, "o", "Orla Ltd", "Orla", "Buyer"),
        party(facts.text, "p", "Pike Ltd", "Pike", "Seller"),
        party(facts.text, "l", "Lark Ltd", "Lark"),
    )
    graph = saved(replace(facts, parties=parties))
    assert stated(graph) == {"mow", "pay"}
    assert not any(c.stated for c in describe(graph, "light").consequences)
    if tagged:
        assert {e.source for e in graph.into("claim", "on_breach")} == {"mow", "pay"}
        for source in ("mow", "pay"):
            (answer,) = describe(graph, source).consequences
            assert answer.duty == "claim"
            assert answer.why[0].text == event


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    ("failure", "covered"),
    [
        ("Pike's breach of this Agreement", {"mow"}),
        ("Pike\u2019s material breach of this Agreement", {"mow"}),
        ("Lark\u2019s failure to perform its obligations under this Agreement", {"milk"}),
        ("Pike or Lark's breach of this Agreement", {"mow", "milk"}),
        ("Pike\u2019s or Lark\u2019s breach of this Agreement", {"mow", "milk"}),
        ("Finch\u2019s breach of this Agreement", set()),
    ],
)
def test_a_possessive_identifies_who_broke_the_agreement(first, tagged, failure, covered):
    event = f"upon {failure}"
    graph = claim(event, first=first, tagged=tagged)
    assert stated(graph) == covered
    if tagged:
        assert {e.source for e in graph.into("claim", "on_breach")} == covered
    for key in covered:
        (answer,) = describe(graph, key).consequences
        assert answer.why[0].text == (
            ("Upon " if first else "upon ") + failure if tagged else failure
        )


@pytest.mark.parametrize("condition", [True, False])
def test_indemnity_for_the_indemnitors_own_breach_keeps_its_actor_in_the_evidence(condition):
    event = "Pike\u2019s breach of this Agreement"
    phrase = f"Pike shall indemnify Orla against losses resulting from {event}"
    item = duty(
        "claim",
        phrase,
        "Pike",
        action="indemnify Orla",
        conditions=["breach of this Agreement"] if condition else [],
    )
    graph = saved(garden(phrase, item))
    (edge,) = graph.edges("on_breach")
    assert (edge.source, edge.target) == ("mow", "claim")
    assert graph.quote(edge.evidence[0]) == event
    (answer,) = describe(graph, "mow").consequences
    assert answer.duty == "claim"
    assert answer.stated
    assert not describe(graph, "pay").consequences


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize(
    ("action", "failure", "grant"),
    [
        ("return the key", "failure to return the key", "suspend access"),
        ("pay rent", "failure to pay rent", "charge a penalty"),
        ("pay rent", "non-payment of rent", "charge a penalty"),
        ("pay rent", "late payment of rent", "charge interest"),
        ("pay rent", "failure to pay any sum", "charge interest"),
    ],
)
def test_a_possessive_selects_one_of_several_matching_duties(action, failure, grant, tagged):
    event = f"upon Pike\u2019s {failure}"
    phrase = f"Orla may {grant} {event}"
    rows = [("a", "Orla"), ("b", "Pike"), ("c", "Lark")]
    items = [duty(key, f"{name} must {action}", name, action=action) for key, name in rows]
    text = ". ".join([*(item[1] for item in items), phrase]) + "."
    if tagged:
        items.append(duty("claim", phrase, "Orla", kind="right", conditions=[event]))
    facts = contract(text, items)
    graph = saved(replace(facts, parties=(*facts.parties, party(facts.text, "l", "Lark"))))
    assert {key for key, _ in rows if describe(graph, key).consequences} == {"b"}
    (answer,) = describe(graph, "b").consequences
    assert "Pike\u2019s" in answer.why[0].text
    if tagged:
        (edge,) = graph.edges("on_breach")
        assert (edge.source, edge.target) == ("b", "claim")
