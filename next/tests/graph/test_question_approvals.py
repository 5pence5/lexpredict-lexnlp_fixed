# SPDX-License-Identifier: MIT
"""A named approver belongs to the exception for the requested action."""

import pytest

from lexnext import extract
from lexnext.graph import (
    FactPicker,
    Facts,
    ask,
    build_graph,
    facts_from_result,
    find,
    read_question,
)

from .helpers import norm, party

_LEASE = """LEASE AGREEMENT

This lease is between Oak Limited (the "Landlord"), Birch Limited (the "Tenant")
and Jade Limited (the "Agent").

1. POSSESSION
1.1 The Tenant shall not, without the prior written permission of the Landlord:
(a) alter the Premises; (b) sublet the Flat.
1.2 The Tenant must not sublet the Flat without the Agent's written consent.
1.3 The Tenant may sublet the Flat if the Landlord gives prior written consent.
1.4 The Tenant must not sublet the House without the Landlord's permission.
"""


@pytest.fixture(scope="module")
def lease():
    result = extract(_LEASE, locale="en")
    facts = facts_from_result(result)
    parties = {alias: p.id for p in facts.parties for alias in p.aliases}
    return build_graph(facts), FactPicker(result), parties


@pytest.mark.parametrize(
    "question",
    [
        "Can the Tenant sublet the Flat without the prior written permission of the Landlord?",
        "May Birch sublet the Flat without Oak's consent?",
        "Can the Tenant sublet the Flat without the Landlord\u2019s written approval?",
        "Without approval from the Landlord, can the Tenant sublet the Flat?",
        "Can the Tenant sublet the Flat unless the Landlord gives prior written consent?",
    ],
)
def test_the_permission_can_be_above_a_list_or_expressed_as_an_exception(lease, question):
    graph, picker, _ = lease
    (match,) = ask(graph, question).matches
    (pick,) = picker.choose(question)
    assert match.kind == pick.kind == "prohibition"
    assert match.who == ("Birch Limited",)
    assert match.quote.clause == pick.clause == "1.1(b)"
    (exception,) = match.exceptions
    assert exception.text == "without the prior written permission of the Landlord"
    assert exception.text in pick.text
    assert "sublet the Flat" in pick.text


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("Can the Tenant sublet the Flat without consent from Jade Limited?", "1.2"),
        ("Can the Tenant sublet the Flat if the Landlord gives prior written consent?", "1.3"),
        ("Can the Tenant sublet the House without permission from the Landlord?", "1.4"),
    ],
)
def test_another_party_another_object_or_a_positive_condition_selects_its_own_clause(
    lease, question, clause
):
    graph, picker, _ = lease
    (match,) = ask(graph, question).matches
    (pick,) = picker.choose(question)
    assert match.quote.clause == pick.clause == clause


@pytest.mark.parametrize(
    "question",
    [
        "Can the Tenant sublet the Flat without the Tenant's approval?",
        "Can the Tenant sublet the Flat without prior written permission from the Agent?",
        "May Birch sublet the Flat without the Trustee\u2019s consent?",
        "Can the Tenant sell the Flat without the consent of the Landlord?",
        "May the Landlord sublet the Flat without the Agent's consent?",
        "Can the Tenant sublet the House without approval from the Agent?",
        "Can the Tenant sublet the Flat without our consent?",
    ],
)
def test_do_not_drop_a_named_party_or_form_of_consent(lease, question):
    graph, picker, _ = lease
    answer = ask(graph, question)
    assert not answer
    assert find(graph, read_question(graph, question)) == answer
    assert not picker.choose(question)


def test_my_approval_is_not_the_tenants_approval(lease):
    graph, _, parties = lease
    question = "May the Tenant sublet the Flat without my permission?"
    for role, clause in (("Landlord", "1.1(b)"), ("Agent", "1.2")):
        answer = ask(graph, question, asked_by=parties[role])
        (match,) = answer.matches
        assert match.quote.clause == clause
        assert find(graph, answer.query) == answer
    assert not ask(graph, question, asked_by=parties["Tenant"])
    assert ask(graph, question).query.ambiguous_party == "my"


def test_named_recipient_of_notice_is_not_the_approver():
    exception = "without the consent of Pike and notice to Orla"
    text = f"Tor must not transfer the lease {exception}."
    graph = build_graph(
        Facts(
            doc="transfer",
            text=text,
            parties=(party(text, "t", "Tor"), party(text, "p", "Pike"), party(text, "o", "Orla")),
            norms=(
                norm(
                    text,
                    "transfer",
                    text,
                    kind="prohibition",
                    bearer="Tor",
                    action="transfer the lease",
                    exceptions=(exception,),
                ),
            ),
        )
    )
    assert ask(graph, "Can Tor transfer the lease without Pike's consent?")
    assert not ask(graph, "Can Tor transfer the lease without Orla's consent?")


def test_the_payee_in_a_failure_condition_also_has_to_match():
    event = "If Tor fails to pay Pike"
    text = f"{event}, Sable may suspend trading. Orla may supervise."
    graph = build_graph(
        Facts(
            doc="trading",
            text=text,
            parties=(
                party(text, "s", "Sable"),
                party(text, "t", "Tor"),
                party(text, "p", "Pike", "Company"),
                party(text, "o", "Orla", "Company"),
            ),
            norms=(
                norm(
                    text,
                    "suspend",
                    f"{event}, Sable may suspend trading.",
                    kind="permission",
                    bearer="Sable",
                    action="suspend trading",
                    conditions=(event,),
                ),
            ),
        )
    )
    assert ask(graph, "Can Sable suspend trading if Tor fails to pay Pike?")
    assert not ask(graph, "Can Sable suspend trading if Tor fails to pay Orla?")
    unclear = ask(graph, "Can Sable suspend trading if Tor fails to pay the Company?")
    assert not unclear
    assert unclear.query.ambiguous_party == "Company"
