# SPDX-License-Identifier: MIT
"""The creditor claiming interest is distinct from the party paying late."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, build_graph, describe

from .helpers import norm, party
from .test_graph_links import contract, duty

RENT = "Pike shall make the monthly payments"
FILE = "Pike shall file the invoice register"
FEE = "Orla must pay the service fee"
BALANCE = "Pike must pay the balance"
SECTION = f"1 {RENT}. {FILE}. {FEE}."
SECOND = f"2 {BALANCE}."


def account(remedy, *, who="Orla", kind="right", condition=None):
    refs = [(s, target) for s, target in (("clause 1", "c1"), ("clause 2", "c2")) if s in remedy]
    return contract(
        f"{SECTION} {SECOND} 3 {remedy}.",
        [
            duty("rent", RENT, "Pike", action="make the monthly payments"),
            duty("file", FILE, "Pike", action="file the invoice register"),
            duty("fee", FEE, "Orla", action="pay the service fee"),
            duty("balance", BALANCE, "Pike", action="pay the balance"),
            duty("interest", remedy, who, kind=kind, conditions=[condition] if condition else []),
        ],
        clauses=[("1", SECTION), ("2", SECOND), ("3", f"3 {remedy}.")],
        refs=refs,
    )


def consequences(facts):
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    links = {
        edge.source: tuple(graph.quote(span) for span in edge.evidence)
        for edge in graph.into("interest", "on_breach")
    }
    stated = {
        norm.id
        for norm in facts.norms
        if norm.id != "interest" and any(c.stated for c in describe(graph, norm.id).consequences)
    }
    return links, stated


@pytest.mark.parametrize("verb", ["charge", "claim", "recover"])
@pytest.mark.parametrize("kind", ["permission", "right"])
def test_a_creditor_claims_interest_on_the_other_partys_late_payments(verb, kind):
    trigger = "any late payments under clause 1"
    claim = f"Orla may {verb} interest on {trigger}"
    assert consequences(account(claim, kind=kind)) == ({"rent": (trigger, "clause 1")}, {"rent"})


def test_a_reference_governing_withholding_does_not_select_the_debt():
    trigger = "any late payments under clause 1"
    claim = f"Orla may claim interest on {trigger} (other than sums withheld under clause 2)"
    assert consequences(account(claim)) == ({"rent": (trigger, "clause 1")}, {"rent"})


def test_a_conditional_withholding_exception_does_not_exclude_a_whole_clause():
    trigger = "any late payment"
    claim = f"Orla may claim interest on {trigger} (other than payments withheld under clause 2)"
    expected = {"rent": (trigger,), "balance": (trigger,)}
    assert consequences(account(claim)) == (expected, set(expected))


def test_a_debtor_pays_interest_on_its_own_late_payments():
    trigger = "any late payments under clause 1"
    debt = f"Orla shall pay interest on {trigger}"
    assert consequences(account(debt, kind="obligation")) == (
        {"fee": (trigger, "clause 1")},
        {"fee"},
    )


@pytest.mark.parametrize(
    "remedy",
    [
        "Orla may not charge interest on any late payments",
        "Orla shall not have to pay interest on any late payments",
        "No interest shall accrue on any late payments",
        "Any overdue sum shall not bear interest",
        "Interest shall not be payable on any overdue sum",
    ],
)
def test_an_express_denial_of_interest_does_not_trigger_it(remedy):
    assert consequences(account(remedy, kind="prohibition", who=None)) == ({}, set())


def test_a_reference_to_a_late_payment_statute_does_not_identify_an_overdue_sum():
    remedy = "Orla may charge interest under the Late Payment Act"
    assert consequences(account(remedy)) == ({}, set())


@pytest.mark.parametrize("extracted", [True, False])
@pytest.mark.parametrize("after", [False, True])
def test_explicit_failure_picks_the_named_payer_with_or_without_a_condition(extracted, after):
    failure = ("if" if after else "If") + " Pike fails to pay any sum when due"
    remedy = (
        f"Orla may claim interest {failure}" if after else f"{failure}, Orla may claim interest"
    )
    facts = account(remedy, condition=failure if extracted else None)
    expected = {"rent": (failure,), "balance": (failure,)}
    assert consequences(facts) == (expected, set(expected))


def test_a_duty_that_includes_a_payment_is_still_monetary():
    action = "discharge its obligations and make all payments"
    obligation = f"Pike must {action}"
    claim = "Orla may charge interest on any late payments"
    facts = contract(
        f"{obligation}. {claim}.",
        [
            duty("combined", obligation, "Pike", action=action),
            duty("interest", claim, "Orla", kind="right"),
        ],
    )
    assert consequences(facts) == ({"combined": ("any late payments",)}, {"combined"})


def test_unknown_payer_does_not_establish_a_named_partys_late_payment():
    obligation = "The fee is payable on signing"
    claim = "Orla may charge interest on any late payment by Pike"
    facts = contract(
        f"{obligation}. {claim}.",
        [duty("fee", obligation, None, action="payable on signing")],
    )
    graph = build_graph(facts)
    assert not any(c.stated for c in describe(graph, "fee").consequences)


def test_an_overdue_report_is_still_a_possible_breach_of_a_reporting_clause():
    condition = "If the report required by clause 1 is overdue"
    report = "Pike must file the report"
    remedy = f"{condition}, Orla may withhold consent"
    facts = contract(
        f"1 {report}. 2 {remedy}.",
        [
            duty("report", report, "Pike", action="file the report"),
            duty("consent", remedy, "Orla", kind="right", conditions=[condition]),
        ],
        clauses=[("1", f"1 {report}.")],
        refs=[("clause 1", "c1")],
    )
    assert [e.source for e in build_graph(facts).into("consent", "on_breach")] == ["report"]


def test_a_third_party_is_not_the_named_debtor():
    failure = "any late payment by Pike"
    claim = f"Orla may claim interest on {failure}"
    facts = account(claim)
    text = facts.text + " Quinn Ltd shall pay the filing fee."
    facts = replace(
        facts,
        text=text,
        parties=(*facts.parties, party(text, "q", "Quinn Ltd", "Quinn")),
        norms=(
            *facts.norms,
            norm(
                text,
                "filing",
                "Quinn Ltd shall pay the filing fee",
                bearer="Quinn Ltd",
                action="pay the filing fee",
            ),
        ),
    )
    expected = {"rent": (failure,), "balance": (failure,)}
    assert consequences(facts) == (expected, set(expected))


@pytest.mark.parametrize(
    "action",
    [
        "file the invoice",
        "approve the rent",
        "discharge its obligations",
        "settle disputes",
        "pay a deposit",
    ],
)
def test_a_failure_to_pay_rent_is_not_the_only_other_duty_in_a_clause(action):
    first = f"Pike must {action}"
    trigger = "If Pike fails to pay rent due under clause 1"
    remedy = f"{trigger}, Orla may change the lock"
    facts = contract(
        f"1 {first}. 2 {remedy}.",
        [
            duty("other", first, "Pike", action=action),
            duty("lock", remedy, "Orla", kind="right", conditions=[trigger]),
        ],
        clauses=[("1", f"1 {first}.")],
        refs=[("clause 1", "c1")],
    )
    assert not list(build_graph(facts).into("lock", "on_breach"))
