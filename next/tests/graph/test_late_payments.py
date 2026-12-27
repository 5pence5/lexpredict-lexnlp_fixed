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


def service_payments(condition, *, heading="Payments", local=True):
    rent = "Pike must pay the rent" if local else "Pike must itemise the rent"
    license_fee = "Pike must pay the licence fee" if local else "Pike must record the licence fee"
    penalty = f"{condition}, interest shall accrue"
    event = "Pike shall pay the event fee"
    first = f"1 {heading}. {rent}. {license_fee}. {penalty}."
    other = f"2 Sponsorship. {event}."
    facts = contract(
        f"{first} {other}",
        [
            duty("rent", rent, "Pike", action=rent.split("must ")[1]),
            duty("fee", license_fee, "Pike", action=license_fee.split("must ")[1]),
            duty("interest", penalty, None, action="accrue", conditions=[condition]),
            duty("event", event, "Pike", action="pay the event fee"),
        ],
        clauses=[("1", first), ("2", other)],
    )
    return replace(facts, clauses=(replace(facts.clauses[0], heading=heading), facts.clauses[1]))


def test_in_the_event_of_is_not_an_unpaid_event_fee():
    condition = "In the event that any payment due hereunder is not made when due"
    facts = service_payments(condition, heading="Terms")
    links, stated = consequences(facts)
    assert links == dict.fromkeys(("rent", "fee", "event"), (condition,))
    assert stated == set(links)


def test_a_fee_actually_named_for_an_event_remains_specific():
    condition = "In the event that Pike fails to pay the event fee"
    graph = build_graph(service_payments(condition, heading="Terms"))
    assert [e.source for e in graph.into("interest", "on_breach")] == ["event"]


def test_a_payment_section_can_leave_debts_from_other_sections_for_review():
    condition = "In the event that any payment due hereunder is not made when due"
    facts = service_payments(condition)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    direct = {e.source: e.attrs["certain"] for e in graph.into("interest", "on_breach")}
    assert direct == {"rent": True, "fee": True, "event": False}
    assert consequences(facts)[1] == {"rent", "fee"}
    assert describe(graph, "event").consequences


def test_a_payment_section_does_not_cut_off_expressly_agreement_wide_interest():
    condition = "If any sum due under this Agreement is not paid when due"
    facts = service_payments(condition)
    links, stated = consequences(facts)
    assert set(links) == stated == {"rent", "fee", "event"}


@pytest.mark.parametrize(
    "condition",
    [
        "If any payment under this Agreement has not been paid",
        "If any sum due under the settlement is not paid",
        "If any payment under this Agreement is not made when due",
    ],
)
def test_an_unpaid_sum_under_an_agreement_is_distinct_from_failed_negotiation(condition):
    links, _ = consequences(service_payments(condition))
    assert set(links) == {"rent", "fee", "event"}


@pytest.mark.parametrize(
    "condition",
    [
        "If agreement is not reached on payment terms",
        "If a settlement is not made",
        "If the parties fail to agree on an amount",
    ],
)
def test_failed_negotiations_do_not_imply_nonpayment(condition):
    assert consequences(service_payments(condition)) == ({}, set())


def test_a_late_payment_caption_does_not_create_a_second_answer():
    condition = "If any payment is not made when due"
    remedy = f"{condition}, interest shall accrue"
    full = f"4.1 Late Payments: {remedy}."
    facts = contract(
        f"{RENT}. {full}",
        [
            duty("rent", RENT, "Pike", action="make the monthly payments"),
            duty("interest", remedy, None, action="accrue", conditions=[condition]),
        ],
        clauses=[("4.1", full)],
    )
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (answer,) = describe(graph, "rent").consequences
    assert answer.stated
    assert answer.duty == "interest"
    assert answer.why[0].text == condition
    assert answer.why[0].span.start == facts.text.index(condition)


def test_a_heading_without_any_local_payment_cannot_isolate_the_interest_rule():
    condition = "If any payment due hereunder is not made when due"
    links, stated = consequences(service_payments(condition, local=False))
    assert set(links) == stated == {"event"}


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


def lease(remedy, *, tagged):
    rows = [
        ("rent", "Pike", "pay the rent"),
        ("deposit", "Pike", "pay a deposit equal to the rent"),
        ("premium", "Pike", "pay the premium"),
        ("report", "Pike", "file a report on rent"),
        ("other", "Orla", "pay rent on a trailer"),
    ]
    items = [duty(k, f"{p} must {a}", p, action=a) for k, p, a in rows]
    text = ". ".join([*(item[1] for item in items), remedy]) + "."
    if tagged:
        items.append(duty("claim", remedy, "Orla", kind="right"))
    graph = ContractGraph.from_json(build_graph(contract(text, items)).to_json())
    return graph, {key for key, _, _ in rows if describe(graph, key).consequences}


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize(
    ("charge", "trigger", "source"),
    [
        ("also impose penalties for", "late rent payments", "rent"),
        ("assess a surcharge on", "late rent", "rent"),
        ("charge a penalty", "if Pike fails to pay rent", "rent"),
        ("levy a late fee on", "overdue rent", "rent"),
        ("recover late fees on", "any overdue rent payment", "rent"),
        ("charge interest on", "any late rent payments", "rent"),
        ("charge interest on", "late payment of the rent", "rent"),
        ("charge interest on", "any overdue premium payments", "premium"),
        ("levy a penalty on", "overdue deposits", "deposit"),
    ],
)
def test_a_penalty_follows_only_the_named_debt_of_the_late_payer(charge, trigger, source, tagged):
    graph, answers = lease(f"Orla may {charge} {trigger}", tagged=tagged)
    assert answers == {source}
    if tagged:
        (edge,) = graph.edges("on_breach")
        assert (edge.source, edge.target, edge.attrs["certain"]) == (source, "claim", True)
        assert [graph.quote(span) for span in edge.evidence] == [trigger]
    else:
        (answer,) = describe(graph, source).consequences
        assert not answer.stated


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize(
    "remedy",
    [
        "Orla may not levy a late fee on overdue rent",
        "Orla cannot impose penalties for late rent payments",
        "Orla may not impose a penalty for late payment of rent",
        "Orla may recover late fees on overdue reports about rent",
        "Orla may record penalties for late rent payments",
        "Orla may recover late fees on rent",
    ],
)
def test_denials_and_mentions_of_fees_do_not_create_payment_defaults(remedy, tagged):
    graph, answers = lease(remedy, tagged=tagged)
    assert not answers
    assert not list(graph.edges("on_breach"))


@pytest.mark.parametrize("label", ["the late fee", "any late payment charge", "any late fees"])
def test_paying_a_late_fee_is_not_itself_a_breach(label):
    debt = "Orla must pay the bill"
    trigger = f"If Orla pays {label}"
    restore = f"{trigger}, Pike may restore access"
    facts = contract(
        f"{debt}. {restore}.",
        [
            duty("bill", debt, "Orla"),
            duty("restore", restore, "Pike", kind="permission", conditions=[trigger]),
        ],
    )
    graph = build_graph(facts)
    assert not list(graph.edges("on_breach"))
    assert not describe(graph, "bill").consequences


def test_a_failure_to_pay_a_late_fee_can_itself_trigger_a_remedy():
    fee = "Orla must pay the late fee"
    trigger = "If Orla fails to pay the late fee"
    suspend = f"{trigger}, Pike may suspend access"
    facts = contract(
        f"{fee}. {suspend}.",
        [
            duty("fee", fee, "Orla"),
            duty("stop", suspend, "Pike", kind="right", conditions=[trigger]),
        ],
    )
    (edge,) = build_graph(facts).edges("on_breach")
    assert (edge.source, edge.target, edge.rule) == ("fee", "stop", "unpaid")


def test_the_deposit_does_not_become_rent_when_no_one_owes_rent():
    debt = "Pike shall pay a deposit equal to the rent"
    claim = "Orla may charge interest if Pike fails to pay rent"
    facts = contract(
        f"{debt}. {claim}.",
        [duty("deposit", debt, "Pike"), duty("claim", claim, "Orla", kind="right")],
    )
    graph = build_graph(facts)
    assert not describe(graph, "deposit").consequences
    assert not list(graph.edges("on_breach"))


@pytest.mark.parametrize("named", [True, False])
def test_a_named_rent_payer_takes_precedence_over_passive_payment_instructions(named):
    rent = "Pike shall pay the rent"
    method = "Rent shall be paid by bank transfer"
    penalty = "Orla may levy a penalty on overdue rent"
    items = [duty("rent", rent, "Pike", action="pay the rent")] if named else []
    items.extend(
        [
            duty("method", method, None, action="be paid by bank transfer"),
            duty("interest", penalty, "Orla", kind="right"),
        ]
    )
    facts = contract(". ".join(item[1] for item in items) + ".", items)
    graph = build_graph(facts)
    (edge,) = graph.edges("on_breach")
    assert edge.source == ("rent" if named else "method")
    assert edge.attrs["certain"] is named
    assert bool(describe(graph, "method").consequences) is not named


@pytest.mark.parametrize(
    ("remedy", "holder", "kind"),
    [
        ("Pike shall pay Orla a penalty on overdue rent", "Pike", "obligation"),
        ("Orla may impose penalties for late rent payments by Pike", "Orla", "right"),
        ("Orla may claim interest on any late payment of rent by Pike", "Orla", "right"),
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_a_named_payer_controls_even_with_two_possible_debtors(remedy, holder, kind, tagged):
    rows = [("a", "Orla"), ("b", "Pike"), ("c", "Quinn")]
    items = [duty(key, f"{name} must pay rent", name, action="pay rent") for key, name in rows]
    text = ". ".join([*(item[1] for item in items), remedy]) + "."
    if tagged:
        items.append(duty("claim", remedy, holder, kind=kind))
    facts = contract(text, items)
    graph = build_graph(replace(facts, parties=(*facts.parties, party(facts.text, "q", "Quinn"))))
    assert {key for key, _ in rows if describe(graph, key).consequences} == {"b"}
    if tagged:
        (edge,) = graph.edges("on_breach")
        assert (edge.source, edge.target, edge.attrs["certain"]) == ("b", "claim", True)


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    ("claim", "condition"),
    [
        ("Orla may charge interest on any overdue invoice", None),
        (
            "If Pike fails to pay an invoice, Orla may suspend service",
            "If Pike fails to pay an invoice",
        ),
        (
            "If an invoice is not paid when due, Orla may suspend service",
            "If an invoice is not paid when due",
        ),
    ],
)
def test_invoice_defaults_cover_billed_sums_only(claim, condition, tagged):
    actions = [
        ("bill", "pay each invoice", ""),
        ("fees", "pay the support fees", " within 10 days after receipt of the invoice"),
        ("deposit", "pay a deposit", " on signing"),
        ("cash", "pay a filing fee without an invoice", ""),
        ("copy", "pay for printing the invoice register", ""),
        ("travel", "pay travel charges and file an invoice", ""),
        ("notice", "notify Orla about the invoice", ""),
    ]
    items = [duty(key, f"Pike must {act}{tail}", "Pike", action=act) for key, act, tail in actions]
    text = ". ".join([*(item[1] for item in items), claim]) + "."
    if tagged:
        conditions = [condition] if condition else []
        items.append(duty("claim", claim, "Orla", kind="right", conditions=conditions))
    graph = ContractGraph.from_json(build_graph(contract(text, items)).to_json())
    answers = {key: describe(graph, key).consequences for key, _, _ in actions}
    assert {key for key, hits in answers.items() if hits} == {"bill", "fees"}
    if tagged:
        assert {e.source for e in graph.into("claim", "on_breach")} == {"bill", "fees"}
    if condition is None:
        for key in ("bill", "fees"):
            (answer,) = answers[key]
            assert answer.stated
            assert "any overdue invoice" in {quote.text for quote in answer.why}


def test_a_qualified_invoice_is_not_a_blanket_charge_on_all_invoices():
    payment = "Pike must pay each invoice"
    interest = "Orla may charge interest on any overdue repair invoice"
    facts = contract(
        f"{payment}. {interest}.",
        [
            duty("payment", payment, "Pike", action="pay each invoice"),
            duty("interest", interest, "Orla", kind="right"),
        ],
    )
    graph = build_graph(facts)
    (edge,) = graph.edges("on_breach")
    assert not edge.attrs["certain"]
    assert not any(c.stated for c in describe(graph, "payment").consequences)


@pytest.mark.parametrize(
    ("later", "billed"),
    [
        (", and Orla shall invoice it each June", True),
        (", and Orla will bill that amount quarterly", True),
        (", which Orla must invoice within a month", True),
        (", and Orla shall invoice the inspection fee separately", False),
        (", and Orla will not invoice it", False),
        (". Orla will invoice it", False),
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_a_separate_billing_duty_needs_a_reference_to_the_payment(later, billed, tagged):
    charge = "The annual fee is payable in advance"
    claim = "Orla may charge interest on any overdue invoice"
    items = [duty("fee", charge, None, action="payable")]
    if tagged:
        items.append(duty("claim", claim, "Orla", kind="right"))
    graph = build_graph(contract(f"{charge}{later}. {claim}.", items))
    assert bool(describe(graph, "fee").consequences) is billed
    if tagged:
        assert bool(list(graph.into("claim", "on_breach"))) is billed


def assessment(phrase, *, second=None, legal_limit=False, clipped=False):
    price = "Pike must pay Orla rent each month"
    bill = "Pike must pay each invoice"
    refund = "If the machine is returned, Orla shall refund Pike the deposit"
    limit = "to the extent allowed by law"
    claim = phrase + (f", {limit}" if legal_limit else "")
    quote = claim.split(",")[0] if clipped else claim
    obligations = [
        duty("rent", price, "Pike", action="pay Orla rent each month"),
        duty("invoice", bill, "Pike", action="pay each invoice"),
        duty(
            "return",
            refund,
            "Orla",
            action="refund Pike the deposit",
            conditions=["If the machine is returned"],
        ),
        duty("interest", quote, None, conditions=[limit] if legal_limit else []),
    ]
    if second:
        obligations.append(duty("fee", second, "Orla", action="pay Pike a brokerage fee"))
    text = f"{price}. {bill}. {refund}. {second + '. ' if second else ''}{claim}."
    return contract(text, obligations)


@pytest.mark.parametrize(
    ("trigger", "name"),
    [
        ("Any late payments under this Agreement", "service fee"),
        ("Each overdue sum", "service charge"),
        ("Late payments by Pike", "processing fee"),
        ("All overdue payments", "administrative charge"),
    ],
)
@pytest.mark.parametrize("legal_limit", [True, False])
def test_a_charge_assessed_on_payments_does_not_reach_a_contingent_refund(
    trigger, name, legal_limit
):
    article = "an" if name.startswith("a") else "a"
    facts = assessment(
        f"{trigger} will be assessed {article} {name} of $20", legal_limit=legal_limit
    )
    assert consequences(facts) == ({"rent": (trigger,), "invoice": (trigger,)}, {"rent", "invoice"})


@pytest.mark.parametrize(
    ("trigger", "debt"),
    [
        ("Any late payment of rent", "rent"),
        ("Each overdue invoice", "invoice"),
        ("A late payment by Orla", "fee"),
    ],
)
def test_a_service_charge_respects_the_named_debt_and_payer(trigger, debt):
    facts = assessment(
        f"{trigger} shall be subject to a service charge of $12",
        second="Orla must pay Pike a brokerage fee",
    )
    assert consequences(facts) == ({debt: (trigger,)}, {debt})


@pytest.mark.parametrize(
    "claim",
    [
        "No late payments shall be assessed a service charge",
        "Late payments will not be subject to an administrative charge",
        "Any late payments under another agreement will be assessed a service fee",
        "Each late payment by a reseller shall be assessed a service fee",
        "Any late payment by Orla shall be assessed a service fee",
        "Any late payment will be assessed a service fee unless disputed",
        "Any late payment will be assessed a service fee, which Orla waives",
        "Any late payment will be assessed a service charge, but no fee shall be due",
    ],
)
def test_assessment_needs_an_applicable_grant_even_if_the_extracted_duty_stops_short(claim):
    assert consequences(assessment(claim, clipped=True)) == ({}, set())


def test_an_unnamed_payer_with_reciprocal_fees_is_unresolved():
    facts = assessment(
        "Any late payments will be assessed a service fee of $50",
        second="Orla must pay Pike a brokerage fee",
    )
    assert consequences(facts) == ({}, set())


def test_recipient_of_a_passive_payment_is_not_the_late_payer():
    price = "Pike shall be paid a daily fee"
    charge = "Any late payments by Pike shall be assessed a service fee of $15"
    facts = contract(
        f"{price}. {charge}.",
        [
            duty("price", price, "Pike", action="be paid a daily fee"),
            duty("interest", charge, None),
        ],
    )
    assert consequences(facts) == ({}, set())
