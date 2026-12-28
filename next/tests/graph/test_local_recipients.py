# SPDX-License-Identifier: MIT
"""A local mention can rule out the wrong recipient without creating an alias."""

import re
from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import Facts, describe, facts_from_result, late_payments
from lexnext.graph.transfer_events import Recipients
from lexnext.graph.who import Parties

from .helpers import at, clause, norm, party
from .test_duty_terms import saved


def invoices(action, *, tagged=True, raw=False):
    header = (
        'This Agreement is between Hale Limited (the "Buyer"), '
        'Juniper Limited (the "Seller") and Arden Limited (the "Broker").\n\n1. INVOICES\n'
    )
    first, second = action.format("Juniper"), action.format("Arden")
    event = f"If Hale fails to {second}"
    one, two = (f"Hale shall {act} within 7 days." for act in (first, second))
    third = f"{event}, Juniper may suspend access."
    text = f"{header}1.1 {one}\n1.2 {two}\n1.3 {third}\n"
    if raw:
        return facts_from_result(extract(text, locale="en"))

    def company(name):
        mentions = tuple(m.span() for m in re.compile(name).finditer(text, len(header)))
        return replace(party(text, name.lower(), name + " Limited"), mentions=mentions)

    norms = [
        norm(text, "one", one, bearer="Hale", action=first),
        norm(text, "two", two, bearer="Hale", action=second),
    ]
    if tagged:
        norms.append(
            norm(text, "stop", third, kind="permission", bearer="Juniper", conditions=(event,))
        )
    return Facts(
        doc="invoices",
        text=text,
        parties=tuple(company(name) for name in ("Hale", "Juniper", "Arden")),
        norms=tuple(norms),
        clauses=tuple(clause(text, f"1.{i}", q) for i, q in enumerate((one, two, third), 1)),
    )


@pytest.mark.parametrize("options", [{}, {"tagged": False}, {"raw": True}])
@pytest.mark.parametrize("action", ["pay {} the invoice", "send the invoice to {}"])
def test_only_a_transfer_to_the_named_company_carries_its_remedy(action, options):
    facts = invoices(action, **options)
    assert Parties(facts).lookup("Arden") is None
    graph = saved(facts)
    one, two, *rest = facts.norms
    assert not list(graph.out(one.id, "on_breach"))
    assert not describe(graph, one.id).consequences
    assert describe(graph, two.id).consequences
    if options.get("tagged", True):
        (edge,) = graph.out(two.id, "on_breach")
        assert edge.target == rest[0].id


@pytest.mark.parametrize(
    ("name", "phrase", "other"),
    [
        ("Juniper", "pay the Juniper", "Arden Limited"),
        ("Juniper", "pay Juniper's invoice", "Arden Limited"),
        ("Juniper", "pay Juniper project manager", "Arden Limited"),
        ("Juniper", "pay Juniper the invoice", "Juniper Group Inc."),
        ("Juniper", "pay Juniper the invoice", "The Juniper Company"),
        ("Juniper", "pay Juniper and Arden", "Arden Limited"),
        ("Juniper", "pay Juniper for Juniper", "Arden Limited"),
        ("Bank", "pay Bank the invoice", "Arden Limited"),
        ("Rent", "pay Rent", "Arden Limited"),
        ("Interest", "pay Interest", "Arden Limited"),
        ("costs", "pay costs", "Arden Limited"),
        ("ABCD", "pay ABCD the invoice", "Arden Limited"),
    ],
)
def test_a_generic_object_or_ambiguous_mention_is_not_a_named_creditor(name, phrase, other):
    text = f"{name} Limited and {other}.\nHale shall {phrase}."
    start = text.index(phrase)
    item = replace(party(text, "a", name + " Limited"), mentions=(at(text, name, start),))
    facts = Facts(doc="bill", text=text, parties=(item, party(text, "b", other)))
    recipients = Recipients(text, Parties(facts))
    assert late_payments.creditor(phrase, recipients, start) is None


def test_the_same_spelling_elsewhere_does_not_inherit_the_reference():
    facts = invoices("pay {} the invoice")
    phrase = "pay Arden the invoice"
    start = facts.text.index(phrase)
    arden = facts.parties[-1]
    facts = replace(
        facts, parties=(*facts.parties[:-1], replace(arden, mentions=arden.mentions[:1]))
    )
    recipients = Recipients(facts.text, Parties(facts))
    assert late_payments.creditor(phrase, recipients, start) == arden.id
    assert late_payments.creditor(phrase, recipients, facts.text.rindex(phrase)) is None
    assert late_payments.creditor("pay Arden the balance", recipients, start) is None


def test_a_shared_mention_is_not_disambiguated_by_matching_the_first_word():
    facts = invoices("pay {} the invoice")
    hale, juniper, arden = facts.parties
    shared = (*juniper.mentions, arden.mentions[0])
    facts = replace(facts, parties=(hale, replace(juniper, mentions=shared), arden))
    recipients = Recipients(facts.text, Parties(facts))
    phrase = "pay Arden the invoice"
    assert late_payments.creditor(phrase, recipients, facts.text.index(phrase)) is None
