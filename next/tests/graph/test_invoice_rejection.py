# SPDX-License-Identifier: MIT
"""An invoice's required form and supporting documents can be separate promises."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at, party
from .test_duty_terms import saved
from .test_graph_links import contract, duty

DEFECT = "is not a Valid Form Invoice with an Invoice Approval Certificate"
DOCUMENT = "Invoice Approval Certificate"


def invoice(*, sender="Pike", holder="Orla", recipient="Orla", defect=DEFECT, modal="may", tail=""):
    dispatch = f"submit to {recipient} an {DOCUMENT}"
    form = f"submit correctly formatted invoices to {recipient}"
    entries = [
        ("format", "Pike", form),
        ("enclose", "Pike", dispatch),
        ("currency", "Pike", "submit invoices denominated in sterling"),
        ("copy", "Pike", "resubmit the corrected invoice and Invoice Approval Certificate"),
        ("other", "Pike", "provide a Tax Clearance Certificate"),
        ("lark", "Lark", "submit properly formatted invoices to Orla"),
        ("other-pack", "Lark", "provide an Invoice Approval Certificate to Orla"),
    ]
    pieces = ["Lark Ltd agrees."]
    norms = []
    for name, who, action in entries:
        phrase = f"{who} must {action}"
        pieces.append(f"{phrase}.")
        norms.append(duty(name, phrase, who, action=action))
    refusal = f"reject any invoice received from {sender}, which {defect}"
    right = f"{holder} {modal} {refusal}"
    pieces.append(f"{right}{tail}.")
    norms.append(duty("reject", right, holder, action=refusal, kind="right"))
    facts = contract(" ".join(pieces), norms)
    return replace(facts, parties=(*facts.parties, party(facts.text, "l", "Lark Ltd", "Lark")))


@pytest.mark.parametrize("modal", ["may", "shall be entitled to", "has the right to"])
def test_a_single_rejection_can_follow_a_missing_document_or_the_wrong_format(modal):
    facts = invoice(modal=modal)
    graph = saved(facts)
    edges = graph.into("reject", "on_breach")
    assert {e.source for e in edges} == {"format", "enclose"}
    start = facts.text.index("reject any invoice")
    for e in edges:
        assert e.rule == "invoice_rejection"
        assert e.attrs == {"certain": True, "scope": "duty"}
        promised, required = (
            ("correctly formatted invoices", "Valid Form Invoice")
            if e.source == "format"
            else (DOCUMENT, DOCUMENT)
        )
        assert [graph.quote(s) for s in e.evidence] == [DEFECT, "Pike", required, promised]
        assert [(s.start, s.end) for s in e.evidence] == [
            at(facts.text, DEFECT, start),
            at(facts.text, "Pike", start),
            at(facts.text, required, start),
            at(facts.text, promised),
        ]
        assert not any(c.stated for c in describe(graph, e.source).consequences)


def test_a_different_named_sender_has_different_promises():
    graph = saved(invoice(sender="Lark", defect=DEFECT.replace(" with an ", " accompanied by an ")))
    assert {e.source for e in graph.into("reject", "on_breach")} == {"lark", "other-pack"}


@pytest.mark.parametrize(
    "defect",
    [
        "is not a properly formatted invoice",
        "is not a valid invoice with a Delivery Report",
    ],
)
def test_the_grant_does_not_name_the_missing_certificate(defect):
    graph = saved(invoice(defect=defect))
    (edge,) = graph.into("reject", "on_breach")
    assert edge.source == "format"


@pytest.mark.parametrize(
    "change",
    [
        {"sender": "an employee of Pike"},
        {"sender": "Pike or Lark"},
        {"sender": "Orla"},
        {"holder": "Lark"},
        {"recipient": "Lark"},
        {"recipient": "the nominated agent of Orla or its assigns"},
        {"holder": "Under no circumstances Orla"},
        {"defect": DEFECT.replace("is not", "is")},
        {"modal": "may not"},
        {"modal": "has no right to"},
        {"tail": " unless otherwise agreed"},
    ],
)
def test_the_wrong_party_or_an_incomplete_grant_cannot_create_certain_links(change):
    graph = saved(invoice(**change))
    assert not any(e.attrs["certain"] for e in graph.into("reject", "on_breach"))
    for name in ("format", "enclose", "copy", "currency"):
        assert not any(c.stated for c in describe(graph, name).consequences)
