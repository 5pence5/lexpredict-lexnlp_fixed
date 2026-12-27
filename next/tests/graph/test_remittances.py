# SPDX-License-Identifier: MIT
"""A missed remittance is about actual money when the preceding duty says so."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

UNSENT = "if these amounts are not remitted"
SEND = "remit payroll taxes"


def withholding(
    action=SEND,
    *,
    condition=UNSENT,
    actor="Pike",
    modal="must",
    gap="Furthermore, ",
    source="must",
    consequence="indemnify Orla",
):
    earlier = "Pike must remit sales tax"
    promise = f"Pike {source} {action}"
    effect = f"{condition}, {actor} {modal} {consequence}"
    return saved(
        contract(
            f"{earlier}. {promise}. {gap}{effect}.",
            [
                duty("sales", earlier, "Pike", action="remit sales tax"),
                duty("payroll", promise, "Pike", action=action),
                duty("effect", effect, actor, action=consequence, conditions=[condition]),
            ],
        )
    )


@pytest.mark.parametrize(
    "action",
    [
        SEND,
        "deduct and remit monthly contributions",
        "withhold and remit the payroll taxes",
        "be responsible for the deduction and remittance of income tax",
        "be solely responsible for the withholding and remissions of pension contributions",
    ],
)
@pytest.mark.parametrize(
    "condition",
    [
        UNSENT,
        "when such sums have not been remitted",
        "if those payments are not remitted when due",
    ],
)
def test_a_remittance_default_names_the_same_debtor_and_the_immediately_preceding_funds(
    action, condition
):
    graph = withholding(action, condition=condition)
    (edge,) = graph.into("effect", "on_breach")
    assert edge.source == "payroll"
    assert edge.attrs["certain"]
    assert [graph.quote(s) for s in edge.evidence] == [condition, f"Pike must {action}"]
    (answer,) = describe(graph, "payroll").consequences
    assert answer.stated
    assert not describe(graph, "sales").consequences


@pytest.mark.parametrize(
    "changes",
    [
        {"action": "remit tax returns"},
        {"action": "remit copies of the tax receipts"},
        {"action": "remit sales tax forms"},
        {"action": "review the amount to remit"},
        {"action": "withhold the taxes"},
        {"action": "control all remittances"},
        {"gap": "Orla has paid a different charge. "},
        {"source": "must not"},
        {"modal": "shall not"},
        {"actor": "Orla", "consequence": "reimburse Pike"},
        {"condition": "if these amounts are not remitted under another contract"},
        {"condition": "if the invoices are not remitted"},
        {"condition": "if these amounts are remitted"},
    ],
)
def test_missing_documents_different_sums_and_denials_do_not_create_an_indemnity(changes):
    graph = withholding(**changes)
    assert not graph.into("effect", "on_breach")
    for item in ("payroll", "sales"):
        assert not any(c.stated for c in describe(graph, item).consequences)


def invoice(trigger, *, passive=False):
    action = "be invoiced and are payable" if passive else "pay each invoice"
    subject = "Charges" if passive else "Pike"
    bill = f"{subject} shall {action} within ten days after receipt of the invoice"
    rent = "Pike shall pay rent monthly"
    end = f"{trigger}, Orla may terminate the lease"
    return saved(
        contract(
            f"{bill}. {rent}. {end}.",
            [
                duty("bill", bill, subject if not passive else None, action=action),
                duty("rent", rent, "Pike", action="pay rent monthly"),
                duty(
                    "end",
                    end,
                    "Orla",
                    kind="right",
                    conditions=[trigger],
                    action="terminate the lease",
                ),
            ],
        )
    )


@pytest.mark.parametrize(
    "condition",
    [
        "If Pike fails to remit payment of the invoice",
        "If Pike does not remit payment according to the terms of Orla's invoice",
        "If Pike does not remit payment under Orla\u2019s invoice",
    ],
)
def test_a_named_invoice_default_is_not_a_failure_to_pay_rent(condition):
    for passive in (False, True):
        graph = invoice(condition, passive=passive)
        (edge,) = graph.into("end", "on_breach")
        assert edge.source == "bill"
        assert edge.attrs["certain"] is not passive


@pytest.mark.parametrize("paper", ["invoice copies", "the invoice register", "a payment receipt"])
def test_remitting_records_is_not_paying_an_invoice(paper):
    graph = invoice(f"If Pike fails to remit {paper}")
    assert not graph.into("end", "on_breach")
    assert not any(c.stated for c in describe(graph, "bill").consequences)
