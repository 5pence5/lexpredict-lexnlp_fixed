# SPDX-License-Identifier: MIT
"""An insertion before 'to' can qualify every act in a labelled list."""

import pytest

from lexnext.extractors.obligations import extract


@pytest.mark.parametrize(
    "opening",
    [
        "is not entitled",
        "shall not be permitted",
        "is not authorised",
        "is not allowed",
        "has no right",
        "has no authority",
    ],
)
@pytest.mark.parametrize(
    "body",
    [
        ": (a) alter the shop; (b) sublet the flat.",
        " (i) alter the shop; (ii) sublet the flat.",
        " — (a) alter the shop; (b) sublet the flat.",
        ":\r\n\r\n• alter the shop\r\n• sublet the flat.",
    ],
)
def test_consent_before_the_link_governs_each_action(opening: str, body: str) -> None:
    condition = "without the prior written consent of the Owner"
    text = f"The Tenant {opening} {condition} to{body}"
    norms = extract(text).norms
    assert [n.action.text for n in norms] == ["alter the shop", "sublet the flat"]
    for n in norms:
        assert n.kind == "prohibition"
        assert n.bearer.text == "The Tenant"
        assert n.trigger.text == f"{opening} {condition} to"
        assert [e.text for e in n.exceptions] == [condition]
        assert not n.conditions
        for piece in (n.action, n.trigger, n.bearer, n.verb, *n.exceptions):
            assert text[piece.start : piece.end] == piece.text


@pytest.mark.parametrize(
    ("opening", "kind"),
    [
        ("has a duty", "obligation"),
        ("is required", "obligation"),
        ("is not obliged", "exemption"),
        ("is entitled", "right"),
        ("reserves the right", "right"),
    ],
)
def test_a_request_and_a_local_condition_do_not_reach_the_next_party(
    opening: str, kind: str
) -> None:
    text = (
        f"The Seller {opening} upon request to: (a) inspect the goods if damaged; "
        "(b) report the results. The Buyer shall pay the fee."
    )
    first, second, third = extract(text).norms
    assert first.kind == second.kind == kind
    assert first.bearer.text == second.bearer.text == "The Seller"
    assert [p.text for p in first.conditions] == ["upon request", "if damaged"]
    assert [p.text for p in second.conditions] == ["upon request"]
    assert third.bearer.text == "The Buyer"
    assert not third.conditions


@pytest.mark.parametrize("negative", ["not", "never"])
def test_a_negative_before_to_stays_out_of_the_timing(negative: str) -> None:
    text = (
        f"The Agent is required during the Term {negative} to: "
        "(a) sell the goods; (b) return the order."
    )
    first, second = extract(text).norms
    for n in (first, second):
        assert n.kind == "prohibition"
        assert n.trigger.text.endswith(f"{negative} to")
        assert [p.text for p in n.timing] == ["during the Term"]


@pytest.mark.parametrize(
    "statement",
    [
        "The Tenant is not entitled without consent to: (a) a refund; (b) the rent.",
        "The Tenant is not entitled without consent to: (a) the shop; (b) the house.",
        "The Tenant is not permitted without consent to send notices to: (a) Oak; (b) Pine.",
        "The Tenant is not permitted without consent to:",
        "The Tenant is not permitted without consent to: (a)",
    ],
)
def test_a_recipient_or_an_unfinished_list_is_not_an_action(statement: str) -> None:
    assert not any(n.label for n in extract(statement).norms)
