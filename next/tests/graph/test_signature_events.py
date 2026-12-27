# SPDX-License-Identifier: MIT
"""Check shared document recognition independently of graph construction and search."""

import pytest

from lexnext.graph import signature_events as signing

_NAMES = "Rill Services|Agent|Rill"


@pytest.mark.parametrize(
    ("action", "document"),
    [
        ("sign this Agreement", "contract"),
        ("shall jointly sign and return the contract by Friday", "contract"),
        ("must not execute a contract amendment", "amendment"),
        ("sign the annex to this Agreement", "annex"),
        ("sign Annex B to the contract", "annex:b"),
        ("sign the Addendum No. 2", "addendum:2"),
        ("execute Schedule 1.3.", "schedule:1.3"),
        ("sign schedule A-2 electronically", "schedule:a-2"),
        ("execute the agreement schedule", "schedule"),
        ("send the signed agreement", None),
        ("deliver an executed contract", None),
        ("sign a contract amendment request", None),
        ("sign the agreement cover page", None),
        ("witness the Agent sign this Agreement", None),
        ("execute work under this Agreement", None),
    ],
)
def test_document_is_the_object_of_the_signing_verb(action, document):
    assert signing.direct(action) == document


@pytest.mark.parametrize(
    ("event", "document", "missed"),
    [
        ("If Rill Services signs the Agreement", "contract", False),
        ("when the Agent executes and delivers Schedule 2", "schedule:2", False),
        ("the Agent has signed the Addendum", "addendum", False),
        ("Rill has signed and returned the contract", "contract", False),
        ("If Rill Services does not sign an annex", "annex", True),
        ("If Rill fails to electronically sign the contract", "contract", True),
        ("if the Agent has not executed Annex A", "annex:a", True),
        ("If the Agent refuses to sign the contract amendment", "amendment", True),
        ("when we fail to sign this Agreement", "contract", True),
    ],
)
def test_act_and_omission_have_distinct_polarity(event, document, missed):
    assert signing.event(event, _NAMES) == document
    assert signing.event(event, _NAMES, missed=missed) == document
    assert signing.event(event, _NAMES, missed=not missed) is None
    assert signing.failed(event) is missed


@pytest.mark.parametrize(
    ("text", "failure"),
    [
        ("If Rill reports the Agent fails to sign this Agreement", True),
        ("Rill fails to sign a letter to terminate the agreement", True),
        ("If Rill does not fail to sign the Agreement", True),
        ("If Rill arranges for the Agent to sign this Agreement", False),
        ("If the Agent delivers a signed agreement", False),
        ("If Rill fails to send the signed agreement", False),
        ("If Orion signs this Agreement", False),
    ],
)
def test_nested_or_unknown_event_is_not_a_direct_signature(text, failure):
    assert signing.failed(text) is failure
    assert signing.event(text, _NAMES) is None
