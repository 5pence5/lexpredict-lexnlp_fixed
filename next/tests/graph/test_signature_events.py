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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Must the Agent sign Annex A under clause 4?", True),
        ("Who must sign and return Annex A?", True),
        ("Will we pay if the Agent has signed Annex A?", True),
        ("What duties are in the signed Annex A?", False),
        ("Who must sign the agreement under Annex A?", False),
        ("Must the Agent sign a report on Annex A?", False),
    ],
)
def test_the_attachment_may_be_an_object_or_a_location(text, expected):
    assert signing.signed_attachment(text, text.index("Annex")) is expected


def test_nested_omission_keeps_its_original_span_even_for_an_unknown_document():
    text = "If the Agent reports that Rill fails to sign a lease"
    match = signing.omission(text)
    assert match
    assert text[match.start() : match.end()] == "fails to sign"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sign Annex A and Annex B", True),
        ("execute Schedule 1 or 2", True),
        ("sign the agreement and an annex", True),
        ("sign Annex A and B", True),
        ("sign Annex A or B by 1 May", True),
        ("execute Schedule I, II and III", True),
        ("sign Annex A, Annex B or Annex C", True),
        ("sign Annex A and/or Annex B", True),
        ("sign Annex A, I will pay", False),
        ("sign Annex A, sign Annex B", False),
        ("sign Annex A and a copy of the receipt", False),
        ("sign Annex A, the agreement ends", False),
        ("sign Annex A and execute the contract", True),
        ("fail to sign and return the agreement and the Addendum", True),
        ("sign Annex A and send a copy to Rill", False),
        ("sign Annex A and a report", False),
        ("sign the agreement in Annex B", False),
        ("under Annex A and Annex B, sign the agreement", False),
        ("when Rill has signed Annex A, sign Annex B", False),
    ],
)
def test_distinguish_competing_documents_from_qualifications(text, expected):
    assert signing.several(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sign Schedule II", "schedule:ii"),
        ("sign Schedule III", "schedule:iii"),
        ("sign Annex 2(b)(i)", "annex:2(b)(i)"),
        ("execute Annex 2 (B)", "annex:2(b)"),
        ("sign Schedule 3.1 receipt", None),
    ],
)
def test_keep_the_full_identifier(text, expected):
    assert signing.direct(text) == expected
