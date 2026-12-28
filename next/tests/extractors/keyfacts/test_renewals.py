# SPDX-License-Identifier: MIT
"""Invented examples distinguishing consent to renew, stopping a renewal and notice."""

import pytest

from lexnext import extract
from lexnext.extractors.keyfacts import RenewalValue


@pytest.mark.parametrize(
    ("text", "how"),
    [
        ("This Agreement shall be renewed only by mutual written agreement.", "agreed"),
        ("This Agreement shall renew only if both parties have agreed in writing.", "agreed"),
        ("This Lease shall not be renewed without the written consent of both parties.", "agreed"),
        ("This Agreement will not renew unless both parties agree.", "agreed"),
        ("This Agreement shall not renew automatically but the Tenant may renew it.", "optional"),
        ("The Term will be renewed at the sole option of the Buyer.", "optional"),
        ("The Term shall renew at the Buyer's discretion.", "optional"),
        ("This License will never be renewed.", "none"),
        ("Neither party may renew this Agreement.", "none"),
        ("This Agreement cannot be renewed.", "none"),
        ("The Tenant has no option to renew this Lease.", "none"),
        (
            "This Mutual Non-Disclosure Agreement will automatically renew for one year.",
            "automatic",
        ),
        ("This Agreement shall renew unless the parties agree otherwise.", "automatic"),
        ("Unless both parties agree otherwise, this Agreement will renew.", "automatic"),
        ("This Agreement renews unless either party gives notice of non-renewal.", "automatic"),
        (
            "This Lease will renew unless either party gives notice that it will not renew.",
            "automatic",
        ),
        (
            "The Buyer has no right to end this Agreement, which shall renew for another year.",
            "automatic",
        ),
    ],
)
def test_what_makes_the_renewal_happen(text: str, how: str) -> None:
    (fact,) = extract(text, locale="en", kinds={"contract.renewal"})
    assert isinstance(fact.value, RenewalValue)
    assert fact.value.how == how
    assert fact.text == text[fact.start : fact.end]


def test_the_words_after_unless_are_about_stopping_the_renewal() -> None:
    text = (
        "This Lease shall renew for one additional year unless each party gives notice "
        "at least thirty days before expiration that it will not renew."
    )
    result = extract(text, locale="en", kinds={"contract.renewal", "contract.renewal_notice"})
    (renewal,) = result.of_kind("contract.renewal")
    assert isinstance(renewal.value, RenewalValue)
    assert renewal.value.how == "automatic"
    assert renewal.value.length is not None
    assert renewal.value.length.unit == "year"
    assert not renewal.value.repeats
    (notice,) = result.of_kind("contract.renewal_notice")
    assert text[notice.parts[0].start : notice.parts[0].end] == "thirty days"


def test_a_notification_is_not_a_statement_that_the_contract_never_renews() -> None:
    text = (
        "The Landlord may terminate at the end of the initial term or any successive term "
        "by giving notice that the term of this Lease is not renewed."
    )
    assert not list(extract(text, locale="en", kinds={"contract.renewal"}))
