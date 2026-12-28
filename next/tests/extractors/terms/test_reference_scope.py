# SPDX-License-Identifier: MIT
"""A cue can govern a list but need not govern the next statement."""

import pytest

from lexnext.extractors.terms import analyze


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (
            "Notwithstanding Clause 1, Levy shall pay the fees set out in Clause 2.",
            ["notwithstanding", "refers_to"],
        ),
        (
            "Subject to Clause 1, a breach of Clause 2 permits cancellation.",
            ["subject_to", "breach_of"],
        ),
        (
            "Notwithstanding Clause 1 and subject to Clause 2, Levy may decline.",
            ["notwithstanding", "subject_to"],
        ),
        (
            "For breach of Clause 1, the Buyer may cancel under Clause 2.",
            ["breach_of", "refers_to"],
        ),
        (
            "Regardless of which party receives payment, as per the attached Schedule 1.",
            ["refers_to"],
        ),
        (
            "Despite Clause 1, the rates are listed in Clause 2 and Clause 3.",
            ["notwithstanding", "refers_to", "refers_to"],
        ),
        (
            "Notwithstanding anything in Clause 1, as defined in Clause 2, fees increase.",
            ["notwithstanding", "defined_in"],
        ),
        (
            "Payment is subject to the conditions as specified in Clause 1.",
            ["subject_to"],
        ),
        (
            "Subject to Clause 1, Clause 2 and Clause 3, Levy shall pay.",
            ["subject_to"] * 3,
        ),
        (
            "Notwithstanding anything that may be contained in Clause 1 or Clause 2.",
            ["notwithstanding"] * 2,
        ),
        (
            "Except as otherwise provided in Clause 1 and Clause 2, Levy shall pay.",
            ["subject_to"] * 2,
        ),
        (
            "Without prejudice to the rights and remedies specified in Clause 1 and Clause 2.",
            ["subject_to"] * 2,
        ),
    ],
)
def test_local_cue_and_shared_list(words, expected):
    result = analyze(
        "1. Levy shall pay.\n\n2. The Buyer shall notify Levy.\n\n3. Levy shall perform.\n\n"
        f"4. {words}\n\nSchedule 1\n\nFees and charges."
    )
    assert [r.relation for r in result.references] == expected
