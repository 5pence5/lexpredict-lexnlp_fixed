# SPDX-License-Identifier: MIT
"""A lost stop after a citation can join a duty to a separate consequence."""

import pytest

from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.tokens import blocks, tokenize


@pytest.mark.parametrize(
    "reference",
    ["in Exhibit B", "under Section 3.2", "in Appendix C", "in accordance with Schedule IV"],
)
@pytest.mark.parametrize("gap", [" ", "\n"])
def test_a_warning_after_a_reference_has_its_own_time(reference: str, gap: str) -> None:
    action = f"provide the records {reference}"
    duty = f"The Buyer must {action}"
    effect = "Failure to submit the records in a timely manner may result in suspension"
    text = f"{duty}{gap}{effect}."
    result = extract(text)
    (report,) = result.norms
    assert report.action.text == action
    assert report.span.text == text[report.span.start : report.span.end] == duty
    assert not report.timing
    (warning,) = result.consequences
    assert warning.cue.text == "may result"
    assert warning.span.text == text[warning.span.start : warning.span.end] == effect


def test_the_duty_keeps_its_own_earlier_deadline() -> None:
    text = (
        "The Buyer shall file the report by May 2, 2027 as set forth in Schedule 1 "
        "Failure to file within 15 days will constitute a breach."
    )
    result = extract(text)
    (duty,) = result.norms
    assert [part.text for part in duty.timing] == ["by May 2, 2027"]
    (breach,) = result.consequences
    assert breach.effect.text == "Failure to file within 15 days will constitute a breach"


def test_may_in_a_date_does_not_end_the_cause() -> None:
    text = (
        "The Seller shall file the report under Section 2 "
        "Failure to file by May 3, 2027 may result in suspension."
    )
    (warning,) = extract(text).consequences
    assert warning.effect.text == "Failure to file by May 3, 2027 may result in suspension"


def test_a_right_after_the_reference_keeps_the_failure_as_its_subject() -> None:
    text = (
        "The Seller must provide the report under Section 4 "
        "Failure to file within 15 days shall entitle the Buyer to terminate."
    )
    report, right = extract(text).norms
    assert report.action.text == "provide the report under Section 4"
    assert not report.timing
    assert right.kind == "right"
    assert right.subject
    assert right.subject.text == "Failure to file within 15 days"
    assert right.bearer
    assert right.bearer.text == "the Buyer"


@pytest.mark.parametrize(
    "text",
    [
        "The notice shall identify the Failure to act under Clause 4.",
        "The notice shall identify the Supplier's Failure to make payment.",
        "The notice shall state that a Section 3 Failure to pay may result in termination.",
        "Orla shall explain why the heading in Section 3 Failure to Pay may result in confusion.",
        'Orla shall include the words in Article 5 "Failure to pay may result in termination".',
        "The Seller shall explain why a Critical KPI Failure to occur may result in penalties.",
        "The agency shall report all cases of Section 2 Failure to act which the Buyer may review.",
        "The Seller shall pay as in Annex A Failure to",
    ],
)
def test_titles_and_mentions_stay_in_the_sentence(text: str) -> None:
    tokens = tokenize(text, rules=True)
    assert blocks(tokens, rules=True) == [(0, len(tokens))]


def test_the_model_keeps_its_existing_windows() -> None:
    text = "Orla shall pay as in Annex A Failure to pay may result in termination."
    tokens = tokenize(text)
    assert blocks(tokens) == [(0, len(tokens))]
    assert len(blocks(tokens, rules=True)) == 2
