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


@pytest.mark.parametrize("failed", ["fails", "has failed", "refuses", "has neglected"])
@pytest.mark.parametrize(
    "pause",
    [
        "within 10 days,",
        "within the period specified by the Seller,",
        "within the period specified by the Seller",
        "within 10 days",
        "by May 1, 2027,",
        "after written notice,",
        "despite repeated requests,",
    ],
)
def test_the_inserted_limit_is_part_of_the_failure(failed: str, pause: str) -> None:
    condition = f"if the Buyer {failed}, {pause} to provide the records"
    text = f"The Seller may recover the grant within 15 days {condition}."
    (right,) = extract(text).norms
    assert right.span.text == text[:-1]
    assert [p.text for p in right.conditions] == [condition]
    assert [p.text for p in right.timing] == ["within 15 days"]
    for p in (*right.conditions, *right.timing, right.action, right.span):
        assert p.text == text[p.start : p.end]


def test_a_cure_period_and_a_separate_termination_limit() -> None:
    failure = "If the Buyer fails, within 10 days, to supply the invoice"
    (right,) = extract(f"{failure}, the Seller may terminate within 90 days.").norms
    assert [p.text for p in right.conditions] == [failure]
    assert [p.text for p in right.timing] == ["within 90 days"]
    assert right.action.text == "terminate"


def test_a_repayment_exception_keeps_its_negative_and_its_own_time() -> None:
    exception = "unless the Buyer has not failed, within a week, to make payment"
    (right,) = extract(f"The grant may be recovered {exception}.").norms
    assert [p.text for p in right.exceptions] == [exception]
    assert not right.timing


def test_an_inserted_period_does_not_extend_into_a_new_actor() -> None:
    cause = "if the Seller has failed, within 12 days, to comply"
    first, second = extract(f"The Buyer must act {cause} and the Agent must issue a notice.").norms
    assert [p.text for p in first.conditions] == [cause]
    assert second.action.text == "issue a notice"
    assert not first.timing


@pytest.mark.parametrize(
    "clause",
    [
        "If the Buyer fails, within 30 days the Seller must pay the Bank.",
        "If the Buyer fails, within 30 days, the Seller must pay the Bank.",
        "If the Buyer fails, the Seller must pay the Bank within 30 days.",
    ],
)
def test_an_independent_time_stays_with_the_action(clause: str) -> None:
    (duty,) = extract(clause).norms
    assert [p.text for p in duty.conditions] == ["If the Buyer fails"]
    assert [p.text for p in duty.timing] == ["within 30 days"]


def test_a_flattened_list_does_not_promote_an_applicants_deadline() -> None:
    text = (
        "The grant may be recovered on demand, where: access has been denied "
        "the Customer has failed, within the period specified by the Seller "
        "to supply information requested by the Seller the application has been withdrawn."
    )
    (right,) = extract(text).norms
    assert "to supply information requested by the Seller" in right.span.text
    assert all("the period" not in p.text for p in right.timing)
