# SPDX-License-Identifier: MIT
"""A date with two readings cannot set a single reliable renewal reminder."""

from datetime import date

import pytest

from lexnext import DateValue, extract
from lexnext.extractors.keyfacts.values import EndValue
from lexnext.portfolio.reading import KINDS, read_row
from lexnext.portfolio.schedule import calendar_file, events
from lexnext.review import review
from lexnext.summary import summarize

RENEWS = (
    " This Agreement shall automatically renew for successive one-year terms unless either party"
    " gives written notice of non-renewal at least 30 days before the end of the then-current term."
)
ASK = (
    " The Tenant may renew this Agreement for one year by giving written notice"
    " at least 30 days before the end of the then-current term."
)
DELIVER = " The Seller shall deliver the Goods by June 1, 2032."


@pytest.mark.parametrize("renewal", [RENEWS, ASK])
@pytest.mark.parametrize("locale", ["en", "en-GB"])
def test_readings_change_order_but_neither_can_set_a_reminder(renewal: str, locale: str) -> None:
    text = "This Agreement ends on 04/05/2028." + renewal + DELIVER
    result = extract(text, locale=locale, kinds=KINDS)
    (end,) = result.of_kind("contract.end")
    (notice,) = result.of_kind("contract.renewal_notice")
    dates = [DateValue(2028, 4, 5), DateValue(2028, 5, 4)]
    if locale == "en-GB":
        dates.reverse()
    assert [end.value, *end.alternatives] == [EndValue("date", day) for day in dates]
    assert end.attribute("doubt")
    assert notice.attribute("date_doubt") == end.attribute("doubt")
    assert notice.attribute("last_day") is None
    assert notice.attribute("last_day_to_renew") is None
    assert "so by" not in str(summarize(result))
    row = read_row(result, "contract.txt", day_first=locale == "en-GB")
    assert row.cell("end").state == row.cell("notice").state == "check"
    assert row.cell("end").day is None
    assert "30 days" in row.cell("notice").shown
    assert "5 April 2028" in row.cell("end").shown
    assert "4 May 2028" in row.cell("end").shown
    assert [d.day for d in row.dates] == ["2032-06-01"]
    today = date(2028, 1, 1)
    data = calendar_file(events([row], today), today)
    assert data.count(b"BEGIN:VEVENT") == 1
    assert b"DTSTART;VALUE=DATE:20320601" in data


@pytest.mark.parametrize(
    "lead",
    [
        "This Agreement commences on 04/05/2028 and continues for one year.",
        "The initial term is one year from 04/05/2028.",
        "This Agreement is effective on 04/05/2028. "
        "The initial term is one year from the Effective Date.",
        "This Agreement is made on 04/05/2028. The initial term is one year from the date hereof.",
        'The "Launch Date" means 04/05/2028. The initial term is one year from the Launch Date.',
        "This Agreement is dated 04/05/2028. The initial term is one year.",
    ],
)
def test_ambiguous_start_has_two_dependent_ends(lead: str) -> None:
    result = extract(lead + RENEWS, locale="en", kinds=KINDS)
    (end,) = result.of_kind("contract.end")
    (alternative,) = end.alternatives
    assert isinstance(end.value, EndValue)
    assert isinstance(alternative, EndValue)
    assert end.value.start == DateValue(2028, 4, 5)
    assert end.value.date == DateValue(2029, 4, 4)
    assert alternative.start == DateValue(2028, 5, 4)
    assert alternative.date == DateValue(2029, 5, 3)
    assert "4 April 2029 or 3 May 2029" in str(summarize(result))
    assert not read_row(result, "lease.txt").dates


def test_notice_alone_still_knows_to_check_the_date() -> None:
    text = "Contract expiry date: 04/05/2028." + RENEWS
    result = extract(text, locale="en", kinds={"contract.renewal_notice"})
    (notice,) = result.of_kind("contract.renewal_notice")
    assert notice.attribute("last_day") is None
    warning = str(notice.attribute("date_doubt"))
    assert "2028-04-05" in warning
    assert "2028-05-04" in warning
    (point,) = review(text).of("renewal")
    assert not point.sure
    assert warning in point.why


@pytest.mark.parametrize(
    "text",
    [
        "The offer was dated 04/05/2028. This Agreement ends on April 5, 2028.",
        "This Agreement begins on 04/05/2027 and expires on April 5, 2028.",
        "The report was dated 04/04/2028. This Agreement ends on 04/04/2028.",
    ],
)
def test_an_unrelated_or_symmetric_date_cannot_suppress_a_clear_end(text: str) -> None:
    result = extract(text + RENEWS, locale="en", kinds=KINDS)
    (end,) = result.of_kind("contract.end")
    assert not end.alternatives
    dates = read_row(result, "lease.txt").dates
    assert len(dates) == 2
    assert dates[-1].certain
