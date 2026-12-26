# SPDX-License-Identifier: MIT
"""Use days for the recurrence window and preserve the precision of each event."""

import pytest

from lexnext.mcp import Folders, RefusedError, Toolbox


@pytest.mark.parametrize(
    ("start", "end", "problem"),
    [
        ("2027-06-30", "2027-07-31T24:10", "window_end"),
        ("2027-06-31T00:00Z", "2027-07-31", "window_start"),
        ("2027-06-30T23:45", "2027-06-29T22:40+01:00", "window_end"),
        ("2027-06-30T00:10+12:00", "2027-06-29T23:30-11:00", "window_end"),
        ("2027-06-30", "2027-06-31", "window_end"),
        (None, None, "window_start"),
    ],
)
def test_refuse_invalid_bounds_before_opening_any_file(tmp_path, start, end, problem):
    tools = Toolbox(Folders([tmp_path]), locale="en")
    with pytest.raises(RefusedError, match=problem):
        tools.work_out_deadlines("terms.txt", window_start=start, window_end=end)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2027-06-03", "2027-06-03T22:00-09:00"),
        ("2027-06-03T00:00Z", "2027-06-03"),
        ("2027-06-03T00:00", "2027-06-03T00:00+01:00"),
        ("2027-06-03T23:00", "2027-06-03T01:00"),
        ("2027-06-03T00:15+14:00", "2027-06-03T23:30-11:00"),
    ],
)
def test_window_includes_each_endpoints_local_date(tmp_path, start, end):
    text = "Report within 3 days after the end of each calendar month."
    (tmp_path / "terms.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    report = tools.work_out_deadlines("terms.txt", window_start=start, window_end=end)
    assert [e["date"] for e in report["items"]] == ["2027-06-03"]


@pytest.mark.parametrize("event", [None, "2027-06-31", "2027-06-30T25:00", "2027-06-30T"])
def test_invalid_event_times_do_not_echo_contract_text(tmp_path, event):
    tools = Toolbox(Folders([tmp_path]), locale="en")
    with pytest.raises(RefusedError, match="events") as problem:
        tools.work_out_deadlines("terms.txt", {"private text": event})
    assert "private text" not in str(problem.value)


@pytest.mark.parametrize(
    ("event", "due"),
    [
        ("2027-06-30T23:15", "2027-07-01T04:15:00"),
        ("2027-06-30T23:15:00Z", "2027-07-01T04:15:00+00:00"),
        ("2027-06-30T23:15:32.25-05:30", "2027-07-01T04:15:32.250000-05:30"),
    ],
)
def test_hourly_and_repeating_deadlines_can_share_one_request(tmp_path, event, due):
    text = (
        "The Seller shall report within 3 days after the end of each calendar month. "
        "The Buyer shall pay within 5 hours after receipt of the invoice."
    )
    (tmp_path / "terms.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    answer = tools.work_out_deadlines(
        "terms.txt",
        {"receipt of the invoice": event},
        window_start="2027-07-03",
        window_end="2027-07-03",
    )
    repeat, hourly = answer["items"]
    assert repeat["date"] == "2027-07-03"
    assert hourly["date"] == due
    assert "dates_needed" not in answer
    for row in answer["items"]:
        assert row["quote"] == text[slice(*row["at"])]


def test_a_date_alone_does_not_mean_midnight(tmp_path):
    text = "The Buyer shall pay within 5 hours after receipt of the invoice."
    (tmp_path / "terms.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    answer = tools.work_out_deadlines("terms.txt", {"receipt of the invoice": "2027-06-30"})
    (row,) = answer["items"]
    assert "date" not in row
    assert "datetime" in row["no_date"]
    assert answer["dates_needed"] == ["receipt of the invoice"]
