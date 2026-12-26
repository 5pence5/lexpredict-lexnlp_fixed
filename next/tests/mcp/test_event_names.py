"""A match can still need a time or have conflicting dates."""

from __future__ import annotations

from importlib import import_module

import pytest

from lexnext.mcp import Folders, RefusedError, Toolbox


@pytest.fixture
def report(tmp_path):
    tools = Toolbox(Folders([tmp_path]), locale="en")

    def run(text, **options):
        file = tmp_path / "times.txt"
        file.write_text(text, encoding="utf-8")
        return tools.work_out_deadlines(file.name, **options)

    return run


@pytest.mark.parametrize("other", [" CLOSING  ", "the Closing"])
def test_matches_use_the_resolved_name(report, other):
    text = "Pay within 3 days after the Closing."
    given = {"closing": "2026-03-01", other: "2026-03-01"}
    answer = report(text, events=given)
    assert "events_not_matched" not in answer
    assert answer["items"][0]["date"] == "2026-03-04"
    given[other] = "2026-03-21"
    conflict = report(text, events=given)
    assert "events_not_matched" not in conflict
    assert "date" not in conflict["items"][0]
    assert conflict["items"][0]["missing_code"] == "conflict"


def test_an_hourly_limit_still_needs_the_time(report):
    text = "Pay within 3 hours after Closing."
    day = report(text, events={"closing": "2026-03-01"})
    assert "events_not_matched" not in day
    assert day["dates_needed"] == ["Closing"]
    assert day["items"][0]["missing_code"] == "event_time"
    hour = report(text, events={"closing": "2026-03-01T22:10:00-04:00"})
    assert hour["items"][0]["date"] == "2026-03-02T01:10:00-04:00"


def test_the_choice_is_part_of_the_request_and_the_match(report):
    trigger = "receipt of notice or Closing, whichever is later"
    text = f"Pay within 3 days after {trigger}."
    first = trigger.replace("later", "earlier")
    given = {first: "2026-03-01", "Closing": "2026-03-14"}
    answer = report(text, events=given)
    assert answer["events_not_matched"] == list(given)
    assert answer["dates_needed"] == [trigger]
    assert answer["items"][0]["missing_code"] == "choice"
    second = report(text, events=given | {trigger.replace("later", "last"): "2026-05-15"})
    assert second["events_not_matched"] == list(given)
    assert "dates_needed" not in second
    assert second["items"][0]["date"] == "2026-05-18"


def test_a_match_is_more_than_a_shared_word(report):
    partial = report("Pay within 3 days after Stage 105 Closing.", events={"closing": "2026-03-01"})
    assert partial["events_not_matched"] == ["closing"]
    assert partial["dates_needed"] == ["Stage 105 Closing"]
    extra = report(
        "Pay within 3 days after the termination of this Agreement for any reason.",
        events={"termination of this Agreement": "2026-03-01"},
    )
    assert "events_not_matched" not in extra
    assert extra["items"][0]["date"] == "2026-03-04"
    assert extra["items"][0]["check"]


def test_dates_and_instants_in_one_window_refer_to_local_days(report):
    text = "Report within 10 days after the end of each month."
    answer = report(text, window_start="2026-05-10", window_end="2026-05-10T23:00:00-07:00")
    assert [item["date"] for item in answer["items"]] == ["2026-05-10"]
    with pytest.raises(RefusedError, match="window_end"):
        report(text, window_start="2026-05-11T00:01:00+08:00", window_end="2026-05-10")


def test_match_events_once_across_all_pages(report, monkeypatch):
    module = import_module("lexnext.extractors.deadlines.timeline")
    original = module.scan
    calls = []

    def scan(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "scan", scan)
    stages = [f"Stage {i} Closing" for i in range(101, 147)]
    text = "\n".join(f"File within 2 days after {event}." for event in stages)
    given = dict.fromkeys([*stages, "Closing", "Offer", "Sale", "Award"], "2026-04-30")
    part = report(text, events=given, offset=40, limit=3)
    assert part["total"] == len(stages)
    assert part["next_offset"] == 43
    assert part["events_not_matched"] == ["Closing", "Offer", "Sale", "Award"]
    assert len(calls) == 1
