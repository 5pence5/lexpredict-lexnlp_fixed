"""The contract's own date, picked by a language model. The models here are scripts."""

from __future__ import annotations

import re

import pytest

from lexnext import DateValue
from lexnext.ai import Destination, ModelError, Reply, Request, SendingNotAllowedError
from lexnext.extractors.deadlines.ai_date import date_request, read_contract_date
from tests.ai.fakes import Fake

TEXT = (
    "SERVICE AGREEMENT (Form 12, edition of 1 March 2019)\n\n"
    "This Agreement is made on 4 May 2021 between Acme Ltd and Beta Ltd. It replaces the "
    "agreement of 7 June 2018 and takes effect on 1 July 2021."
)


def pick(words: str, role: str = "made") -> object:
    """Answer with the number of the line that marks these words."""

    def script(request: Request) -> dict[str, object]:
        [number] = re.findall(rf"^\[(\d+)\] .*>>{re.escape(words)}<<", request.document, re.M)
        return {"date": int(number), "role": role}

    return script


def test_returns_the_picked_date_from_the_text():
    found = read_contract_date(TEXT, model=Fake(pick("4 May 2021")))
    assert found is not None
    assert TEXT[found.start : found.end] == "4 May 2021"
    assert found.value == DateValue(2021, 5, 4)
    assert found.role == "made"


def test_says_when_the_date_is_only_a_start():
    found = read_contract_date(TEXT, model=Fake(pick("1 July 2021", "starts")))
    assert found is not None
    assert found.role == "starts"


@pytest.mark.parametrize("said", [{"date": 0, "role": "none"}, {"date": 2, "role": "none"}])
def test_none_when_the_model_picks_none(said: dict[str, object]):
    assert read_contract_date(TEXT, model=Fake(said)) is None


def test_a_text_without_dates_never_reaches_the_model():
    model = Fake({"date": 1, "role": "made"})
    assert read_contract_date("This Agreement is made on the date below.", model=model) is None
    assert model.requests == []
    assert date_request("No date here.") is None


def test_a_date_on_the_last_page_keeps_its_place():
    filler = "The Supplier shall provide the Services. " * 400
    text = f"This Agreement is between A and B.\n\n{filler}\n\nSigned on 9 August 2022."
    found = read_contract_date(text, model=Fake(pick("9 August 2022")))
    assert found is not None
    assert text[found.start : found.end] == "9 August 2022"


def test_a_long_list_keeps_the_dates_at_both_ends():
    head = "".join(f"On 1 March {year} a letter was sent. " for year in range(1900, 1960))
    text = f"{head}{'Nothing here. ' * 600}Signed on 9 August 2022."
    request = date_request(text)
    assert request is not None
    assert ">>1 March 1900<<" in request.document
    assert ">>9 August 2022<<" in request.document
    assert len(request.schema["properties"]["date"]["enum"]) == 25


def test_day_first_is_the_callers():
    text = "This Agreement is dated 03/04/2026."
    model = Fake({"date": 1, "role": "made"})
    american = read_contract_date(text, model=model)
    british = read_contract_date(text, model=model, day_first=True)
    assert american is not None
    assert british is not None
    assert american.value == DateValue(2026, 3, 4)
    assert british.value == DateValue(2026, 4, 3)


@pytest.mark.parametrize(
    "said",
    [
        "not JSON",
        "[1]",
        {"role": "made"},
        {"date": 99, "role": "made"},
        {"date": -1, "role": "made"},
        {"date": True, "role": "made"},
        {"date": "1", "role": "made"},
        Reply('{"date": 1, "role": "made"}', "fake-1", finish="length"),
    ],
)
def test_a_bad_reply_is_an_error(said: object):
    with pytest.raises(ModelError):
        read_contract_date(TEXT, model=Fake(said))


def test_another_machine_must_be_named():
    model = Fake({"date": 1, "role": "made"}, destination=Destination("ai.example", False))
    with pytest.raises(SendingNotAllowedError):
        read_contract_date(TEXT, model=model)
    assert model.requests == []
