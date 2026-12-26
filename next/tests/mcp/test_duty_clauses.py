# SPDX-License-Identifier: MIT
import pytest

from lexnext.mcp import Folders, RefusedError, Toolbox


@pytest.fixture
def duties(tmp_path):
    text = """1. Scope
The Supplier shall test the services.

2. Charges
The Supplier shall issue the invoice.

2. Delivery
The Supplier shall send the goods.

3. Notices
The Supplier shall sign the receipt.

Schedule 1
Services

1. Repairs
The Supplier shall repair the goods.

2. Delivery
The Supplier shall send the parts.
"""
    (tmp_path / "duties.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")

    def search(clause):
        answer = tools.find_duties("duties.txt", clause=clause)
        for row in answer["items"]:
            assert row["quote"] == text[slice(*row["at"])]
        return [(row["clause"], row["quote"].split()[-1]) for row in answer["items"]]

    return search


def test_repeated_numbers_in_schedules(duties):
    assert duties("1") == [("1", "services")]
    assert duties("Schedule 1, section 1") == [("Schedule 1, 1", "goods")]
    assert duties("Schedule 1") == [("Schedule 1, 1", "goods"), ("Schedule 1, 2", "parts")]


def test_matching_by_heading_keeps_all_and_only_those_places(duties):
    assert duties("charges") == [("2", "invoice")]
    assert duties("Delivery") == [("2", "goods"), ("Schedule 1, 2", "parts")]
    assert duties("section 2") == [("2", "invoice"), ("2", "goods")]


@pytest.mark.parametrize(
    "within",
    ["-5 days", "5 to 10 days", "5 days or 7 days", "over 5 days", "five (15) days", "5 days ago"],
)
def test_an_invalid_time_is_not_searched_for_a_number(tmp_path, within):
    tools = Toolbox(Folders([tmp_path]), locale="en")
    with pytest.raises(RefusedError, match="within"):
        tools.find_duties("duties.txt", within=within)


def test_time_units_are_the_same_in_the_contract_and_the_question(tmp_path):
    text = "The Supplier shall respond within 30 minutes of receiving the notice."
    (tmp_path / "duties.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")
    for within in ["within 30 minutes", "0.5 hours", "up to 1800 seconds", "thirty (30) minutes"]:
        assert tools.find_duties("duties.txt", within=within)["total"] == 1
    assert tools.find_duties("duties.txt", within="29 minutes")["total"] == 0


def test_an_answer_keeps_disagreement_between_words_and_digits(tmp_path):
    text = (
        "1. The Buyer shall pay within ten (30) days of receiving the invoice.\n"
        "2. The Buyer shall sign the receipt within five (5) days of delivery."
    )
    (tmp_path / "fees.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")
    answer = tools.find_duties("fees.txt", within="30 days")
    first, second = answer["items"]
    assert "words give 10" in first["notes"][0]
    assert "digits give 30" in first["notes"][0]
    assert "notes" not in second
    assert tools.find_duties("fees.txt", within="10 days")["items"] == [second]


def test_find_duties_distinguishes_actions_in_the_same_sentence(tmp_path):
    text = "The Buyer agrees to pay the rent and to insure the Goods."
    (tmp_path / "terms.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    for topic, action in [("rent", "pay the rent"), ("insure", "insure the Goods")]:
        (row,) = tools.find_duties("terms.txt", about=topic)["items"]
        assert row["quote"] == text[slice(*row["at"])]
        matched = row["matched_action"]
        assert matched["quote"] == text[slice(*matched["at"])] == action
        assert action in row["quote"]
