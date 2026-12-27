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


@pytest.mark.parametrize(
    "due_by",
    [
        "2027-02-29",
        "30/06/2027",
        "2027-06",
        "2027-6-3",
        "20270630",
        "2027-W26-3",
        "2027-06-30T00:00",
        " ",
        20270630,
        None,
    ],
)
def test_an_invalid_cutoff_is_refused_before_opening_the_file(tmp_path, due_by):
    tools = Toolbox(Folders([tmp_path]), locale="en")
    with pytest.raises(RefusedError, match=r"due_by.*YYYY-MM-DD"):
        tools.find_duties("duties.txt", due_by=due_by)


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_fixed_deadlines_keep_their_quotes_and_payment_schedules(tmp_path, newline):
    text = """1. The Supplier shall deliver the goods before July 1, 2027.
2. The Supplier shall issue a receipt on July 1, 2027.
3. The Buyer shall pay on June 15 and July 15, 2027.
4. The Buyer shall pay within 15 days of June 15, 2027.
5. The Buyer shall pay on June 30, 2027.
"""
    # Offsets refer to the exact text on disk, including both characters of CRLF.
    text = text.replace("\n", newline)
    (tmp_path / "duties.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")
    cutoff = "2027-06-30"
    assert tools.find_duties("duties.txt")["total"] == 5
    matches = tools.find_duties("duties.txt", due_by=cutoff)["items"]
    assert [m["clause"] for m in matches] == ["1", "3", "5"]
    for row in matches:
        assert row["quote"] == text[slice(*row["at"])]
    payment = matches[1]
    assert payment["time_limits"] == ["on June 15", "July 15, 2027"]
    assert "2027-06-15" in " ".join(payment["notes"])
    assert "2027-07-15" not in " ".join(payment["notes"])
    assert tools.find_duties("duties.txt", due_by=cutoff, about="pay")["items"] == matches[1:]
    earlier = tools.find_duties("duties.txt", due_by="2027-06-29")
    assert earlier["items"] == [payment]
    assert tools.find_duties("duties.txt", due_by=cutoff, within="15 days")["total"] == 0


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


def test_time_from_a_condition_has_its_own_quote_and_cannot_satisfy_a_cutoff(tmp_path):
    text = (
        "1. Fees\r\nIf the notice arrives by June 21, 2027, "
        "the Buyer shall pay the fee by 31 July 2027."
    )
    (tmp_path / "terms.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")
    assert tools.find_duties("terms.txt", due_by="2027-06-21")["total"] == 0
    (match,) = tools.find_duties("terms.txt", due_by="2027-07-31")["items"]
    assert match["time_limits"] == ["by 31 July 2027"]
    (item,) = match["condition_times"]
    assert item["kind"] == "if"
    assert item["time"]["quote"] == "by June 21, 2027"
    for part in ("context", "time"):
        assert item[part]["quote"] == text[slice(*item[part]["at"])]


def test_quoted_confirmation_is_context_only_for_a_deadline_search(tmp_path):
    text = (
        "1. Copies\r\nThe files must be deleted within six days "
        "and the Buyer must confirm in writing that this has been done."
    )
    (tmp_path / "files.txt").write_bytes(text.encode())
    tools = Toolbox(Folders([tmp_path]), locale="en")
    (row,) = tools.find_duties("files.txt", within="6 days")["items"]
    (extra,) = row["related"]
    assert extra["quote"] == text[slice(*extra["at"])]
    assert extra["quote"] == "the Buyer must confirm in writing that this has been done"
    assert "may not apply" in row["notes"][-1]
    assert tools.find_duties("files.txt", within="5 days")["total"] == 0
