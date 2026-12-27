# SPDX-License-Identifier: MIT
"""Give assistants the exact matched rows even beyond a shortened amount quotation."""

import pytest

from lexnext.mcp import Folders, Toolbox


@pytest.mark.parametrize(
    ("first", "last", "filters"),
    [
        ("on acceptance of the deliverables", "by 3 May 2030", {"due_by": "2030-05-03"}),
        ("within 30 days of approval", "within 7 days of signing", {"within": "7 days"}),
    ],
)
def test_the_matching_row_can_follow_the_display_limit(tmp_path, first, last, filters):
    text = "The Buyer shall pay the Seller as follows: "
    text += "".join(f"\u00a3{i} {first}; " for i in range(101, 111))
    text += f"and \u00a3900 {last}."
    (tmp_path / "contract.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    (m,) = tools.find_duties("contract.txt", **filters)["items"]
    assert len(m["amounts"][0]) <= 300
    assert last not in m["amounts"][0]
    (row,) = m["matched_instalments"]
    assert row["quote"] == text[slice(*row["at"])] == f"\u00a3900 {last}"
    ((start, end),) = m["shortened_amounts"]
    assert tools.read_clause("contract.txt", start=start, end=end)["text"] == text
    (all_rows,) = tools.find_duties("contract.txt")["items"]
    assert "matched_instalments" not in all_rows


def test_a_short_schedule_still_gives_all_the_context(tmp_path):
    text = "The Buyer shall pay: $100 by 3 May 2030; $200 by 8 May 2030."
    (tmp_path / "contract.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    (m,) = tools.find_duties("contract.txt", due_by="2030-05-06")["items"]
    assert "shortened_amounts" not in m
    assert m["amounts"] == [text]
    assert [row["quote"] for row in m["matched_instalments"]] == ["$100 by 3 May 2030"]


def test_ambiguous_fee_list_is_returned_for_review_with_positions(tmp_path):
    text = "The Buyer shall pay the following fees: Setup: £100; Optional support: £20 per month."
    (tmp_path / "contract.txt").write_text(text, encoding="utf-8")
    tools = Toolbox(Folders([tmp_path]), locale="en")
    (m,) = tools.find_duties("contract.txt")["items"]
    assert "amounts" not in m
    assert "may_follow" not in m
    review = m["price_review"]
    assert review["quote"] == text[slice(*review["at"])] == text[text.index("pay") :]
    assert "Check the fee list" in " ".join(m["notes"])
