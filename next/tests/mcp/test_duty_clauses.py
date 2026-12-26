# SPDX-License-Identifier: MIT
import pytest

from lexnext.mcp import Folders, Toolbox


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
