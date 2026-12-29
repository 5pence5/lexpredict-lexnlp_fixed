# SPDX-License-Identifier: MIT
# ruff: noqa: E501  # one invented sentence a line
"""Rights to look, lists that open with "shall:", and facts about something else.

Every sentence is invented.
"""

import pytest

from lexnext import extract

CONTRACT = """SERVICES AGREEMENT
This Agreement is made on 4 May 2026 between Alder Ltd and Birch Ltd.
1. The parties shall work together on the Project.
2. {}
3. Notices shall be in writing."""


def _values(sentence: str, kind: str) -> list[dict[str, object]]:
    found = extract(CONTRACT.format(sentence), locale="en", kinds={kind})
    return [x["value"] for x in found.to_dict()["extractions"]]


@pytest.mark.parametrize(
    ("sentence", "covers"),
    [
        ("Alder may enter the stables at any reasonable time to examine their condition.", ["premises"]),
        ("The Lender is entitled to visit the glasshouses to see how the crop is grown.", ["premises"]),
        ("The inspectors shall have access to all parts of the quarry.", ["premises"]),
        ("Birch shall enable Alder's representatives to examine such ledgers.", ["records"]),
        ("Birch shall deliver its fuel records to Alder upon request.", ["records"]),
        ("Birch will open its sales ledgers to Alder twice in each calendar year.", ["records"]),
        ("Alder may audit the records of tickets sold at the Premises.", ["records"]),
        ("Alder may examine Birch's books on ten days' notice at the offices of Birch.", ["records"]),
        ("Birch shall allow inspections of each kitchen facility by Alder.", ["premises"]),
        ("Spot checks by Alder may take place without warning.", []),
        ("Birch shall facilitate any lawful audits by Alder or its auditors.", []),
    ],
)  # fmt: skip
def test_who_may_look_and_at_what(sentence: str, covers: list[str]) -> None:
    [value] = _values(sentence, "contract.audit")
    assert value.get("covers", []) == covers


@pytest.mark.parametrize(
    ("kind", "sentence"),
    [
        ("contract.audit", "Nothing in this Agreement gives Alder a right to inspect the books of Birch."),
        ("contract.audit", "Each year the parties shall review the price in the light of the records of the Exchange."),
        ("contract.audit", "The meter shall be readily accessible for inspection and upkeep."),
        ("contract.audit", "Birch shall inspect the crane before each use and record the result."),
        ("contract.audit", "Members shall have access to their own booking records on the website."),
        ("contract.audit", "If Birch does not object in time, it gives up any right to an audit review."),
        ("contract.insurance", "Irrespective of any insurance that it may carry, Alder shall not be liable for damage to boats."),
        ("contract.insurance", "If a claim is false, the Insurer may cancel this insurance policy at once."),
        ("contract.assignment", "A member may appoint a proxy, who may delegate its right to represent the member."),
        ("contract.change_of_control", "Birch shall keep a register of noteholders with all later transfers and changes of ownership."),
        ("contract.change_of_control", "A later change in ownership of the yacht does not affect the berth fee in any way."),
        ("contract.exclusivity", "The Clinic shall not sell patient data to any third party."),
        ("contract.exclusivity", "Once the cancellation takes effect, Birch may not sell the beer to any third party."),
        ("contract.non_compete", "Neither carrier shall abuse its market power so as to drive a competitor from a route."),
        ("contract.law", "“Applicable Law” means all statutes having the force of law in Kenya."),
        ("contract.law", "The Company shall be formed in accordance with the laws of Kenya."),
        ("liability.exclusion", "Nothing in this Agreement excludes liability for indirect loss caused by fraud."),
        ("liability.exclusion", "Birch shall not be released from liability for loss of profit."),
        ("contract.end", "The Catering Contract shall remain in force for 18 months."),
        ("contract.renewal", "The opening hours may be extended by agreement of the parties."),
        ("contract.renewal", "Birch shall buy renewable energy for the plant each year."),
    ],
)  # fmt: skip
def test_what_speaks_of_something_else(kind: str, sentence: str) -> None:
    assert _values(sentence, kind) == []


@pytest.mark.parametrize(
    ("kind", "sentence", "expected"),
    [
        ("contract.assignment", "This Agreement may be assigned by Alder, but not unless Birch has agreed to it in writing.", {"rule": "consent"}),
        ("contract.assignment", "Alder and Birch shall not assign this Agreement without each other's written consent.", {"rule": "consent", "scope": "both"}),
        ("contract.change_of_control", "Birch shall not allow a share sale resulting in a change of control without the approval of Alder.", {"effect": "transfer"}),
        ("contract.change_of_control", "Upon a change of control Birch shall prepay the loan in full together with interest.", {"effect": "payment"}),
        ("contract.change_of_control", "Birch shall promptly tell Alder of a change of control of Birch or its parent.", {"effect": "notice"}),
        ("contract.insurance", "Birch shall keep the barn insured against fire and storm for its full value.", {"scope": "one"}),
        ("contract.insurance", "Both Alder and Birch shall maintain public liability insurance during the term.", {"scope": "both", "covers": ["general_liability"]}),
        ("contract.insurance", "Birch shall maintain public liability insurance, but need not carry professional liability insurance.", {"covers": ["general_liability"]}),
        ("liability.exclusion", "Neither Alder nor Birch shall be liable for loss of direct or indirect profits.", {"scope": "both"}),
        ("contract.renewal", "The parties agree that this Agreement shall automatically renew for one year at a time.", {"how": "automatic"}),
    ],
)  # fmt: skip
def test_what_a_sentence_says(kind: str, sentence: str, expected: dict[str, object]) -> None:
    [value] = _values(sentence, kind)
    assert {k: value.get(k) for k in expected} == expected


def test_items_are_read_with_the_words_that_open_the_list() -> None:
    items = (
        "Birch shall:\n(a) keep the barn dry;\n"
        "(b) let Alder inspect the books of account;\n(c) sweep the yard."
    )
    assert [v["covers"] for v in _values(items, "contract.audit")] == [["records"]]
    alone = (
        "Alder may, on ten days' notice:\n(a) visit the barn;\n(b) inspect the books of account."
    )
    assert ["records"] in [v.get("covers") for v in _values(alone, "contract.audit")]


def test_a_list_of_defaults_gives_no_right_to_look() -> None:
    items = (
        "Each of the following events is a default by Birch and Alder may end this Agreement:\n"
        "(a) Birch fails to pay;\n(b) an audit of the books shows a shortfall."
    )
    assert _values(items, "contract.audit") == []


@pytest.mark.parametrize(
    ("top", "title"),
    [
        ("MEMORANDUM OF UNDERSTANDING\nbetween Alder and Birch", "MEMORANDUM OF UNDERSTANDING"),
        ("5 INTERIM RENEWAL CONTRACT AMONG ALDER,\n6 BIRCH AND CEDAR", "INTERIM RENEWAL CONTRACT"),
    ],
)
def test_titles(top: str, title: str) -> None:
    counted = "\n".join(f"{n} words of the page" for n in range(7, 25))
    found = extract(f"{top}\n{counted}\n", locale="en", kinds={"contract.title"})
    assert [x.text for x in found] == [title]


def test_a_clause_heading_is_no_title() -> None:
    text = "SECTION 2.04 SUSPENSION OF THE AGREEMENT\nAlder may stop the works.\n"
    assert not list(extract(text, locale="en", kinds={"contract.title"}))


@pytest.mark.parametrize(
    ("top", "title"),
    [
        ("1. The Agreement 1.1 This Agency Agreement (hereafter referred to as 'this Agreement') sets out how Alder and Birch work together.", "Agency Agreement"),
        ("IN RESPECT OF THE NORTHERN FERRY CONTRACT ENTERED INTO DATED 3 MAY 2020\n\nREMEDIAL AGREEMENT PURSUANT TO PARAGRAPH 5 OF CHAPTER 9.4\n\nBETWEEN\n(1) ALDER\n(2) BIRCH", "REMEDIAL AGREEMENT"),
        ("Memorandum of Agreement Among the Harbour Services\nAdministration, the Department of Boats and the City of Alder\n\nThe pier is old.", "Memorandum of Agreement"),
        ("Agreement Between Alder and Birch Regarding a Fishing Fund\nThe Parties wish to fish.", "Agreement Between Alder and Birch Regarding a Fishing Fund"),
        ("NORTHERN SAFETY CONSORTIUM TITLE COOPERATIVE RESEARCH AND DEVELOPMENT AGREEMENT\n\nArticle 1. Introduction", "COOPERATIVE RESEARCH AND DEVELOPMENT AGREEMENT"),
    ],
)  # fmt: skip
def test_a_title_is_whole_and_about_this_paper(top: str, title: str) -> None:
    found = extract(f"{top}\n", locale="en", kinds={"contract.title"})
    assert [x.text for x in found] == [title]
