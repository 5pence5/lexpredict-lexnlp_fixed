# SPDX-License-Identifier: MIT
"""Ways of citing a clause that the rules used to miss, in invented agreements."""

from __future__ import annotations

import pytest

from lexnext.extractors.terms.analysis import analyze


def cited(text: str) -> list[tuple[str, str, list[str]]]:
    """The words of each reference, its status, and the full numbers of what it points at."""
    found = analyze(text)
    full = {c.id: c.full for c in found.clauses}
    return [
        (text[r.start : r.end], r.status, [full[t] for t in r.targets]) for r in found.references
    ]


OLD_STYLE = (
    "1.—(1.) The State shall plant pines under sub-clause (2.) of this clause.\n"
    "(2.) The State shall report each year.\n"
    "2.—(1.) The State shall repay the loan.\n"
    "(2.) Interest runs until the loan is paid under the last preceding sub-clause.\n"
    "(3.) Nothing in the last preceding clause limits this clause.\n"
)


def test_numbers_with_a_full_stop_in_the_brackets() -> None:
    found = cited(OLD_STYLE)
    assert ("(2.)", "resolved", ["1(2)"]) in found
    assert ("last preceding sub-clause"[5:], "resolved", ["2(1)"]) in found
    assert ("preceding clause", "resolved", ["1"]) in found


def test_articles_named_by_an_ordinal() -> None:
    text = (
        "Article First\n\nThe Shipper sends oil as the third article says.\n\n"
        "Article Second\n\nThe Carrier is paid under Article 3d.\n\n"
        "Article Third\n\nThe next article does not apply. This article does.\n\n"
        "Article Fourth\n\nThe first day of May is the end.\n"
    )
    assert cited(text) == [
        ("third article", "resolved", ["Article Third"]),
        ("3d", "resolved", ["Article Third"]),
        ("next article", "resolved", ["Article Fourth"]),
        ("article", "resolved", ["Article Third"]),
    ]


def test_heads_that_are_words_or_lone_numerals() -> None:
    words = (
        "First.—The Shipper sends oil.\n\nSecond.—The Carrier carries oil.\n\n"
        "Third.—The price is in the second paragraph.\n"
    )
    assert cited(words) == [("second paragraph", "resolved", ["Article Second"])]
    lone = (
        "I\n\nThe Company broke a rule.\n\nII\n\nThe Office found out.\n\n"
        "III\n\nThe Company pays:\n\n1. a fine;\n\n2. the costs in Section II.\n"
    )
    assert cited(lone) == [("II", "resolved", ["Article II"])]


def test_a_list_in_a_section_does_not_take_the_next_title() -> None:
    text = (
        "1. Purpose\n\nThe Data are for research.\n\n"
        "2. Duties\n\nThe Recipient must:\n\n"
        "1. Not share the Data with anyone else at all.\n\n"
        "2. Tell the Provider of any loss within two days.\n\n"
        "3. Licence and fees\n\nThe Provider grants a licence.\n\n"
        "4. End\n\nSections 2 and 3 survive the end.\n"
    )
    found = analyze(text)
    top = {c.id: c for c in found.clauses if c.parent is None}
    assert [c.full for c in top.values()] == ["1", "2", "3", "4"]
    assert [r.targets[0] in top for r in found.references] == [True, True]


def test_this_clause_and_that_clause() -> None:
    text = (
        "1. Rent\n\n1.1 The Tenant pays rent on the first of May.\n\n"
        "2. Repairs\n\n2.1 The Tenant repairs the roof under this clause.\n\n"
        "2.2 Clause 1 sets the rent. The Tenant pays interest under that clause.\n\n"
        "2.3 The Landlord may enforce this provision.\n"
    )
    assert [(w, t) for w, _, t in cited(text)] == [
        ("clause", ["2"]),
        ("1", ["1"]),
        ("clause", ["1"]),
        ("provision", ["2.3"]),
    ]


@pytest.mark.parametrize("link", ["of", "and", ",", "in"])
def test_this_provision_beside_another_reference(link: str) -> None:
    text = f"1. Rent. Section 2 {link} this provision {link} Section 2 applies.\n\n2. End. Now.\n"
    assert ("provision", "resolved", ["1"]) in cited(text)


def test_all_the_schedules() -> None:
    text = (
        "1. Whole agreement. This Agreement, including the Schedules, is complete.\n\n"
        "Schedule 1\n\nThe Goods\n\nTen pumps. They are blue.\n\n"
        "Schedule 2\n\nThe Price\n\nOne pound for each pump.\n"
    )
    assert cited(text)[0] == ("Schedules", "resolved", ["Schedule 1", "Schedule 2"])


def test_a_short_schedule_at_the_end_is_kept() -> None:
    text = (
        "1. Material. The Provider sends the material in Schedule 1.\n\n"
        "2. Use. The Recipient uses it for research only, and gives it to no one else.\n\n"
        "Schedule 1\n\nMaterial\n\nSchedule 2\n\nPrice\n"
    )
    assert cited(text)[0] == ("1", "resolved", ["Schedule 1"])


@pytest.mark.parametrize(
    "text",
    [
        "1. Pay. The rate rises by 25 basis points (a) each year.\n",
        "1. Pay. The first section of the road is long.\n",
        "1. Pay. The date in the first paragraph hereof applies.\n",
        "1. Pay. The date in the first paragraph of this Agreement applies.\n",
        "1. Pay. The party scores 3 points 5 times.\n",
    ],
)
def test_ordinary_words(text: str) -> None:
    assert cited(text) == []


def test_an_amendment_cites_the_contract_it_changes() -> None:
    edits = "".join(f"({m}) by deleting “{w}”;\n" for m, w in zip("abcde", "vwxyz", strict=True))
    text = f"1. The parties agree the changes below.\n\n2. Clause 1 is amended —\n{edits}"
    assert ("1", "external", []) in cited(text)


def test_paragraphs_numbered_17a_and_17b() -> None:
    text = (
        "17. Ending the post\n\n17a. You may leave under paragraph 17b, unless (i) you agree, or "
        "(ii) paragraph 18a applies.\n\n17b. Your post ends when:\n\ni. the term ends; or\n\n"
        "ii. the Mayor leaves:\n\na. in May; or\n\nb. in June.\n\n"
        "18. Pay\n\n18a. You are paid each month under paragraph 17c.\n"
    )
    found = cited(text)
    assert ("17b", "resolved", ["17b"]) in found
    assert ("18a", "resolved", ["18a"]) in found
    assert not any(targets for words, _, targets in found if words == "17c")


def test_clause_4b_is_no_item_further_down() -> None:
    text = "4. Work\n\n(i) The Mason:\n\n(a) cuts; and\n\n(b) lays.\n\n5. Clause 4b applies.\n"
    assert not any(targets for words, _, targets in cited(text) if words == "4b")


def test_at_this_point() -> None:
    assert cited("1. Data. If the data are not in use at this point, we delete them.\n") == []


def test_clause_12_follows_11_and_not_11e() -> None:
    text = "10. Leave\n\nYou may take ten days of leave each year.\n\n11. Pensions\n\n"
    text += "".join(f"11{x}. You may join the pension plan in year {x}.\n\n" for x in "abcde")
    text += (
        "12. Maternity, paternity, adoption, shared parental and parental bereavement leave, and "
        "leave for carers\n\nThe rules are on our site.\n\n13. Place of work\n\nYou work here.\n"
    )
    clauses = analyze(text).clauses
    by_id = {c.id: c for c in clauses}
    inside = {c.full: by_id[c.parent].full for c in clauses if c.parent}
    assert inside == {f"11{x}": "11" for x in "abcde"}
    assert [c.full for c in clauses if not c.parent] == ["10", "11", "12", "13"]


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("1. The Club follows paragraphs 2.4 and 3.6 of the Guidelines.\n", ["2.4", "3.6"]),
        ("1. The Club meets the Rowing Standards (§§ 3.2, 4.1).\n", ["3.2", "4.1"]),
        (
            "1. The General Conditions apply, with these changes:\n(a) Section 3.08 is deleted;\n"
            "(b) Section 9.02 is changed.\n\n2. Section 7.09 applies.\n",
            ["3.08", "9.02"],
        ),
    ],
)
def test_numbers_of_other_documents(text: str, words: list[str]) -> None:
    assert [w for w, status, _ in cited(text) if status == "external"] == words


@pytest.mark.parametrize(
    "text",
    [
        "1. The Club builds Part C.2 of the Project.\n",
        "CONTENTS\nSECTION 9: Consultation Plans 51\nSECTION 10: General Matters 52\n1. Talks.\n",
        "Clause (4) - Records\nThe Club keeps records.\nClause (5) - Reports\nIt sends reports.\n",
    ],
)
def test_projects_contents_and_headings(text: str) -> None:
    assert cited(text) == []


def test_part_b_of_a_schedule_with_lettered_headings() -> None:
    text = (
        "1. The Club follows Part B of the Schedule.\n\nSCHEDULE\n\nA. Goods\n1. Goods are new.\n"
        "2. Prices are fixed.\n\nB. Works\n1. Works are bought by tender.\n"
    )
    assert ("B", "resolved") in [(w, s) for w, s, _ in cited(text)]


def test_sections_a_to_j_that_each_restart_at_one() -> None:
    names = [
        "Duties",
        "Term",
        "Fees",
        "Reports",
        "Records",
        "Cover",
        "Notices",
        "Taxes",
        "General",
        "Signing",
    ]
    text = "Agency\n\n" + "".join(
        f"{letter}. {name.upper()}\n\n1. The Agent works.\n\n2. The Agent reports.\n\n"
        for letter, name in zip("ABCDEFGHIJ", names, strict=True)
    )
    clauses = analyze(text).clauses
    assert [c.full for c in clauses if c.parent is None and c.full[0] == "("] == [
        f"({letter})" for letter in "ABCDEFGHIJ"
    ]
    eighth = next(c for c in clauses if c.full == "(H)")
    last = next(c for c in clauses if c.full == "2" and c.start > eighth.start)
    assert text[last.end :].strip().startswith("I. GENERAL")


def test_roman_list_under_section_h() -> None:
    letters = "".join(f"{c}. PART {c}\n\n1. The Agent works.\n\n" for c in "ABCDEFG")
    text = f"{letters}H. TAXES\n\n1. The Agent pays:\n\nI. FIRST\n\nII. SECOND\n\nIII. THIRD\n"
    assert "(I)" not in {c.full for c in analyze(text).clauses if c.parent is None}
