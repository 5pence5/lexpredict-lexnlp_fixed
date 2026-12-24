# SPDX-License-Identifier: MIT
"""Ways to word a change that were first missed on real amendments, with made-up text."""

from __future__ import annotations

import pytest

from lexnext.graph.amend_apply import consolidate
from lexnext.graph.amend_read import Amendment, Instruction, read_amendment, read_amendments

from .test_amend_apply import facts

FORM = """AMENDMENT NO. 2 TO CREDIT AGREEMENT

This Amendment No. 2 is made as of May 1, 2020 between Alpha LLC and Beta Inc. and amends the \
Credit Agreement dated January 5, 2018 (the "Agreement"). The parties agree as follows:

{}

9. Except as amended, the Agreement remains in full force and effect.
"""


def read(body: str, after: str = "") -> tuple[str, tuple[Instruction, ...]]:
    text = FORM.format(body) + after
    found = read_amendments(text)
    return text, tuple(i for a in found for i in a.instructions)


@pytest.mark.parametrize(
    ("body", "wanted"),
    [
        (
            '1. Section 3 a (iii) of the Agreement shall be revised to read as follows: "a bonus '
            'of $5".',
            [("replace_clause", "3(a)(iii)", None, None, "a bonus of $5")],
        ),
        (
            "1. The following definitions are hereby added in the appropriate alphabetical order "
            "to Section 1.01 (or, to the extent applicable, are hereby amended and restated in "
            "their entirety): “Mill” means the mill in York.\n\n“Oven” means the oven in Hull.",
            [
                ("replace_definition", "1.01", "Mill", None, "“Mill” means the mill in York."),
                ("replace_definition", "1.01", "Oven", None, "“Oven” means the oven in Hull."),
            ],
        ),
        (  # (a) and (b) are the amendment's own list
            "1. Section 1.1 of the Agreement is hereby amended by adding the following "
            "definitions:\n\n(a) “Base Fee” means $5.\n\n(b) “Late Fee” means $6.",
            [
                ("add_definition", "1.1", "Base Fee", None, "“Base Fee” means $5."),
                ("add_definition", "1.1", "Late Fee", None, "“Late Fee” means $6."),
            ],
        ),
        (
            "1. Section 9.1 is amended by adding a new clause (iv) after Section 9.1(b)(iii) as "
            "follows: “(iv) no sale.”",
            [("insert_clause", "9.1(b)(iv)", None, None, "(iv) no sale.")],
        ),
        (
            "1. Clause 5 of the Agreement is hereby amended to change the Maturity Date from "
            "May 1, 2021 to June 1, 2022.",
            [("replace_text", "5", None, "May 1, 2021", "June 1, 2022")],
        ),
        (
            "1. The definition of “Mill” in Section 1.1 is hereby amended and restated as "
            "follows: “Mill” in respect of any Person means its mill.",
            [
                (
                    "replace_definition",
                    "1.1",
                    "Mill",
                    None,
                    "“Mill” in respect of any Person means its mill.",
                )
            ],
        ),
        (
            '1. Section 3.2 is amended by deleting "red" and adding "blue" after the word "dark".',
            [
                ("delete_text", "3.2", None, "red", None),
                ("insert_text", "3.2", None, None, "blue"),
            ],
        ),
    ],
)
def test_wordings(body: str, wanted: list[tuple[str | None, ...]]) -> None:
    text, found = read(body)

    def words(span: tuple[int, int] | None) -> str | None:
        return text[slice(*span)] if span else None

    assert [(i.op, i.target, i.term, words(i.old), words(i.new)) for i in found] == wanted


def test_a_change_in_control_is_no_instruction() -> None:
    _, found = read("1. Section 2 is deleted.\n\n2. Upon a Change in Control the shares vest.")
    assert [i.op for i in found if i.op != "other"] == ["delete_clause"]


@pytest.mark.parametrize(
    ("body", "rule", "target"),
    [
        (
            '1. Section 2 of the Security Agreement is amended by deleting "ten".',
            "other_document",
            "2",
        ),
        (
            "1. The Agreement is hereby amended as set forth in the marked copy attached as "
            "Exhibit A, with deletions struck through.",
            "marked_copy",
            None,
        ),
        ("1. The fees in Section 3.1 are to be adjusted to the season.", "not_read", "3.1"),
        ("1. The volumes in Section 3.1 are to be adjusted.", "not_read", "3.1"),
    ],
)
def test_what_cannot_be_applied_is_reported(body: str, rule: str, target: str | None) -> None:
    _, (found,) = read(body)
    assert (found.op, found.rule, found.target) == ("other", rule, target)


def test_no_change_is_reported_where_none_is_meant() -> None:
    assert read("1. Neither party may adjust the fees in Section 3.1.")[1] == ()


# ------------------------------------------------------------ wording attached later

BASE = facts(
    "base",
    "CREDIT AGREEMENT\n\n1. Loan. The loan is $1.\n\n2. Term. One year.\n\nSchedule 2\n\nMills.\n",
)


def pair(text: str) -> list[tuple[object, Amendment]]:
    return [(facts("a1", text), a) for a in read_amendments(text)]


def test_a_full_copy_in_an_exhibit_becomes_the_contract() -> None:
    text = (
        FORM.format(
            "1. The Agreement is hereby amended and restated in its entirety to read as set forth "
            "in Exhibit A."
        )
        + "\n\nEXHIBIT A\n\nCREDIT AGREEMENT\n\n1. Loan. The loan is $5.\n\n2. Term. Two years.\n"
    )
    result = consolidate(BASE, pair(text))  # type: ignore[arg-type]
    assert not result.problems
    assert "The loan is $5." in result.text
    assert "The loan is $1." not in result.text
    assert "EXHIBIT A" not in result.text


def test_a_schedule_attached_to_the_amendment_is_brought_in() -> None:
    order = "1. Schedule 2 to the Agreement is hereby replaced with Schedule 2 attached hereto."
    wording = "The Borrower owns the mill in York and the mill in Hull. " * 8
    text = FORM.format(order) + f"\n\nSCHEDULE 2\n\n{wording}\n"
    result = consolidate(BASE, pair(text))  # type: ignore[arg-type]
    assert not result.problems
    assert result.text.endswith(f"SCHEDULE 2\n\n{wording.strip()}\n")
    # a page that only names the schedule is not its wording
    result = consolidate(BASE, pair(FORM.format(order) + "\n\nSCHEDULE 2\n\n[See file]\n"))  # type: ignore[arg-type]
    assert [p.code for p in result.problems] == ["wording_elsewhere"]
    assert result.text == BASE.text


def test_find_a_clause_or_a_definition() -> None:
    base = facts(
        "base", '1. Terms\n\n"Fee" means $5.\n\n"Mill" means a mill.\n\n2. Pay\n\n2.1 Pay it.\n'
    )
    result = consolidate(base, [])
    place = result.find("2.1")
    assert place is not None
    assert result.text[slice(*place)].strip() == "2.1 Pay it."
    assert result.find("7") is None


# ----------------------------------------------------------------------------- dates


@pytest.mark.parametrize(
    ("opening", "effective"),
    [
        (
            "This Amendment is entered into as of the 5th day of May, 2020, by and between Alpha "
            "LLC and Beta Inc.",
            "2020-05-05",
        ),
        (
            "This Amendment is made by and between Alpha LLC and Beta Inc., as of May 5, 2020.",
            "2020-05-05",
        ),
        (
            "This Amendment, dated as of May 5, 2020, amends the Credit Agreement dated as of "
            "January 5, 2018.",
            "2020-05-05",
        ),
        (  # the blank was never filled in, and the other date is that of the contract
            "This Amendment to the Credit Agreement dated January 5, 2018 is made as of "
            "__________, 2020.",
            None,
        ),
        (
            "This Amendment to the Credit Agreement dated January 5, 2018 is made as of May 5, "
            "2020 and effective as of June 1, 2020.",
            "2020-06-01",
        ),
        (
            "This Amendment amends the Credit Agreement\ndated January 5, 2018. This Amendment "
            "shall be effective as of July 1, 2020.",
            "2020-07-01",
        ),
    ],
)
def test_the_date_of_the_contract_is_not_that_of_the_amendment(
    opening: str, effective: str | None
) -> None:
    text = (
        f"FIRST AMENDMENT TO CREDIT AGREEMENT\n\n{opening}\n\nThe parties agree:\n\n"
        "1. Section 2 of the Agreement is deleted.\n"
    )
    assert read_amendment(text).effective_date == effective
