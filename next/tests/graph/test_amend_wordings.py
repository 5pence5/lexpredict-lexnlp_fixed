# SPDX-License-Identifier: MIT
"""Ways to word a change that were first missed on real amendments, with made-up text."""

from __future__ import annotations

import dataclasses
import re

import pytest

from lexnext.graph.amend_apply import consolidate
from lexnext.graph.amend_read import Amendment, Instruction, read_amendment, read_amendments
from lexnext.graph.facts import Facts, Term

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


CLAUSE = "The Borrower shall keep the mill in York in good repair at all times. " * 4
LONG = f"CREDIT AGREEMENT\n\n1. Mill. {CLAUSE}\n\n2. Term. One year.\n\nSchedule 2\n\nMills.\n"


def test_a_page_that_says_see_attached_never_replaces_the_contract() -> None:
    base = facts("base", LONG)
    text = (
        FORM.format(
            "1. The Agreement is hereby amended and restated in its entirety to read as "
            "set forth in Annex I."
        )
        + "\n\nAnnex I\n\n[See Attached]\n\nAnnex I to Second Amendment to Credit Agreement\n"
    )
    result = consolidate(base, pair(text))  # type: ignore[arg-type]
    assert result.text == base.text
    assert [p.code for p in result.problems] == ["wording_elsewhere"]


def test_attachments_that_are_left_out_stay() -> None:
    base = facts("base", LONG)
    order = (
        "1. The Agreement (excluding the Schedules and Exhibits thereto) is hereby amended and "
        "restated in its entirety to read as set forth in Annex A."
    )
    copy = LONG.partition("Schedule 2")[0].replace("One year", "Two years")
    result = consolidate(base, pair(FORM.format(order) + f"\n\nANNEX A\n\n{copy}"))  # type: ignore[arg-type]
    assert not result.problems
    assert "Two years." in result.text
    assert "One year." not in result.text
    assert result.text.endswith("Schedule 2\n\nMills.\n")
    # the same order without a schedule to keep is left to a person
    bare = facts("base", LONG.partition("Schedule 2")[0])
    result = consolidate(bare, pair(FORM.format(order) + f"\n\nANNEX A\n\n{copy}"))  # type: ignore[arg-type]
    assert result.text == bare.text
    assert [p.code for p in result.problems] == ["place_unclear"]


RESTATE = (
    "1. The Credit Agreement is hereby amended and restated in its entirety to read as set forth "
    "in Exhibit A."
)


def test_a_copy_of_one_contract_does_not_replace_another() -> None:
    copy = LONG.partition("Schedule 2")[0]
    text = FORM.format(RESTATE) + f"\n\nEXHIBIT A\n\n{copy}"
    facility = LONG.replace(
        "CREDIT AGREEMENT", "FACILITY LETTER\n\nReference is made to the Credit Agreement."
    )
    result = consolidate(facts("base", facility), pair(text))  # type: ignore[arg-type]
    assert result.text == facility
    assert "Credit Agreement" in result.problems[0].reason


def test_an_attached_contract_keeps_its_own_schedules_and_ends_at_the_next_exhibit() -> None:
    text = (
        FORM.format(f"{RESTATE}\n\n2. Exhibit B to the Agreement is replaced by Exhibit B hereto.")
        + f"\n\nEXHIBIT A\n\n{LONG}\n\nEXHIBIT B\n\n{'The form of notice is this. ' * 12}\n"
    )
    result = consolidate(facts("base", LONG), pair(text))  # type: ignore[arg-type]
    assert result.text.strip().endswith("Schedule 2\n\nMills.")


def test_a_contract_restated_long_ago_is_not_restated_again() -> None:
    text = (
        "SECOND AMENDMENT (2012-2) TO THE\n\nPENSION PLAN OF ALPHA\n"
        "AS AMENDED AND RESTATED EFFECTIVE JANUARY 1, 2011\n\n"
        "Pursuant to Section 12.1 of the Plan, the Plan is amended as follows:\n\n"
        "1. Section 2 is deleted.\n"
    )
    assert "restate_agreement" not in [i.op for a in read_amendments(text) for i in a.instructions]


def test_the_amendments_own_number_is_not_the_clause() -> None:
    _, (found,) = read(
        'Section 2.1 Section 5.4 of the Agreement is hereby amended by replacing "A" with "B".'
    )
    assert (found.op, found.target) == ("replace_text", "5.4")


TERMS = "\n\n".join(
    f"“{x}” means the {x.lower()}." for x in ("Bank", "Fee", "Loans", "Mill", "Rent")
)


@pytest.mark.parametrize(
    ("order", "wanted"),
    [
        (
            "adding in alphabetical order: “Oven” means an oven.",
            "mill.\n\n“Oven” means an oven.\n\n“Rent",
        ),
        (
            "restating the definition of “Fee” as follows: “Fee” means $5.",
            "bank.\n\n“Fee” means $5.\n\n“Loans",
        ),
    ],
)
def test_a_definition_is_placed_without_the_number_of_its_clause(order: str, wanted: str) -> None:
    base = facts("base", f"CREDIT AGREEMENT\n\nDefined terms\n\n{TERMS}\n\n2. Pay\n\nPay it.\n")
    text = FORM.format(f"1. Section 1.01 of the Agreement is hereby amended by {order}")
    result = consolidate(with_terms(base), pair(text))  # type: ignore[arg-type]
    assert not result.problems
    assert wanted in result.text
    assert "no clause 1.01" in " ".join(result.changes[0].notes)


def with_terms(base: Facts) -> Facts:
    found = re.finditer(r"“(\w+)” means [^\n]*", base.text)
    terms = (Term(id=f"t{n}", start=m.start(), end=m.end(), term=m[1]) for n, m in enumerate(found))
    return dataclasses.replace(base, terms=tuple(terms))


def test_a_term_defined_in_the_plural_is_found_by_its_singular() -> None:
    base = with_terms(facts("base", f"CREDIT AGREEMENT\n\n1. Terms\n\n{TERMS}\n"))
    body = (
        "1. The definition of “Loan” in Section 1 is amended by replacing “the loans” with “all”."
    )
    result = consolidate(base, pair(FORM.format(body)))  # type: ignore[arg-type]
    assert "“Loans” means all." in result.text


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
