# SPDX-License-Identifier: MIT
"""Clauses that the outline does not have, and parts of a clause named by their place."""

from __future__ import annotations

import dataclasses

import pytest

from lexnext.graph.amend_apply import Consolidated, consolidate
from lexnext.graph.amend_find import in_contents, numbered, part
from lexnext.graph.amend_read import read_amendment
from lexnext.graph.facts import Clause, Facts, Term

LEASE = """LEASE

1. Rent. The Tenant shall pay (a) the Basic Rent, (b) the Insurance Rent and (c) all taxes; \
provided that no tax on income is due.

2. Repair. The Tenant shall keep the roof dry. It shall paint the door. It shall sweep the yard.

3. Notices.

A notice under this Lease goes by post to the address in the first part of this Lease.

Notices by fax are void.

4. General. The Landlord may enter at noon.
"""
HEAD = "AMENDMENT\n\nThis Amendment is made on 3 March 2021 and amends the Lease.\n\n"


def lease(text: str = LEASE, terms: tuple[Term, ...] = ()) -> Facts:
    """The lease with an outline that knows its four main clauses only."""
    starts = [text.index(f"\n{n}. ") + 1 for n in range(1, 5)]
    ends = [*(s - 2 for s in starts[1:]), len(text) - 1]
    clauses = tuple(
        Clause(id=f"c{n}", start=a, end=b, label=str(n), heading="", parent=None)
        for n, (a, b) in enumerate(zip(starts, ends, strict=True), 1)
    )
    return Facts(doc="base", text=text, clauses=clauses, terms=terms)


def run(body: str, base: Facts | None = None) -> Consolidated:
    text = HEAD + body + "\n"
    pair = Facts(doc="a1", text=text, clauses=()), read_amendment(text)
    return consolidate(base or lease(), [pair], None)


@pytest.mark.parametrize(
    ("body", "gone", "there"),
    [
        (
            'Section 1(b) is replaced with the following: "(b) the Service Rent and".',
            "Insurance Rent",
            "(a) the Basic Rent, (b) the Service Rent and (c) all taxes",
        ),
        ("The proviso in Section 1 is deleted.", "tax on income", "(c) all taxes"),
        (
            "The second sentence of Section 2 is deleted.",
            "paint the door",
            "keep the roof dry. It shall sweep",
        ),
        (
            "The last two sentences of Section 2 are deleted.",
            "sweep the yard",
            "2. Repair. The Tenant shall keep the roof dry.\n\n3.",
        ),
        (
            'The second paragraph of Section 3 is replaced with "Notices by fax are valid."',
            "void",
            "first part of this Lease.\n\nNotices by fax are valid.",
        ),
    ],
)
def test_parts_of_a_clause(body: str, gone: str, there: str) -> None:
    result = run(body)
    assert not result.problems, result.problems
    assert gone not in result.text
    assert there in result.text


@pytest.mark.parametrize(
    "body",
    [
        "The last sentence of Section 4 is deleted.",  # it has only one
        "The proviso in Section 2 is deleted.",
        "The fifth sentence of Section 2 is deleted.",
        'Section 1(d) is replaced with the following: "(d) nothing."',
        "The table in Section 2 is deleted.",
    ],
)
def test_a_part_that_is_not_there_is_refused(body: str) -> None:
    result = run(body)
    assert result.text == LEASE
    assert result.problems


def test_items_are_found_by_their_neighbours() -> None:
    text = "pay (a) rent, (b) taxes under clause (a) above and (c) fees. Then it ends."
    span = part(text, 0, len(text), "b")
    assert span is not None
    assert text[slice(*span)] == "(b) taxes under clause (a) above and"
    last = part(text, 0, len(text), "c")
    assert last is not None
    assert text[slice(*last)] == "(c) fees."
    assert part(text, 0, len(text), "d") is None


def test_an_item_that_is_there_twice_is_not_chosen() -> None:
    text = "(a) one, (b) two; and further (a) three, (b) four."
    assert part(text, 0, len(text), "b") is None


def test_a_number_at_the_start_of_a_line() -> None:
    text = "7.9 First thing.\n7.10 Second thing.\nMore of it.\n7.11 Third thing.\n8. Last.\n"
    span = numbered(text, "7.10")
    assert span is not None
    assert text[slice(*span)] == "7.10 Second thing.\nMore of it."
    assert numbered(text, "7.12") is None
    assert numbered(text + text, "7.10") is None


def test_lines_of_a_contents_page() -> None:
    contents = "".join(f"{n}. Heading {n} ........ {n + 3}\n" for n in range(1, 9))
    text = contents + "\n1. Heading 1. " + "The Tenant pays the rent on the first day. " * 3
    start = text.index("2. Heading")
    assert in_contents(text, start, text.index("3. Heading"))
    body = text.rindex("1. Heading")
    assert not in_contents(text, body, len(text))


def test_a_clause_with_parts_that_would_nearly_vanish_is_refused() -> None:
    text = LEASE.replace("It shall paint the door.", "It shall paint the door each year. " * 120)
    base = lease(text)
    at = text.index("It shall sweep")
    piece = Clause(id="p", start=at, end=base.clauses[1].end, label="2(a)", heading="", parent="c2")
    base = dataclasses.replace(base, clauses=(*base.clauses[:2], piece, *base.clauses[2:]))
    result = run('Section 2 is replaced with the following: "2. Repair. The roof only."', base)
    assert result.text == text
    assert "much shorter" in result.problems[0].reason


def _definitions() -> Facts:
    text = LEASE.replace(
        "The Landlord may enter at noon.",
        '"Rent Day" means the first Monday of each month. It is never a holiday.',
    )
    base = lease(text)
    start = text.index('"Rent Day"')
    return dataclasses.replace(
        base, terms=(Term(id="t", start=start, end=len(text) - 1, term="Rent Day"),)
    )


def test_last_sentence_of_a_definition() -> None:
    result = run(
        'The definition of "Rent Day" is hereby amended by deleting the last sentence of said '
        "definition in its entirety and inserting in lieu thereof the following new sentence: "
        '"It may be a holiday."',
        _definitions(),
    )
    assert not result.problems, result.problems
    assert '"Rent Day" means the first Monday of each month. It may be a holiday.' in result.text


def test_an_unquoted_definition_does_not_delete_the_clause() -> None:
    result = run("Section 4 is amended by deleting the definition of Rent Week.", _definitions())
    assert "Rent Day" in result.text
    assert "4. General." in result.text


@pytest.mark.parametrize(
    ("body", "there"),
    [
        (
            'Section 4 is amended by striking "noon" where it appears and substituting "dawn".',
            "may enter at dawn.",
        ),
        (
            'Section 1 is amended to change "all taxes" to "all rates".',
            "and (c) all rates; provided",
        ),
        (
            'Section 4 is amended by adding ", but not on Sunday" at the end.',
            "may enter at noon, but not on Sunday.",
        ),
    ],
)
def test_words_that_change(body: str, there: str) -> None:
    result = run(body)
    assert not result.problems, result.problems
    assert there in result.text


CREDIT = LEASE.replace("LEASE\n", "CREDIT AGREEMENT\n", 1)


def filed(title: str, body: str, contract: str = CREDIT) -> Consolidated:
    text = f"{title}\n\nThis paper is made on 3 March 2021 between A and B.\n\n{body}\n"
    pair = Facts(doc="a1", text=text, clauses=()), read_amendment(text)
    return consolidate(lease(contract), [pair], None)


def test_an_amendment_to_another_agreement_changes_nothing() -> None:
    result = filed("FIRST AMENDMENT TO SECURITY AGREEMENT", "Section 4 is deleted.")
    assert result.text == CREDIT
    (problem,) = result.problems
    assert problem.code == "other_document"
    assert "Security Agreement" in problem.reason
    assert "Credit Agreement" in problem.reason


@pytest.mark.parametrize(
    "title",
    [
        "FIRST AMENDMENT TO CREDIT AGREEMENT",
        "FIRST AMENDMENT TO SECOND AMENDED AND RESTATED CREDIT AGREEMENT",
        "SECOND AMENDMENT TO AGREEMENT",
        "SECOND AMENDMENT TO SECURITY AGREEMENT AND CREDIT AGREEMENT",
        "SECOND AMENDMENT",
    ],
)
def test_a_title_that_may_be_this_agreement_is_no_reason_to_refuse(title: str) -> None:
    result = filed(title, "Section 4 is deleted.")
    assert not result.problems, result.problems
    assert "may enter" not in result.text


def test_another_agreement_does_not_replace_this_one() -> None:
    body = "This Agreement is amended and restated in its entirety as follows.\n\n" + CREDIT[20:]
    result = filed("AMENDED AND RESTATED GUARANTEE AND COLLATERAL AGREEMENT", body)
    assert result.text == CREDIT
    assert result.problems
