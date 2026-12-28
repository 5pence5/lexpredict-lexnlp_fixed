"""Repeated numbers are drafting faults, but titles can identify the intended clause."""

from __future__ import annotations

import pytest

from lexnext import Document
from lexnext.extractors.terms import analyze
from lexnext.extractors.terms.references import resolve_label
from lexnext.structure import outline

CLAUSES = """1. Scope. This Agreement applies.

{number}. Payment Terms. Buyer pays the price.
(a) Deposit. Pay £500 before signing.
(b) Balance. Pay the remainder on delivery.

{number}. Delivery Terms. Seller delivers the goods.
(a) Packaging. Protect the goods.
(b) Transport. Send them by rail.
"""


@pytest.mark.parametrize("number", ["2", "Section 2"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize(
    ("suffix", "names", "targets"),
    [
        ("", ["Payment Terms", "Delivery Terms"], ["Payment Terms", "Delivery Terms"]),
        ("(b)", ["Payment Terms", "Delivery Terms"], ["Balance", "Transport"]),
        ("(b)", ["Balance", "Transport"], ["Balance", "Transport"]),
    ],
)
def test_each_citation_has_its_own_title(number, order, suffix, names, targets):
    refs = [f"Section 2{suffix} ({names[i]})" for i in order]
    text = CLAUSES.format(number=number) + f"\n3. Other. See {refs[0]} and {refs[1]}."
    result = analyze(text)
    assert len(result.references) == 2
    for ref, i in zip(result.references, order, strict=True):
        assert ref.status == "resolved"
        (target,) = ref.targets
        clause = result.get(target)
        assert clause.full == f"2{suffix}"
        assert text[slice(*clause.heading)] == targets[i]
    numbered = [b for b in outline(Document(text)).blocks if b.label and b.label.full == "2"]
    assert len(numbered) == 2
    assert any(f.kind == "duplicate_number" for f in result.findings)


def test_a_title_in_a_schedule_uses_the_number_inside_that_schedule():
    text = (
        "1. Work. See paragraph 2 (Payment Terms) of Schedule 1 and "
        "paragraph 2 (Delivery Terms) of Schedule 1.\n\n"
        "2. Payment Terms. There are no other payments.\n\n"
        "SCHEDULE 1\n\n" + CLAUSES.format(number="2")
    )
    result = analyze(text)
    paragraphs = [r for r in result.references if r.keyword == "paragraph"]
    assert len(paragraphs) == 2
    for ref in paragraphs:
        (target,) = ref.targets
        clause = result.get(target)
        assert result.get(clause.parent).full == "Schedule 1"
        assert text[slice(*clause.heading)] == text[slice(*ref.title)]


def test_an_untitled_citation_does_not_inherit_the_previous_title():
    text = CLAUSES.format(number="2") + "\n3. Other. See Section 2 (Payment Terms) and Section 2."
    result = analyze(text)
    explicit, bare = result.references
    assert explicit.confidence > bare.confidence
    assert bare.title is None
    assert bare.status == "ambiguous"
    assert bare.targets == ()
    assert resolve_label("Section 2", result.clauses, at=bare.start) is None


def test_a_unique_item_can_identify_its_parent_even_without_a_title():
    text = CLAUSES.format(number="2") + "(c) Returns. Pay for the return.\n\n3. See Section 2(c)."
    result = analyze(text)
    (ref,) = result.references
    assert ref.status == "resolved"
    (target,) = ref.targets
    assert text[result.get(target).start :].startswith("(c) Returns.")


def test_a_self_reference_still_has_context():
    base = CLAUSES.replace("Buyer pays the price.", "The rest of this Section 2 applies.")
    result = analyze(base.format(number="2"))
    (ref,) = result.references
    assert ref.status == "resolved"
    assert ref.targets == (ref.clause,)


def test_a_short_clause_can_still_be_the_one_the_drafter_meant():
    text = (
        "1. Scope. This Agreement applies.\n\n"
        "2. Payment Terms. Pay £50.\n\n"
        "2. Delivery. "
        + "The Seller shall supply all goods on time. " * 8
        + "\n\n3. Other. See Section 2 and Section 2 (Insurance Terms)."
    )
    result = analyze(text)
    assert [r.status for r in result.references] == ["ambiguous", "ambiguous"]
    assert not any(r.targets for r in result.references)


def test_a_schedule_that_consistently_names_itself_is_not_missing():
    text = "1. Terms. This Schedule 5.1 applies.\n2. Pay. Follow this Schedule 5.1."

    def missing(words):
        return [f.subject for f in analyze(words).findings if f.kind == "missing_attachment"]

    assert not missing(text)
    assert missing(text.replace("Follow this", "Follow")) == ["Schedule 5.1"]
    assert missing(text + "\n3. Help. Follow this Schedule 6.2.") == [
        "Schedule 5.1",
        "Schedule 6.2",
    ]


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("Sections 2(a) to 5", [("partial", ["2"]), ("resolved", ["5"])]),
        ("Sections 2 to 5(a)", [("resolved", ["2"]), ("partial", ["5"])]),
        ("Sections 2 to 5", [("resolved", ["2"]), ("resolved", ["3", "4", "5"])]),
        (
            "Sections 1 to 3 to 5",
            [("resolved", ["1"]), ("resolved", ["2", "3"]), ("resolved", ["4", "5"])],
        ),
    ],
)
def test_a_range_needs_two_resolved_endpoints(words, expected):
    body = "\n".join(f"{i}. Work. Deliver the goods." for i in range(1, 6))
    result = analyze(f"{body}\n6. Other. See {words}.")
    assert [
        (r.status, [result.get(t).full for t in r.targets]) for r in result.references
    ] == expected
