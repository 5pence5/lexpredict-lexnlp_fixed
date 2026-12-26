"""Repeated numbers are drafting faults, but titles can identify the intended clause."""

from __future__ import annotations

import pytest

from lexnext import Document
from lexnext.extractors.terms import analyze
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
    explicit, bare = analyze(text).references
    assert explicit.confidence > bare.confidence
    assert bare.title is None
