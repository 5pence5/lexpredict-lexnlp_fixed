"""What the terms extractor reads from contracts. All of the text is invented."""

import doctest

import pytest

from lexnext import Annotation, Block, Document, Label, extract
from lexnext.extractors import terms
from lexnext.extractors.terms import Analysis, analyze, resolve_label

SUPPLY = """SUPPLY AGREEMENT

This Supply Agreement (this "Agreement") is made between Alder Limited (the "Supplier") and
Birch Limited (the "Customer", and together with the Supplier, the "Parties").

1. DEFINITIONS

1.1 In this Agreement:

"Goods" means the goods listed in Schedule 1.

"Price" has the meaning given in Section 3.1.

"Rebate" means a refund of part of the Price.

2. SUPPLY

2.1 The Supplier shall deliver the Goods:

(a) on time;

(b) in the packaging described in Schedule 2; and

(c) subject to Section 4.2(b), at its own cost.

3. PAYMENT

3.1 The Customer shall pay the amount set out in Schedule 1 (the "Price").

3.2 If the Customer breaches Section 3.1, the Supplier may act under Section 9.4.

4. TERMINATION

4.1 Either Party may end this Agreement by giving a Termination Notice.

4.2 A Termination Notice takes effect:

(a) at once, if Section 3.2 (Supply) applies; or

(b) after 30 days, in every other case. The Termination Notice must be in writing.

SCHEDULE 1

GOODS AND PRICE

1. Ten chairs.
2. Two tables, as described in paragraph 1.
"""


@pytest.fixture(scope="module")
def supply() -> Analysis:
    return analyze(SUPPLY)


def defined(text: str) -> list[str]:
    return [d.term for d in analyze(text).definitions]


def links(text: str) -> list[tuple[str, str, list[str]]]:
    a = analyze(text)
    full = {c.id: c.full for c in a.clauses}
    return [(r.label, r.status, [full[t] for t in r.targets]) for r in a.references]


def test_docstring_example() -> None:
    assert doctest.testmod(terms).failed == 0
    assert doctest.testmod(terms).attempted > 0


# Clauses


def test_outline(supply: Analysis) -> None:
    main = [c.full for c in supply.clauses if c.start < SUPPLY.index("SCHEDULE 1\n")]
    assert main == [
        *("1", "1.1", "2", "2.1", "2.1(a)", "2.1(b)", "2.1(c)"),
        *("3", "3.1", "3.2", "4", "4.1", "4.2", "4.2(a)", "4.2(b)"),
    ]
    assert [c.full for c in supply.clauses[len(main) :]] == ["Schedule 1", "1", "2"]


def test_a_clause_covers_its_sub_clauses(supply: Analysis) -> None:
    by_id = {c.id: c for c in supply.clauses}
    for c in supply.clauses:
        if c.parent:
            assert by_id[c.parent].start <= c.start
            assert c.end <= by_id[c.parent].end
    supply_clause = next(c for c in supply.clauses if c.full == "2")
    assert supply_clause.heading is not None
    assert SUPPLY[slice(*supply_clause.heading)] == "SUPPLY"


def test_a_contract_on_one_line() -> None:
    text = (
        "1. Grant. The Owner grants a licence for 3 years. 2. Fees. 2.1 The User pays: (a) a fee "
        "of 5. dollars; and (b) tax. 2.2 See Section 2.1(b). 3. Law. English law applies."
    )
    clauses = [c.full for c in analyze(text).clauses]
    assert clauses == ["1", "2", "2.1", "2.1(a)", "2.1(b)", "2.2", "3"]
    assert ("2.1(b)", "resolved", ["2.1(b)"]) in links(text)


def test_lettered_items_in_the_middle_of_a_line() -> None:
    text = (
        "4. SERVICES. The parties agree:   A. The Agent shall act.   B. The Agent shall report."
        "   5. FEES. As stated in paragraph 4(b).\n"
    )
    assert ("4(b)", "resolved", ["4(B)"]) in links(text)


def test_the_letter_i_after_h_is_not_a_roman_numeral() -> None:
    items = "".join(f"\n\n({c}) Title. Some rule applies here." for c in "abcdefgh")
    text = f"7. Rules.{items} Both (i) this and (ii) that.\n\n(i) Last. It ends.\n\n8. See 7."
    assert "7(i)" in [c.full for c in analyze(text).clauses]


def test_contents_pages_are_not_clauses() -> None:
    names = ["Grant", "Fees", "Term", "Law", "Notices"]
    contents = "\n".join(f"{i}. {n} ........ {i}" for i, n in enumerate(names, 1))
    body = "\n\n".join(f"{i}. {n}. Something is agreed here." for i, n in enumerate(names, 1))
    a = analyze(f"TABLE OF CONTENTS\n\n{contents}\n\n{body}\n")
    assert [c.full for c in a.clauses] == ["1", "2", "3", "4", "5"]
    assert a.clauses[0].start > len(contents)


# Definitions


def test_definitions(supply: Analysis) -> None:
    assert [d.term for d in supply.definitions] == [
        *("Agreement", "Supplier", "Customer", "Parties"),
        *("Goods", "Price", "Rebate", "Price"),
    ]
    pointer = supply.definitions[5]
    assert pointer.kind == "pointer"
    assert pointer.source is not None
    source = supply.get(pointer.source)
    assert isinstance(source, terms.Reference)
    assert source.label == "3.1"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('"Fee" means 5 pounds.', ["Fee"]),
        ("“Fee” shall mean 5 pounds.", ["Fee"]),
        ('"Fee" and "Charge" each mean 5 pounds.', ["Fee", "Charge"]),
        ('Elm Limited, hereinafter called "Elm", agrees.', ["Elm"]),
        ('Each is a "Party" and together the "Parties".', []),
        ('Elm Limited ("Elm) agrees.', ["Elm"]),
        ("The work (collectively, the Services) starts today.", ["Services"]),
        ('any "person" (as such term is defined in the Tax Act) may apply.', ["person"]),
        ('The goods are sold "as is".', []),
        ('The clause headed "Notices" applies.', []),
        ("He said that this means nothing.", []),
        ("1. Fees\n\n1.1 Net Sales means all sales.", ["Net Sales"]),
    ],
)
def test_ways_to_define(text: str, expected: list[str]) -> None:
    assert defined(text) == expected


def test_a_contract_that_never_uses_quotation_marks() -> None:
    text = (
        "Elm Limited (the Seller) and Oak Limited (the Buyer) agree on a sale (the Sale) of land "
        "(the Land). The Seller sells the Land to the Buyer."
    )
    assert defined(text) == ["Seller", "Buyer", "Sale", "Land"]


# Uses


def test_uses_link_to_their_definition(supply: Analysis) -> None:
    goods = supply.uses_of("Goods")
    assert [SUPPLY[u.start : u.end] for u in goods] == ["Goods"]
    party = [u for u in supply.uses if SUPPLY[u.start : u.end] == "Party"]
    assert party, "the singular of a term defined in the plural is a use"


def test_a_definition_for_one_clause_holds_only_there() -> None:
    text = (
        '1. General. "Notice" means a letter. A Notice is sent.\n\n'
        '2. Email. For the purposes of this Section 2, "Notice" means an email. A Notice is sent.'
        "\n\n3. Rest. A Notice is sent.\n"
    )
    a = analyze(text)
    first, second = a.definitions
    assert [u.definition for u in a.uses] == [first.id, second.id, first.id]


def test_the_longest_term_wins() -> None:
    a = analyze(
        '"Net Sales" means sales. "Net Sales Report" means a list. Send a Net Sales Report.'
    )
    assert [u.definition for u in a.uses] == [a.definitions[1].id]


# References


def test_references_point_at_clauses(supply: Analysis) -> None:
    full = {c.id: c.full for c in supply.clauses}
    found = [(r.label, r.status, [full[t] for t in r.targets]) for r in supply.references]
    assert found == [
        ("Schedule 1", "resolved", ["Schedule 1"]),
        ("3.1", "resolved", ["3.1"]),
        ("Schedule 2", "missing", []),
        ("4.2(b)", "resolved", ["4.2(b)"]),
        ("Schedule 1", "resolved", ["Schedule 1"]),
        ("3.1", "resolved", ["3.1"]),
        ("9.4", "missing", []),
        ("3.2", "resolved", ["3.2"]),
        ("1", "resolved", ["1"]),
    ]
    inside = supply.clauses[-2]
    assert supply.references[-1].targets == (inside.id,), "paragraph 1 is the one in the schedule"


def test_how_a_reference_is_used(supply: Analysis) -> None:
    by_label = {r.label: r.relation for r in supply.references}
    assert by_label["4.2(b)"] == "subject_to"
    assert next(r for r in supply.references if r.relation == "breach_of").label == "3.1"


BODY = "\n\n".join(
    f"{n}. Title{n}. Rule.\n\n(a) One.\n\n(b) Two:\n\n(i) x; or\n\n(ii) y." for n in range(1, 10)
)


@pytest.mark.parametrize(
    ("cited", "labels"),
    [
        ("Sections 2 and 3", ["2", "3"]),
        ("Sections 2(a), 3(b)(ii) and 4", ["2(a)", "3(b)(ii)", "4"]),
        ("Section 5(a) or (b)", ["5(a)", "5(b)"]),
        ("Section 5(b)(i) or (b)(ii)", ["5(b)(i)", "5(b)(ii)"]),
        ("Section Five", ["Five"]),
        ("clause (b) of Section 6", ["6(b)"]),
    ],
)
def test_lists_of_references(cited: str, labels: list[str]) -> None:
    text = f"{BODY}\n\n10. Last. This is subject to {cited}.\n"
    found = [r for r in links(text) if r[0] in labels]
    assert [r[0] for r in found] == labels
    assert all(r[1] == "resolved" for r in found)


def test_a_range_names_everything_in_it() -> None:
    found = links(f"{BODY}\n\n10. Last. Sections 3 to 6 survive.\n")
    assert [t for r in found for t in r[2]] == ["3", "4", "5", "6"]


@pytest.mark.parametrize(
    "cited",
    [
        "Section 5 of the Companies Act 2006",
        "Section 2 of the Loan Agreement",
        "SECTION 5-1401 OF THE GENERAL OBLIGATIONS LAW",
        "Section 3 thereof",
        "15 U.S.C. Section 7",
    ],
)
def test_references_to_other_texts_are_not_linked(cited: str) -> None:
    a = analyze(f"{BODY}\n\n10. Last. This follows {cited}.\n")
    assert [r.scope for r in a.references] == ["external"]
    assert not a.references[0].targets


def test_resolve_label_on_another_contract(supply: Analysis) -> None:
    def full(label: str) -> str | None:
        found = resolve_label(label, supply.clauses)
        return found.full if found else None

    assert full("Section 4.2(b)") == "4.2(b)"
    assert full("4.2(b)") == "4.2(b)"
    assert full("Schedule 1") == "Schedule 1"
    assert full("Section 12") is None
    inside = resolve_label("paragraph 2 of Schedule 1", supply.clauses)
    assert inside == supply.clauses[-1]


# Findings


def test_findings(supply: Analysis) -> None:
    found = {(f.kind, f.subject) for f in supply.findings}
    assert ("unused_term", "Rebate") in found
    assert ("undefined_term", "Termination Notice") in found
    assert ("broken_reference", "9.4") in found
    assert ("missing_attachment", "Schedule 2") in found
    # 3.2 has no heading of its own, and "(Supply)" names the clause it is in.
    assert not any(kind == "reference_title_mismatch" for kind, _ in found)
    assert ("unused_term", "Goods") not in found
    assert ("duplicate_definition", "Price") not in found, "one of the two is only a pointer"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (f"{BODY}\n\n10. Last. As stated in Section [●].", "blank_reference"),
        (f"{BODY}\n\n10. Last. Nothing in this Section 3 applies.", "wrong_self_reference"),
        (f'{BODY}\n\n10. Fee. "Fee" means 5.\n\n11. More. "Fee" means 6.', "duplicate_definition"),
        (f"{BODY}\n\n9. Again. This number was used.", "duplicate_number"),
    ],
)
def test_each_fault(text: str, kind: str) -> None:
    assert kind in {f.kind for f in analyze(text).findings}


def test_a_clean_contract_has_no_findings() -> None:
    text = (
        '1. Parties. Elm Limited (the "Seller") sells to Oak Limited (the "Buyer").\n\n'
        "2. Price. The Buyer shall pay the Seller 5 pounds.\n\n"
        "3. Delay. If the Buyer does not pay under Section 2, the Seller may cancel.\n"
    )
    assert analyze(text).findings == ()


# Any input


@pytest.mark.parametrize("text", ["", " ", "\n\n", "(", '"', "1.", "Section", "(a)", "§", "\ud800"])
def test_scraps(text: str) -> None:
    assert analyze(text).text == text


def test_every_position_is_inside_the_text(supply: Analysis) -> None:
    for item in supply:
        assert 0 <= item.start < item.end <= len(SUPPLY)
        assert SUPPLY[item.start : item.end] == SUPPLY[item.start : item.end].strip()
    data = supply.to_dict()
    assert data["schema"] == "terms/1"
    assert len(data["uses"]) == len(supply.uses)


def test_a_document_from_a_reader() -> None:
    text = (
        "Fees\nThe Buyer pays the Price.\n(a) See 1(b).\n(b) See Section 1(a).\n"
        "Price: five pounds.\n"
    )
    a, b = text.index("(a) See"), text.index("(b) See")
    end = text.index("\nPrice")
    document = Document(
        text,
        blocks=(
            Block("one", "clause", 0, end, label=Label("", "1", (1,), "automatic")),
            Block("one-a", "clause", a, b - 1, "one", Label("(a)", "1(a)", (1, 1))),
            Block("one-b", "clause", b, end, "one", Label("(b)", "1(b)", (1, 2))),
        ),
        annotations=(Annotation("emphasis.bold", text.index("Price:"), text.index("Price:") + 5),),
    )
    result = analyze(document)
    assert [c.id for c in result.clauses] == ["one", "one-a", "one-b"]
    assert [r.targets for r in result.references] == [("one-a",)]


def test_faults_in_a_document_that_word_numbers() -> None:
    lines = (
        "“Revenue Share” has the meaning given in clause 2.",
        "English law applies to all of this contract and no other law.",
        "The price is paid.",
        "The rest is free.",
    )
    text = "\n".join(lines)
    starts = [text.index(line) for line in lines]
    blocks = tuple(
        Block(f"b{i}", "clause", at, at + len(line), label=Label("", str(n), (n,), "automatic"))
        for i, (at, line, n) in enumerate(zip(starts, lines, (1, 2, 3, 3), strict=True))
    )
    found = extract(Document(text, blocks=blocks), locale="en", kinds=["finding"])
    assert [(x.value.fault, x.text) for x in found][1:] == [
        ("misplaced_definition", "2"),
        ("duplicate_number", "The rest is free."),
    ]


def test_clauses_and_a_list_of_schedules_with_the_same_numbers() -> None:
    rest = "It is agreed that both sides do this in good time and at their own cost. " * 4
    text = (
        "1. Services\n2. Prices\n3. Staff\n\nTERMS\n\n1. Meaning\nThe words mean what they say. "
        f"{rest}\n2. Secrets\nEach keeps them. {rest}\n3. End\nIt ends, but clause 2 (Secrets) "
        f"and clause 2 go on. {rest}\n"
    )
    result = analyze(text)
    goal = text.index("2. Secrets")
    starts = {c.id: c.start for c in result.clauses}
    assert [starts[t] for r in result.references for t in r.targets] == [goal, goal]
    assert "reference_title_mismatch" not in {f.kind for f in result.findings}


def test_a_readers_list_of_schedules_is_not_the_schedules() -> None:
    body = "The buyer pays ten dollars for each box that it takes. " * 25
    lines = ("Schedule 1 Prices", "Schedule 2 Law", "Schedule 1 Prices\n" + body, "Schedule 2 Law")
    text = "\n".join(lines)
    starts = [0, 18, 33, 33 + len(lines[2]) + 1]
    blocks = tuple(
        Block(f"b{i}", "clause", at, at + len(line), label=Label(line[:10], line[:10], (n,)))
        for i, (at, line, n) in enumerate(zip(starts, lines, (1, 2, 1, 2), strict=True))
    )
    assert [c.id for c in analyze(Document(text, blocks=blocks)).clauses] == ["b2", "b3"]
