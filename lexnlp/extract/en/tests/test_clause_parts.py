"""What definitions, conditions and constraints consist of, and not only where they are."""

import time

import pytest

from lexnlp.extract.en.conditions import get_condition_annotation_list, get_condition_annotations
from lexnlp.extract.en.constraints import get_constraint_annotation_list, get_constraint_annotations
from lexnlp.extract.en.definitions import get_definition_annotations


def definitions_in(text):
    return [
        (ant.name, ant.kind, text[slice(*ant.definition_coords)] if ant.definition_coords else None)
        for ant in get_definition_annotations(text)
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            '"Affiliate" means any entity that controls a party. Notices are in writing.',
            [("Affiliate", "means", "any entity that controls a party")],
        ),
        (
            "“Losses” has the meaning set forth in Section 8.2.",
            [("Losses", "reference", "Section 8.2")],
        ),
        (
            'This Agreement is made by Acme Widgets, Inc. (the "Company").',
            [("Company", "inline", "Acme Widgets, Inc.")],
        ),
        (
            "It is filed with the Securities and Exchange Commission (SEC).",
            [("SEC", "inline", "Securities and Exchange Commission")],
        ),
        ("He said the goods were sold “as is” and left.", []),
    ],
)
def test_definition_kind_and_meaning(text, expected):
    found = definitions_in(text)
    assert [(name, kind) for name, kind, _ in found] == [(name, kind) for name, kind, _ in expected]
    for (_, _, meaning), (_, _, wanted) in zip(found, expected, strict=True):
        assert meaning.removeprefix("the ") == wanted


def test_terms_defined_together_are_aliases():
    text = '"Confidential Information" or "Proprietary Information" means all trade secrets.'
    first, second = get_definition_annotations(text)
    assert (first.name, second.name) == ("Confidential Information", "Proprietary Information")
    assert first.definition == second.definition == "all trade secrets"
    assert first.aliases == ("Proprietary Information",)


def test_definition_scope():
    text = 'For purposes of this Section 5, "Cause" means fraud or gross negligence.'
    (ant,) = get_definition_annotations(text)
    assert ant.scope == "this Section 5"


@pytest.mark.parametrize(
    ("text", "cue", "kind", "clause"),
    [
        ("If the Tenant fails to pay, the Lease ends.", "if", "condition", "the Tenant fails to pay"),
        ("No fee is due unless the parties agree in writing.", "unless", "exception", "the parties agree in writing"),
        ("Notwithstanding Section 2, the fee is due.", "notwithstanding", "override", "Section 2"),
        ("The licence continues until the Term ends.", "until", "temporal", "the Term ends"),
    ],
)
def test_condition_kind_and_clause(text, cue, kind, clause):
    (ant,) = get_condition_annotation_list(text)
    assert (ant.condition, ant.kind, ant.clause) == (cue, kind, clause)
    assert text[slice(*ant.cue_coords)].lower() == cue
    assert text[slice(*ant.clause_coords)] == clause


def test_condition_governs_the_main_clause():
    (ant,) = get_condition_annotation_list("If the Tenant fails to pay, the Lease ends.")
    assert ant.governed == "the Lease ends"


@pytest.mark.parametrize(
    "text",
    [
        "The state where the goods are stored is Ohio.",
        "The Services provided by the Vendor are listed.",
        "The price is based upon the weight.",
        "The Tenant is in default of the Lease.",
    ],
)
def test_the_same_words_in_another_role_are_not_conditions(text):
    assert get_condition_annotation_list(text) == []


@pytest.mark.parametrize(
    ("text", "operator", "value", "value_type"),
    [
        ("The Buyer shall give not less than thirty (30) days notice.", ">=", "thirty (30) days", "duration"),
        ("The fee shall not exceed $5,000 in total.", "<=", "$5,000", "money"),
        ("It holds more than 50% of the shares.", ">", "50%", "percent"),
        ("Payment is due within ten (10) days after receipt.", "<=", "ten (10) days", "duration"),
        ("The Buyer shall pay prior to the Closing.", "<", "the Closing", "event"),
        ("A group of ten or more people may cancel.", ">=", "ten", "number"),
    ],
)
def test_constraint_limit(text, operator, value, value_type):
    (ant,) = [a for a in get_constraint_annotation_list(text) if a.operator]
    assert (ant.operator, ant.value, ant.value_type) == (operator, value, value_type)
    assert text[slice(*ant.value_coords)] == value


def test_a_place_is_not_a_limit():
    assert not [a for a in get_constraint_annotation_list("Sales within the Territory are exclusive.") if a.operator]


@pytest.mark.parametrize("extract", [get_definition_annotations, get_condition_annotations, get_constraint_annotations])
@pytest.mark.parametrize(
    "unit",
    ['"A" ', "(the ", "“", "Aaa, Bbb and ", "if a, ", "within 1 ", "((", "''", "The A, ", "\n\n(a) ", "1,", "A means "],
)
def test_time_grows_with_the_text_only(extract, unit):
    text = unit * (20_000 // len(unit))
    started = time.perf_counter()
    list(extract(text))
    assert time.perf_counter() - started < 10
