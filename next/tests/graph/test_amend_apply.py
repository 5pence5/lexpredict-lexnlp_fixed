# SPDX-License-Identifier: MIT
from __future__ import annotations

import dataclasses
import datetime
import json
import re
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext.graph.amend_apply import Consolidated, Problem, carry_facts, consolidate, match_base
from lexnext.graph.amend_read import Amendment, Instruction, read_amendment
from lexnext.graph.facts import Amount, Clause, Facts, Norm, Party, Reference, Term

BASE = """SERVICES AGREEMENT

This Agreement is dated 1 June 2019 and made between Alpha Limited ("Supplier") and Beta plc.

1. Definitions

"Fee" means £100 per month.

"Term" means three years.

2. Payment

2.1 The Customer shall pay the Fee within 30 days.

2.2 Late sums carry interest at 4%. The rate is fixed.

2.3 The Supplier may suspend the Services under clause 4.

3. Reports

(a) The Supplier shall send a report each month.

(b) The report shall be “complete”.

4. Termination. Either party may end this Agreement on 30 days' notice.

Schedule 1

1. The Services are cleaning.
"""

HEAD = """DEED OF VARIATION

This Deed is made on {date} between Alpha Limited and Beta plc and amends the Services Agreement
dated 1 June 2019.

"""
_NUMBERED = re.compile(r"(?m)^\"?(Schedule \d+|\d+\.\d+|\d+(?=\.)|\([a-z]\))[. ]*([^\n]*)")


def facts(doc: str, text: str, **more: object) -> Facts:
    """Clause records from the numbers at the start of a line."""
    found = [(m[1], m.start(1), m[2]) for m in _NUMBERED.finditer(text)]
    depth = {"S": 0, "(": 3}
    levels = [depth.get(label[0], 2 if "." in label else 1) for label, _, _ in found]
    clauses: list[Clause] = []
    stack: list[tuple[int, Clause]] = []
    for n, (label, start, rest) in enumerate(found):
        level = levels[n]
        later = [found[k][1] for k in range(n + 1, len(found)) if levels[k] <= level]
        end = len(text[: min(later, default=len(text))].rstrip())
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else None
        full = parent.label + label if parent and label[0] == "(" else label
        heading = rest if len(rest.split()) < 4 and not rest.endswith(".") else ""
        clause = Clause(
            id=f"c{n}",
            start=start,
            end=end,
            label=full,
            heading=heading.strip(),
            parent=parent.id if parent else None,
        )
        clauses.append(clause)
        stack.append((level, clause))
    return Facts(doc=doc, text=text, clauses=tuple(clauses), **more)  # type: ignore[arg-type]


def amendment(body: str, doc: str = "a1", date: str = "3 March 2021") -> tuple[Facts, Amendment]:
    text = HEAD.format(date=date) + body + "\n"
    return facts(doc, text), read_amendment(text)


def run(*bodies: str, base: str = BASE, as_of: datetime.date | None = None) -> Consolidated:
    pairs = [amendment(b, f"a{n}") for n, b in enumerate(bodies, 1)]
    result = consolidate(facts("base", base), pairs, as_of)
    check(result, {"base": base} | {f.doc: f.text for f, _ in pairs})
    return result


def check(result: Consolidated, texts: dict[str, str]) -> None:
    """What must hold for every consolidated text."""
    at = 0
    for s in result.segments:
        assert s.start == at < s.end
        copied = result.text[s.start : s.end]
        if s.doc is None:
            assert s.generated
            assert copied.isspace()
        else:
            assert copied == texts[s.doc][s.source : s.source + s.end - s.start]
        at = s.end
    assert at == len(result.text)
    spans = {c.id: (c.start, c.end) for c in result.clauses}
    assert len(spans) == len(result.clauses)
    for c in result.clauses:
        assert 0 <= c.start < c.end <= len(result.text)
        if c.parent:
            low, high = spans[c.parent]
            assert low <= c.start
            assert c.end <= high
    for change in result.changes[-1:]:
        if change.at:  # nothing came after it
            doc, start, end = change.after[0]
            assert result.text[slice(*change.at)] == texts[doc][start:end]


def only(result: Consolidated) -> Problem:
    assert not result.changes
    assert result.text == BASE
    (problem,) = result.problems
    assert problem.reason
    return problem


def clause_text(result: Consolidated, label: str) -> str:
    (c,) = [c for c in result.clauses if c.label == label and not is_schedule(result, c)]
    return result.text[c.start : c.end]


def is_schedule(result: Consolidated, c: Clause) -> bool:
    return any(o.label.startswith("Schedule") and o.id == c.parent for o in result.clauses)


# ------------------------------------------------------------------ each change


def test_replace_clause_keeps_its_id() -> None:
    result = run(
        "1. Clause 2.1 shall be deleted and replaced with the following:\n\n"
        '"2.1 The Customer shall pay the Fee within 45 days."'
    )
    assert not result.problems
    assert clause_text(result, "2.1") == "2.1 The Customer shall pay the Fee within 45 days."
    before = {c.label: c.id for c in facts("base", BASE).clauses}
    (change,) = result.changes
    assert (change.clause, change.label) == (before["2.1"], "2.1")
    assert change.before == (("base", *_span(BASE, "2.1 The Customer", "30 days.")),)
    assert "2.2 Late sums" in result.text


def _span(text: str, first: str, last: str) -> tuple[int, int]:
    start = text.index(first)
    return start, text.index(last, start) + len(last)


def test_wording_without_a_number_keeps_the_old_number() -> None:
    result = run('1. Clause 2.1 is replaced with the following: "The Customer shall pay at once."')
    assert clause_text(result, "2.1") == "2.1 The Customer shall pay at once."
    assert "number" in result.changes[0].notes[0]


def test_replaced_clause_loses_its_old_children_and_gains_new_ones() -> None:
    result = run(
        "1. Clause 3 shall be deleted and replaced with the following:\n\n"
        '"3. Reports\n\n(a) No report is due."'
    )
    assert not result.problems
    assert [c.label for c in result.clauses if c.label.startswith("3")] == ["3", "3(a)"]
    assert clause_text(result, "3") == "3. Reports\n\n(a) No report is due."


def test_replace_words() -> None:
    result = run('1. In clause 2.1, the words "30 days" shall be replaced with "45 days".')
    assert clause_text(result, "2.1") == "2.1 The Customer shall pay the Fee within 45 days."
    assert "on 30 days' notice" in result.text
    assert not result.changes[0].loose


def test_replace_words_everywhere() -> None:
    result = run('1. All references to "Supplier" in the Agreement are replaced with "Provider".')
    assert "Supplier" not in result.text
    assert len(result.changes) == BASE.count("Supplier")


def test_delete_words_leaves_one_space() -> None:
    result = run('1. In clause 2.3 the words "under clause 4" shall be deleted.')
    assert clause_text(result, "2.3") == "2.3 The Supplier may suspend the Services."


def test_delete_clause() -> None:
    result = run("1. Clause 2.2 shall be deleted in its entirety.")
    assert "Late sums" not in result.text
    assert "30 days.\n\n2.3 The Supplier" in result.text
    assert "2.2" not in [c.label for c in result.clauses]
    assert result.changes[0].at is None
    assert result.changes[0].label == "2.2"


def test_delete_clause_with_children() -> None:
    result = run("1. Clause 3 is hereby deleted.")
    assert [c.label for c in result.clauses if c.label.startswith("3")] == []
    assert "4%. The rate is fixed." in result.text


def test_insert_clause_at_the_stated_place() -> None:
    result = run(
        "1. A new clause 2A shall be inserted after clause 2 as follows:\n\n"
        '"2A. Audit\n\nThe Customer may audit."'
    )
    assert not result.problems
    order = [c.label for c in result.clauses]
    assert order.index("2A") == order.index("2.3") + 1
    assert "clause 4.\n\n2A. Audit\n\nThe Customer may audit.\n\n3. Reports" in result.text


def test_insert_clause_placed_by_number_says_so() -> None:
    result = run('1. The following new clause 2.4 is added:\n\n"2.4 Sums are exclusive of VAT."')
    assert result.changes[0].notes == ("Placed by its number",)
    assert "clause 4.\n\n2.4 Sums are exclusive of VAT.\n\n3." in result.text
    (parent,) = [c for c in result.clauses if c.label == "2"]
    assert next(c for c in result.clauses if c.label == "2.4").parent == parent.id


def test_append_to_clause() -> None:
    result = run('1. Clause 2.1 is amended by adding the following at the end: "Time matters."')
    assert clause_text(result, "2.1").endswith("within 30 days. Time matters.")


def test_words_for_the_end_of_a_sentence_go_before_its_full_stop() -> None:
    result = run('1. Clause 2.1 is amended by adding "plus VAT" to the end of the first sentence.')
    assert "within 30 days plus VAT.\n" in result.text
    assert not result.problems


def test_insert_beside_words() -> None:
    result = run('1. In clause 2.1, after the words "the Fee" insert the words "and VAT".')
    assert "shall pay the Fee and VAT within" in result.text


def test_sentences() -> None:
    result = run("1. The last sentence of clause 2.2 is deleted.")
    assert clause_text(result, "2.2") == "2.2 Late sums carry interest at 4%."


def test_sentence_decides_between_two_places() -> None:
    base = BASE.replace("The rate is fixed.", "The interest is fixed.")
    result = run(
        '1. In the second sentence of clause 2.2, the word "interest" is replaced with "rate".',
        base=base,
    )
    assert "carry interest at 4%. The rate is fixed." in result.text


def test_replace_and_add_definitions() -> None:
    result = run(
        '1. The definition of "Fee" in clause 1 is replaced with the following: '
        '"Fee" means £200 per month.\n\n'
        "2. The following definition is inserted in clause 1:\n\n"
        '"Affiliate" means a group company.'
    )
    assert not result.problems
    assert "£100" not in result.text
    assert '"Fee" means £200 per month.' in result.text
    assert '"Affiliate" means a group company.' in clause_text(result, "1")


def test_definitions_go_in_alphabetical_order_when_the_list_is_in_order() -> None:
    base = facts("base", BASE)
    spans = {t: _span(BASE, f'"{t}" means', ".") for t in ("Fee", "Term")}
    terms = tuple(Term(id=t, start=a, end=b, term=t) for t, (a, b) in spans.items())
    pair = amendment(
        "1. The following definition is inserted in clause 1 in alphabetical order:\n\n"
        '"Group" means a company and its subsidiaries.'
    )
    result = consolidate(dataclasses.replace(base, terms=terms), [pair])
    assert result.changes[0].notes == ("Placed in alphabetical order",)
    assert result.text.index('"Fee"') < result.text.index('"Group"') < result.text.index('"Term"')


@pytest.mark.parametrize("label", ["Annual Fee", "Fee Schedule", "Coffee", "Notice"])
def test_a_replacement_must_define_the_named_term(label: str) -> None:
    result = run(
        '1. The definition of "Fee" in clause 1 is replaced with the following: '
        f'"{label}" means the Fee payable in June.'
    )
    assert only(result).code == "place_unclear"


@pytest.mark.parametrize("target", ["2", "99"])
@pytest.mark.parametrize(
    "edit",
    ["deleted", 'replaced with the following: "Fee" means £210.'],
)
def test_a_named_definition_in_another_clause_is_left_alone(target: str, edit: str) -> None:
    result = run(f'1. The definition of "Fee" in clause {target} is {edit}.')
    assert only(result).code in {"term_not_found", "clause_not_found"}


def test_a_single_quoted_definition_stops_at_an_unquoted_entry() -> None:
    base = BASE.replace('\n\n"Term" means', "\nTerm means")
    result = run('1. The definition of "Fee" is deleted.', base=base)
    assert not result.problems
    assert result.text == base.replace('"Fee" means £100 per month.', "")


def test_a_definition_in_parts_keeps_its_list() -> None:
    entry = (
        '"Fee" means\n\n(a) in relation to France has the meaning given in clause 7, and'
        "\n\n(b) in relation to Spain has the meaning given in clause 8."
    )
    text = BASE.replace('"Fee" means £100 per month.', entry)
    start = text.index(entry)
    for extent in (len('"Fee" means'), len(entry)):
        term = Term(id="1", term="Fee", start=start, end=start + extent)
        base = dataclasses.replace(facts("base", text), terms=(term,))
        result = consolidate(base, [amendment('1. The definition of "Fee" is deleted.')])
        assert result.text == text.replace(entry, "")


def test_an_overlong_record_cannot_remove_the_next_clause() -> None:
    start = BASE.index('"Term" means')
    term = Term(id="1", term="Term", start=start, end=len(BASE))
    base = dataclasses.replace(facts("base", BASE), terms=(term,))
    result = consolidate(base, [amendment('1. The definition of "Term" is deleted.')])
    assert result.text == BASE.replace('"Term" means three years.', "")


def test_a_definition_and_an_alias_are_distinct_after_the_words_have_moved() -> None:
    alias = 'Alpha Limited (the "Buyer")'
    entry = "Buyer means the person purchasing under this contract."
    text = f"{alias}\n\n1. Terms\n\n{entry}\n\n2. Payment\n\nPay the sum."
    start = text.index(entry)
    terms = (
        Term(id="alias", start=0, end=len(alias), term="Buyer"),
        Term(id="entry", start=start, end=start + len(entry), term="Buyer"),
    )
    base = dataclasses.replace(facts("base", text), terms=terms)
    edit = amendment('1. In clause 1, the word "person" is replaced by "company".')
    result = consolidate(base, [edit])
    at = result.find(None, "Buyer")
    assert at is not None
    assert result.text[slice(*at)] == entry.replace("person", "company")
    assert result.text.startswith(alias)
    assert result.find("2", "Buyer") == result.find("2")


def test_two_real_definitions_are_still_ambiguous() -> None:
    entry = '"Fee" means one pound.'
    text = f"{entry}\n\n{entry}"
    other = text.rindex(entry)
    terms = (
        Term(id="first", start=0, end=len(entry), term="Fee"),
        Term(id="second", start=other, end=len(text), term="Fee"),
    )
    base = dataclasses.replace(facts("base", text), terms=terms)
    result = consolidate(base, [amendment('1. The definition of "Fee" is deleted.')])
    assert result.text == text
    assert result.problems[0].code == "term_ambiguous"
    assert result.find(None, "Fee") is None


# -------------------------------------------------------- what is not applied


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("1. Clause 9 shall be deleted.", "clause_not_found"),
        (
            '1. In clause 2.1 the words "60 days" are replaced with "9 days".',
            "old_wording_not_found",
        ),
        (
            '1. In clause 2.1 the words "30 Days" are replaced with "9 days".',
            "old_wording_not_found",
        ),
        ('1. In clause 2 the word "Supplier" is replaced with "Agent".', None),
        ('1. In clause 3 the word "report" is replaced with "note".', "old_wording_ambiguous"),
        ('1. The definition of "Cost" in clause 1 is deleted.', "term_not_found"),
        ("1. Clause 4 shall be varied so that the Supplier may leave monthly.", "not_mechanical"),
        (
            "1. Schedule 1 is replaced with the schedule in Annex 1 to this Deed.",
            "wording_elsewhere",
        ),
        ('1. The following new clause 2.2 is added:\n\n"2.2 Extra."', "clause_exists"),
        ("1. The third sentence of clause 2.2 is deleted.", "old_wording_not_found"),
        ('1. In clause 2.1 the words "[***]" are replaced with "9 days".', "old_wording_redacted"),
    ],
)
def test_problem_codes(body: str, code: str | None) -> None:
    result = run(body)
    if code is None:
        assert not result.problems
    else:
        assert only(result).code == code


def test_two_clauses_with_one_label() -> None:
    double = BASE.replace("4. Termination", "3. Termination")
    result = run("1. Clause 3 shall be deleted.", base=double)
    assert result.text == double
    assert result.problems[0].code == "clause_ambiguous"


def test_schedule_paragraph_is_not_a_clause_of_the_agreement() -> None:
    result = run("1. Clause 1 shall be deleted.")
    assert "The Services are cleaning." in result.text
    assert "means three years" not in result.text
    result = run("1. Paragraph 1 of Schedule 1 shall be deleted.")
    assert "The Services are cleaning." not in result.text
    assert "means three years" in result.text


def test_loose_match_is_noted() -> None:
    result = run(
        "1. In clause 3(b) the words 'shall  be \"complete\"' are replaced with 'is full'."
    )
    assert not result.problems
    assert result.changes[0].loose
    assert "The report is full." in result.text


def test_redaction_marks_match_each_other() -> None:
    base = BASE.replace("at 4%", "at [***]")
    result = run(
        '1. In clause 2.2, "interest at [*]" is replaced with "interest at 5%".', base=base
    )
    assert result.changes[0].loose
    assert "interest at 5%." in result.text


# ------------------------------------------------------------------- in time


FIRST = '1. In clause 2.1, the words "30 days" are replaced with "45 days".'
SECOND = '1. In clause 2.1, the words "45 days" are replaced with "60 days".'


def test_later_amendments_build_on_earlier_ones_in_date_order() -> None:
    base = facts("base", BASE)
    early, late = amendment(FIRST, "a1"), amendment(SECOND, "a2", "5 May 2022")
    result = consolidate(base, [late, early])
    assert "within 60 days" in result.text
    assert [c.doc for c in result.changes] == ["a1", "a2"]
    assert result.changes[1].before[0][0] == "a1"


def test_as_of() -> None:
    base = facts("base", BASE)
    pairs = [amendment(FIRST, "a1"), amendment(SECOND, "a2", "5 May 2022")]
    result = consolidate(base, pairs, datetime.date(2021, 12, 31))
    assert "within 45 days" in result.text
    assert [(p.doc, p.code) for p in result.problems] == [("a2", "not_in_effect")]
    assert consolidate(base, pairs, datetime.date(2022, 5, 5)).problems == ()


def test_unknown_date() -> None:
    fact, read = amendment(FIRST)
    pair = fact, dataclasses.replace(read, effective_date=None)
    base = facts("base", BASE)
    assert consolidate(base, [pair]).changes
    result = consolidate(base, [pair], datetime.date(2030, 1, 1))
    assert only(result).code == "no_effective_date"


def test_same_id_for_two_texts() -> None:
    with pytest.raises(ValueError, match="base"):
        consolidate(facts("base", BASE), [amendment(FIRST, "base")])


def test_restated_agreement() -> None:
    text = (
        "AMENDED AND RESTATED SERVICES AGREEMENT\n\nThis Agreement is dated 3 March 2021 and "
        "amends and restates the Services Agreement dated 1 June 2019 in its entirety.\n\n"
        "1. Payment\n\n1.1 The Customer shall pay weekly.\n"
    )
    pair = facts("a1", text), read_amendment(text)
    result = consolidate(facts("base", BASE), [pair])
    check(result, {"base": BASE, "a1": text})
    assert "Late sums" not in result.text
    assert [c.label for c in result.clauses] == ["1", "1.1"]


# ------------------------------------------------------------- where words are


def test_origin_and_locate() -> None:
    result = run(FIRST)
    at = result.text.index("the Fee within 45 days")
    parts = result.origin(at, at + len("the Fee within 45 days"))
    assert [doc for doc, _, _ in parts] == ["base", "a1"]
    start = BASE.index("Late sums")
    moved = result.locate("base", start, start + 9)
    assert moved is not None
    assert result.text[slice(*moved)] == "Late sums"
    changed = BASE.index("within 30 days")
    assert result.locate("base", changed, changed + 14) is None
    assert result.locate("other", 0, 1) is None
    with pytest.raises(ValueError, match="range"):
        result.origin(0, len(result.text) + 1)


def test_repeated_lookups_keep_the_contract_distinct_from_a_schedule() -> None:
    result = run(FIRST)
    for _ in range(2):
        main = result.find("1")
        item = result.find("Schedule 1 > 1")
        assert main is not None
        assert item is not None
        assert main != item
        assert result.text[slice(*item)].startswith("1. The Services are cleaning")
        assert result.find("Clause 2.1") == result.find("2.1")
        assert result.find("3(c)") == result.find("3")
        assert result.find("3(c)", exact=True) is None
        assert result.find("3(b)") != result.find("3")
    assert dataclasses.replace(result, clauses=()).find("1") is None
    assert result.find("1") == main


def test_the_same_label_twice_stays_ambiguous() -> None:
    result = run(base=BASE.replace("2.3 The Supplier", "2.1 The Supplier"))
    assert result.find("2.1") is None
    assert result.find("2.1(a)") is None


def full_base() -> Facts:
    def at(words: str, start: int = 0) -> tuple[int, int]:
        begin = BASE.index(words, start)
        return begin, begin + len(words)

    base = facts("base", BASE)
    ids = {c.label: c.id for c in base.clauses if c.parent is None or "." in c.label}
    party, fee = at("Alpha Limited"), at('"Fee" means £100 per month.')
    pay, sus = (
        at("The Customer shall pay the Fee within 30 days."),
        at("The Supplier may suspend the Services under clause 4."),
    )
    ref = at("clause 4", BASE.index("2.3"))
    supplier = tuple((m.start(), m.end()) for m in re.finditer("Supplier", BASE))
    return dataclasses.replace(
        base,
        parties=(
            Party(
                id="p1",
                start=party[0],
                end=party[1],
                name="Alpha Limited",
                aliases=("Supplier",),
                mentions=supplier,
            ),
        ),
        terms=(
            Term(
                id="t1",
                start=fee[0],
                end=fee[1],
                term="Fee",
                uses=(at("Fee", BASE.index("2.1")),),
            ),
        ),
        references=(Reference(id="r1", start=ref[0], end=ref[1], targets=(ids["4"],)),),
        norms=(
            Norm(id="n1", start=pay[0], end=pay[1], kind="obligation", timing=(at("30 days"),)),
            Norm(id="n2", start=sus[0], end=sus[1], kind="right"),
        ),
        amounts=(Amount(id="m1", start=at("4%")[0], end=at("4%")[1], kind="percent", value="4"),),
    )


def test_carry_facts() -> None:
    base = full_base()
    base.check()
    fact, read = amendment(
        FIRST + "\n\n2. Clause 4 is deleted.\n\n3. The following new clause 2.4 is added:\n\n"
        '"2.4 The Supplier shall refund the Fee under clause 2.2."'
    )
    text = fact.text
    norm = _span(text, "The Supplier shall refund", "clause 2.2.")
    cited = text.index("clause 2.2")
    supplier = text.index("Supplier shall")
    fact = dataclasses.replace(
        fact,
        norms=(Norm(id="n1", start=norm[0], end=norm[1], kind="obligation"),),
        references=(Reference(id="r1", start=cited, end=cited + 10),),
        parties=(
            Party(
                id="p1",
                start=text.index("Alpha Limited"),
                end=text.index("Alpha Limited") + 13,
                name="ALPHA LIMITED",
                mentions=((supplier, supplier + 8),),
            ),
        ),
    )
    result = consolidate(base, [(fact, read)])
    assert not result.problems
    moved = carry_facts(base, [(fact, read)], result)
    assert [n.id for n in moved.norms] == ["n2", "a1:n1"]
    assert moved.text[slice(*moved.norms[1].range)].startswith("The Supplier shall refund")
    dropped = json.loads(moved.metadata["dropped"])
    assert "n1" in dropped
    assert len(dropped) == 2  # the norm and clause 4
    assert json.loads(moved.metadata["amended_by"]) == ["a1"]
    refs = {r.id: r for r in moved.references}
    assert refs["r1"].targets == ()
    (target,) = refs["a1:r1"].targets
    assert next(c for c in moved.clauses if c.id == target).label == "2.2"
    (party,) = moved.parties
    assert len(party.mentions) == BASE.count("Supplier") + 1
    assert all(moved.text[a:b] == "Supplier" for a, b in party.mentions)
    assert Facts.from_json(moved.to_json()) == moved


def test_term_with_a_new_definition_keeps_its_uses() -> None:
    base = full_base()
    fact, read = amendment(
        '1. The definition of "Fee" in clause 1 is replaced with the following: '
        '"Fee" means £200 per month.'
    )
    new = _span(fact.text, '"Fee" means £200', "month.")
    fact = dataclasses.replace(fact, terms=(Term(id="t9", start=new[0], end=new[1], term="Fee"),))
    moved = carry_facts(base, [(fact, read)], consolidate(base, [(fact, read)]))
    (term,) = moved.terms
    assert term.id == "a1:t9"
    assert [moved.text[a:b] for a, b in term.uses] == ["Fee"]


def test_carrying_without_amendments_changes_nothing() -> None:
    base = full_base()
    moved = carry_facts(base, [], consolidate(base, []))
    assert moved == dataclasses.replace(base, metadata=moved.metadata)


# ---------------------------------------------------------- which contract it is


def test_match_base() -> None:
    _, read = amendment(FIRST)
    right = facts("right", BASE, title="Services Agreement", date="2019-06-01")
    older = facts("older", BASE, title="Services Agreement", date="2015-01-01")
    lease = facts("lease", "LEASE\n\nbetween Gamma Inc and Delta LLC", title="Lease")
    ranked = match_base(read, [lease, older, right])
    assert [doc for doc, _, _ in ranked] == ["right", "older"]
    assert ranked[0][1] > ranked[1][1]
    assert not any("ambiguous" in r for _, _, why in ranked for r in why)


def test_match_base_says_when_two_fit() -> None:
    _, read = amendment(FIRST)
    twins = [facts(d, BASE, title="Services Agreement", date="2019-06-01") for d in ("x", "y")]
    ranked = match_base(read, twins)
    assert ranked[0][1] == ranked[1][1]
    assert all("ambiguous" in why[-1] for _, _, why in ranked)
    assert match_base(read, []) == []


# ------------------------------------------------------------------ properties

_WORDS = st.lists(
    st.sampled_from(["pay", "rent", "“due”", "x.", "[***]", "é\U0001f600"]), max_size=6
)


@st.composite
def cases(draw: st.DrawFn) -> tuple[Facts, list[tuple[Facts, Amendment]]]:
    """A numbered contract, and instructions of every kind that may or may not fit it."""
    count = draw(st.integers(1, 6))
    lines = [f"{n}. {' '.join(draw(_WORDS))} end" for n in range(1, count + 1)]
    base = facts("base", draw(st.sampled_from(["", "Title\n\n"])) + "\n\n".join(lines))
    pairs = []
    for n in range(draw(st.integers(0, 3))):
        text = "old pay rent “due” x. [*] new\n\n9. Added words end\n\n(a) more"
        spots = st.integers(0, len(text) - 1)
        instructions = []
        for _ in range(draw(st.integers(1, 5))):
            old = draw(st.sampled_from([None, (4, 7), (8, 12), (13, 18), (22, 25)]))
            low = draw(spots)
            new = low, draw(st.integers(low + 1, len(text)))
            op = draw(
                st.sampled_from(
                    [
                        *("replace_clause", "delete_clause", "insert_clause"),
                        *("replace_text", "delete_text", "insert_text"),
                        *("replace_definition", "restate_agreement"),
                    ]
                )
            )
            instructions.append(
                Instruction(
                    op=op,
                    range=(0, 3),
                    target=draw(st.sampled_from(["1", "2", "3", "7", "9", None])),
                    position=draw(st.sampled_from([None, "after 1", "before 2", "end", "start"])),
                    term="pay" if op == "replace_definition" else None,
                    old=old if op != "insert_text" else None,
                    anchor=old if op == "insert_text" else None,
                    new=new,
                    everywhere=draw(st.booleans()),
                )
            )
        read = dataclasses.replace(
            read_amendment(text), instructions=tuple(instructions), range=(0, len(text))
        )
        pairs.append((facts(f"a{n}", text), read))
    return base, pairs


@given(cases())
@settings(max_examples=300, deadline=None)
def test_every_code_point_has_a_source(case: tuple[Facts, list[tuple[Facts, Amendment]]]) -> None:
    base, pairs = case
    texts = {base.doc: base.text} | {f.doc: f.text for f, _ in pairs}
    result = consolidate(base, pairs)
    check(result, texts)
    applied = {id(c.instruction) for c in result.changes}
    refused = {id(p.instruction) for p in result.problems}
    assert applied | refused == {id(i) for _, a in pairs for i in a.instructions}
    assert not applied & refused
    for s in result.segments:
        if s.doc is None:
            continue
        for a, b in ((s.start, s.end), (s.start, s.start + 1), ((s.start + s.end) // 2, s.end)):
            (source,) = result.origin(a, b)
            assert texts[source[0]][source[1] : source[2]] == result.text[a:b]
            found = result.locate(*source)
            assert found is not None
            assert result.text[slice(*found)] == result.text[a:b]
    carry_facts(base, pairs, result).check()


def test_long_contract_with_many_changes_is_fast() -> None:
    line = "{n}. The Supplier shall do the work numbered {n} with care and in good time. " * 2
    base = facts("base", "\n\n".join(line.format(n=n) for n in range(1, 1001)))
    assert len(base.text) > 150_000
    body = "\n\n".join(
        f'{n // 4}. In clause {n}, the words "good time. {n}." are replaced with "changed".'
        for n in range(4, 801, 4)
    )
    pair = amendment(body)
    start = time.perf_counter()
    result = consolidate(base, [pair])
    carry_facts(base, [pair], result)
    assert time.perf_counter() - start < 10
    assert len(result.changes) == 200


def test_a_named_sentence_is_always_respected():
    one = amendment('1. In the second sentence of clause 2.2, "4%" is replaced with "5%".')
    done = consolidate(facts("base", BASE), [one])
    assert done.text == BASE
    assert [p.code for p in done.problems] == ["old_wording_not_found"]


def test_an_instruction_waits_for_its_own_date():
    one = amendment(
        "1. Clause 2.1 is deleted effective 1 January 2030.\n\n2. Clause 2.2 is deleted."
    )
    done = consolidate(facts("base", BASE), [one], datetime.date(2022, 1, 1))
    assert [c.label for c in done.changes] == ["2.2"]
    assert [p.code for p in done.problems] == ["not_in_effect"]


def test_a_delayed_instruction_builds_on_the_wording_in_force_when_it_starts():
    base = facts("base", BASE)
    deferred = amendment(
        SECOND.removesuffix(".") + " effective 1 January 2030.\n\n2. Clause 2.2 is deleted."
    )
    middle = amendment(FIRST, "a2", "2 May 2025")
    pairs = [deferred, middle]
    before = consolidate(base, pairs, datetime.date(2029, 12, 31))
    assert [c.label for c in before.changes] == ["2.2", "2.1"]
    assert [p.reason for p in before.problems] == ["It takes effect on 2030-01-01"]
    for date in (datetime.date(2030, 1, 1), None):
        result = consolidate(base, pairs, date)
        assert not result.problems
        assert [c.doc for c in result.changes] == ["a1", "a2", "a1"]
        assert "within 60 days" in result.text
        assert result.changes[-1].before[0][0] == "a2"
        check(result, {f.doc: f.text for f, _ in pairs} | {"base": BASE})


def test_instructions_due_together_stay_in_the_order_given():
    base = facts("base", BASE)
    first = amendment(FIRST.removesuffix(".") + " effective 1 January 2030.")
    second = amendment(SECOND, "a2", "1 January 2030")
    result = consolidate(base, [first, second])
    assert not result.problems
    assert "within 60 days" in result.text


def test_a_delayed_instruction_still_needs_an_amendment_date():
    fact, read = amendment(FIRST.removesuffix(".") + " effective 1 January 2030.")
    pair = fact, dataclasses.replace(read, effective_date=None)
    result = consolidate(facts("base", BASE), [pair], datetime.date(2031, 1, 1))
    assert only(result).code == "no_effective_date"
    assert not result.changes


def test_clauses_added_after_the_same_clause_keep_their_order():
    new = 'New clause 2.2{0} is inserted after clause 2.2: "2.2{0} Clause {0}."'
    one = amendment("\n\n".join(f"{n}. " + new.format(x) for n, x in enumerate("AB", 1)))
    done = consolidate(facts("base", BASE), [one])
    assert not done.problems
    assert done.text.index("2.2A") < done.text.index("2.2B") < done.text.index("2.3 The")


def test_changes_after_an_unapplied_renumbering_carry_a_warning():
    first = amendment(
        "1. Clause 2.1 is deleted and the remaining clauses are renumbered accordingly.", "a1"
    )
    second = amendment("1. Clause 2.2 is deleted.", "a2")
    done = consolidate(facts("base", BASE), [first, second])
    assert [bool(c.notes) for c in done.changes] == [False, True]


def test_wording_used_twice_brings_its_duty_twice():
    duty = "The Customer shall pay tax."
    given, read = amendment(f'1. Clauses 2.1 and 2.3 are each deleted and replaced with: "{duty}"')
    start = given.text.index(duty)
    norm = Norm(id="n", start=start, end=start + len(duty), kind="obligation",
                bearer=(start, start + 12))  # fmt: skip
    pairs = [(dataclasses.replace(given, norms=(norm,)), read)]
    base = facts("base", BASE)
    done = consolidate(base, pairs)
    carried = carry_facts(base, pairs, done)
    assert len(carried.norms) == 2
    assert len({n.id for n in carried.norms}) == 2
    for n in carried.norms:
        assert carried.text[n.start : n.end] == duty
        assert n.bearer
        assert n.start == n.bearer[0]
