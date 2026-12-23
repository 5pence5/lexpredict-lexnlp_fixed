# SPDX-License-Identifier: MIT
import datetime
import re
from dataclasses import replace

from lexnext.graph import Clause, Deadline, Facts, ask, build_family

from .helpers import at, load, norm

AMENDMENT = """FIRST AMENDMENT TO SUPPLY AGREEMENT

This First Amendment is effective as of March 1, 2026 and amends the Supply Agreement dated \
September 1, 2025 between Corvane Marine Industries, Inc. and Tolland Castings LLC.

1. Section 3.2 of the Agreement is hereby deleted in its entirety and replaced with the following:

"Section 3.2 Seller shall notify Buyer in writing within one (1) day after learning of any delay."

2. In Section 8.2, the words "thirty (30) days" are replaced with "ten (10) days".

3. Section 77.1 of the Agreement is hereby deleted in its entirety.

Except as amended above, the Agreement remains in full force and effect.
"""


def amendment():
    text = AMENDMENT
    duty = "Seller shall notify Buyer in writing within one (1) day after learning of any delay"
    limit = at(text, "within one (1) day after learning of any delay")
    return Facts(
        doc="a1",
        text=text,
        norms=(
            norm(text, "n1", duty, bearer="Seller", action="notify Buyer in writing",
                 timing=["within one (1) day after learning of any delay"]),
        ),
        deadlines=(
            Deadline(id="d1", start=limit[0], end=limit[1], relation="within", value=1, unit="day"),
        ),
    )  # fmt: skip


def test_the_amended_contract_answers_and_traces_to_the_amendment():
    family = build_family(load("supply_ld"), [amendment()])
    text = family.graph.documents["supply_ld"]
    assert "within one (1) day" in text
    assert "within two (2) days after learning" not in text
    assert "more than ten (10) days late" in text

    effect = next(e for e in family.effects() if e.change.label == "3.2")
    assert [q.text for m in effect.before for q in m.deadlines] == [
        "within two (2) days after learning of any likely delay"
    ]
    (after,) = effect.after
    assert after.who == ("Tolland Castings LLC",)
    assert after.deadlines[0].text == "within one (1) day after learning of any delay"
    ((doc, start, end),) = family.source(after.quote)
    assert (doc, AMENDMENT[start:end]) == ("a1", after.quote.text)


def test_what_could_not_be_applied_is_reported():
    family = build_family(load("supply_ld"), [amendment()])
    (problem,) = family.problems
    assert problem.instruction.target == "77.1"
    failed = [n for n in family.graph.nodes("change") if not n.attrs["applied"]]
    assert len(failed) == 1
    assert failed[0].attrs["reason"]


def test_before_it_takes_effect_nothing_changes():
    base = load("supply_ld")
    family = build_family(base, [amendment()], as_of=datetime.date(2026, 2, 28))
    assert family.graph.documents["supply_ld"] == base.text
    assert not family.effects()
    assert len(family.problems) == 3


SECOND = """

IN WITNESS WHEREOF, the parties have signed.

SECOND AMENDMENT TO SUPPLY AGREEMENT

This Second Amendment is effective as of January 1, 2030 and amends the Supply Agreement dated \
September 1, 2025.

1. Section 3.2 of the Agreement is hereby deleted in its entirety.
"""


def test_two_amendments_in_one_file_keep_their_own_dates():
    base = load("supply_ld")
    both = Facts(doc="a1", text=AMENDMENT + SECOND)
    family = build_family(base, [both], as_of=datetime.date(2027, 1, 1))
    assert "within one (1) day" in family.graph.documents["supply_ld"]
    assert [p.code for p in family.problems if p.instruction.target == "3.2"] == ["not_in_effect"]


def test_reading_afresh_does_not_mix_up_clause_ids():
    def read(text):
        found = list(re.finditer(r"(?m)^(\d\.\d) [^\n]*", text))
        return Facts(
            doc="fresh",
            text=text,
            clauses=tuple(
                Clause(id=f"c{n}", start=m.start(), end=m.end(), label=m[1])
                for n, m in enumerate(found)
            ),
        )

    text = "SUPPLY AGREEMENT\n\n1.1 Alpha.\n\n1.2 Beta.\n\n1.3 Gamma.\n\n1.4 Delta.\n"
    base = replace(read(text), doc="base")
    change = Facts(
        doc="a1",
        text="AMENDMENT NO. 1\n\nThis Amendment amends the Supply Agreement.\n\n"
        "The parties agree as follows:\n\n1. Section 1.1 is deleted.\n\n"
        '2. In Section 1.3, "Gamma" is replaced with "Kappa".\n',
    )
    family = build_family(base, [change], read=read)
    clauses = {n.id: n.label for n in family.graph.nodes("clause")}
    changed = {c.label: c.clause for c in family.consolidated.changes}
    assert changed["1.1"] not in clauses
    assert clauses[changed["1.3"]] == "1.3"
    assert sorted(clauses.values()) == ["1.2", "1.3", "1.4"]


def test_words_that_were_replaced_are_no_place_to_check():
    family = build_family(load("supply_ld"), [amendment()])
    answer = ask(family.graph, "Which moonlit words amend Section 3.2 of the Agreement?")
    assert not answer
    assert {q.span.doc for q in answer.look_at} <= {"supply_ld"}
