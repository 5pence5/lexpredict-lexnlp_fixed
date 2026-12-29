# SPDX-License-Identifier: MIT
"""Which party a norm falls on. The judge here is a stand-in that says what it is told."""

import re

import pytest

from lexnext import Engine, Registry
from lexnext import extract as extract_all
from lexnext.extractors.obligations import extract
from lexnext.extractors.obligations.bearers import (
    MARKS,
    MOST_TOKENS,
    KnownParty,
    ModelJudge,
    find_bearers,
    mentions,
    points_only,
    with_actors,
    with_other_side,
)
from lexnext.extractors.obligations.neural import Guess
from lexnext.extractors.obligations.plugin import NormValue, ObligationExtractor
from lexnext.extractors.parties.plugin import PartyExtractor, PartyRecord
from lexnext.models import Tokens

ACME = KnownParty("Acme Ltd", ("Supplier", "the Supplier"))
BIRCH = KnownParty("Birch plc", ("Customer",))
PARTIES = [ACME, BIRCH]


class Says:
    """Gives the scores of each verb, or none for a verb it was not told about."""

    def __init__(self, **scores):
        self.told = scores

    def scores(self, text, parties, norms):
        rows = [self.told.get(n.verb.text, ()) for n in norms]
        return [dict(enumerate(row)) for row in rows]


def bearers(text, parties=PARTIES, **scores):
    norms = extract(text).norms
    found = find_bearers(text, parties, norms, Says(**scores))
    return {n.verb.text: b and (b.parties, b.named) for n, b in zip(norms, found, strict=True)}


def test_a_name_in_the_text_decides():
    text = "The Supplier shall deliver the Goods."
    assert bearers(text, deliver=(0.1, 0.9)) == {"deliver": (("Acme Ltd",), True)}


def test_a_longer_exact_name_beats_an_alias_inside_it():
    parties = [KnownParty("West plc", ("Bank",)), KnownParty("North Bank Ltd")]
    text = "North Bank Ltd shall pay. The Bank shall inspect. All goods shall be shipped."
    assert bearers(text, parties, pay=(0.99, 0.01), inspect=(0.01, 0.99), shipped=(0.2, 0.8)) == {
        "pay": (("North Bank Ltd",), True),
        "inspect": (("West plc",), True),
        "shipped": (("North Bank Ltd",), False),
    }


def test_the_model_cannot_decide_which_party_a_shared_role_names():
    class Unneeded:
        def scores(self, *args):
            pytest.fail("each name is either explicit or shared")

    text = "The Supplier shall sell. The Agent shall pay."
    parties = [KnownParty("Alpha", ("Supplier", "Agent")), KnownParty("Beta", ("the Agent",))]
    seller, payer = find_bearers(text, parties, extract(text).norms, Unneeded())
    assert seller.parties == ("Alpha",)
    assert payer is None


def test_the_model_decides_where_nobody_is_named():
    text = "The Fee shall be paid monthly."
    assert bearers(text, paid=(0.1, 0.9)) == {"paid": (("Birch plc",), False)}
    assert bearers(text, paid=(0.7, 0.9)) == {"paid": (("Acme Ltd", "Birch plc"), False)}
    assert bearers(text, paid=(0.2, 0.45)) == {"paid": (("Birch plc",), False)}
    assert bearers(text, paid=(0.2, 0.3)) == {"paid": None}
    assert bearers(text) == {"paid": None}


def test_you_is_the_same_party_everywhere():
    text = "You must pay the Fee. You must return the Goods. You must insure them."
    found = bearers(text, pay=(0.1, 0.9), **{"return": (0.6, 0.5)}, insure=(0.1, 0.8))
    assert set(found.values()) == {(("Birch plc",), False)}


def test_a_party_missing_from_the_first_vote_can_still_be_chosen():
    class Sparse:
        def scores(self, *args):
            return [{0: 0.1}, {1: 0.9}, {1: 0.9}]

    text = "You must pay the Fee. You must return the Goods. You must insure them."
    found = find_bearers(text, PARTIES, extract(text).norms, Sparse())
    assert [b.parties for b in found] == [("Birch plc",)] * 3


@pytest.mark.parametrize(
    "score",
    [{-1: 0.9}, {2: 0.9}, {1: float("nan")}, {0: float("inf")}, {0: -0.2}, {0: 1.1}],
)
def test_a_bad_party_or_score_is_never_a_vote(score):
    class Invalid:
        def scores(self, *args):
            return [score]

    text = "The Fee shall be paid."
    with pytest.raises(ValueError, match="bearer score"):
        find_bearers(text, PARTIES, extract(text).norms, Invalid())


@pytest.mark.parametrize("who", ["Each party", "Neither party", "The Parties", "Both parties"])
def test_every_party_of_two(who):
    found = bearers(f"{who} shall keep the terms secret.", keep=(0.1, 0.1))
    assert found == {"keep": (("Acme Ltd", "Birch plc"), True)}


def test_the_disclosing_party_is_not_every_party():
    found = bearers("The Disclosing Party shall mark the papers.", mark=(0.9, 0.2))
    assert found == {"mark": (("Acme Ltd",), False)}


def test_without_parties_nothing_is_said():
    assert bearers("You must pay.", parties=[], pay=()) == {"pay": None}


def test_names_are_marked_where_they_are_used():
    find = mentions(
        [*PARTIES, KnownParty("Third Ltd", ("Agent",)), KnownParty("X Ltd", ("Agent",))]
    )
    text = "Acme  Ltd and the customer; customer care; the Agent; Customers; Supplier"
    assert [(text[a:].split(maxsplit=1)[0].strip(";"), k) for a, k in find(text)] == [
        ("Acme", 0),
        ("customer", 1),
        ("Supplier", 0),
    ]
    assert mentions([KnownParty("")])("anything") == []


@pytest.mark.parametrize(
    ("words", "empty"),
    [("", True), ("You", True), ("it", True), ("such party", True), ("the Bank", False)],
)
def test_words_that_only_point(words, empty):
    assert points_only(words) is empty


class Words:
    """A stand-in for a loaded model: a token for each word, and the second party always."""

    def __init__(self):
        self.seen = []

    def tokenize(self, texts):
        out = []
        for number, text in enumerate(texts):
            hits = list(re.finditer(r"\[unused\d+\]|\S+", text))
            ids = [1000 + MARKS.index(m[0]) if m[0] in MARKS else 5 for m in hits]
            spans = [m.span() for m in hits]
            out.append(Tokens(number, (1, *ids, 2), ((0, 0), *spans, (0, 0))))
        return out

    def map(self, function, items):
        return [function(item) for item in items]

    def run(self, network, **inputs):
        if network == "bearers":
            [ids] = inputs["ids"]
            self.seen.append(ids)
            return [ids]
        marks = [inputs["hidden"][p] for p in inputs["party"]]
        return [[[0.9 if mark == 1001 else 0.1, 0.0] for mark in marks]]


def test_the_model_reads_the_parties_and_then_the_text():
    text = "The Fee shall be paid to the Supplier monthly."
    model = Words()
    norms = extract(text).norms
    assert ModelJudge(model).scores(text, PARTIES, norms) == [{0: 0.1, 1: 0.9}]
    [ids] = model.seen
    # start, a mark and three names each, stop, the text with a mark before "Supplier"
    assert [i for i in ids if i != 5] == [1, 1000, 1001, 2, 1000]


def test_long_contracts_are_read_in_pieces():
    text = "The Fee shall be paid monthly.\n" * 300
    model = Words()
    norms = extract(text).norms
    scores = ModelJudge(model).scores(text, PARTIES, norms)
    assert len(scores) == len(norms) == 300
    assert all(scores)
    assert len(model.seen) > 3
    assert max(map(len, model.seen)) <= MOST_TOKENS


def test_more_parties_than_the_model_can_take():
    many = [KnownParty(f"Company {k} Ltd") for k in range(30)]
    text = "The Fee shall be paid monthly."
    [scores] = ModelJudge(Words()).scores(text, many, extract(text).norms)
    assert len(scores) == len(MARKS)


class Whole:
    """A model that guesses "paid" and judges who pays."""

    judge = Says(paid=(0.1, 0.9), pay=(0.1, 0.9))

    def guess(self, text):
        return [Guess(0.9, "obligation", m.span()) for m in re.finditer("paid|pay", text)]


CONTRACT = (
    "This Agreement is made between Acme Ltd (the Supplier) and Birch plc (the Customer). "
    "The Fee shall be paid monthly. You must pay interest."
)


@pytest.mark.parametrize("beside", [True, False])
def test_through_the_core(beside):
    registry = Registry()
    registry.add_value("obligation.norm", NormValue)
    registry.add(ObligationExtractor(Whole()))
    if beside:
        registry.add_value("party.record", PartyRecord)
        registry.add(PartyExtractor())
    result = extract_all(CONTRACT, kinds=["obligation"], locale="en", engine=Engine(registry))
    assert [(x.value.actor, x.value.parties, x.value.parties_named) for x in result] == [
        ("Birch plc", ("Birch plc",), False),
        ("Birch plc", ("Birch plc",), False),
    ]


def test_the_rules_alone_say_nothing_about_parties():
    [found] = extract_all("The Supplier shall deliver.", kinds=["obligation"], locale="en")
    assert (found.value.parties, found.value.parties_named) == ((), None)


def names_after(text, parties=()):
    return [(p.name, p.names) for p in with_actors(parties, extract(text).norms)]


def test_actors_join_a_list_of_parties_that_is_too_short():
    text = (
        "The Beekeeper must keep records. The council may inspect the hives. "
        "The council must give notice. A visitor must wear a veil. You must pay the fee. "
        "Each party shall keep this secret."
    )
    assert names_after(text) == [("council", ()), ("Beekeeper", ())]
    assert names_after(text, [ACME])[0] == ("Acme Ltd", ACME.names)
    assert with_actors(PARTIES, extract(text).norms) == PARTIES


def test_a_shorter_form_is_another_name_of_the_same_party():
    state = KnownParty("Commonwealth of Australia")
    text = "The Commonwealth shall pay the State. The State shall build the road."
    assert names_after(text, [state]) == [
        ("Commonwealth of Australia", ("Commonwealth",)),
        ("State", ()),
    ]


def test_actors_of_two_kinds_are_not_one_party():
    assert names_after("The Seller or the Buyer shall pay. The goods, if any, must arrive.") == []


@pytest.mark.parametrize("who", ["Each party", "The Parties", "All parties"])
def test_every_party_of_three(who):
    parties = [*PARTIES, KnownParty("Cedar LLP", ("Guarantor",))]
    found = bearers(f"{who} shall keep the terms secret.", parties, keep=(0.9, 0.1, 0.1))
    assert found == {"keep": (("Acme Ltd", "Birch plc", "Cedar LLP"), True)}


def test_two_names_joined_are_both():
    parties = [*PARTIES, KnownParty("Cedar LLP", ("Guarantor",))]
    found = bearers("The Supplier and the Guarantor shall pay.", parties, pay=(0.9, 0.1, 0.1))
    assert found == {"pay": (("Acme Ltd", "Cedar LLP"), True)}


OPENING = (
    "This Agreement is between Acme Ltd, party of the first part, and Birch plc, "
    "party of the second part. "
)


@pytest.mark.parametrize("who", ["The party of the second part", "The second party"])
def test_the_party_of_the_second_part(who):
    assert bearers(f"{OPENING}{who} shall pay the rent.", pay=(0.9, 0.1)) == {
        "pay": (("Birch plc",), True)
    }


def test_a_person_who_is_not_in_the_list_is_given_in_the_words_of_the_text():
    found = bearers("The Harbour Inspector shall open the gates.", open=(0.6, 0.2))
    assert found == {"open": (("Harbour Inspector",), True)}


def owed(text, parties=PARTIES, **scores):
    norms = extract(text).norms
    found = find_bearers(text, parties, norms, Says(**scores))
    done = with_other_side(text, parties, norms, found)
    return {n.verb.text: b and b.owed_to for n, b in zip(norms, done, strict=True)}


def test_to_whom_is_the_other_party_of_two():
    text = "The Supplier shall deliver the Goods. The Customer shall pay."
    assert owed(text) == {"deliver": ("Birch plc",), "pay": ("Acme Ltd",)}


def test_a_duty_of_both_is_owed_to_both():
    assert owed("Each party shall keep the terms secret.") == {"keep": ("Acme Ltd", "Birch plc")}


def test_among_three_parties_the_named_one_comes_first():
    parties = [*PARTIES, KnownParty("Cedar LLP", ("Guarantor",))]
    text = "The Supplier shall give the Guarantor a copy."
    assert owed(text, parties) == {"give": ("Cedar LLP",)}


def test_among_three_parties_it_is_the_one_with_duties():
    parties = [*PARTIES, KnownParty("Cedar LLP", ("Guarantor",))]
    text = "The Supplier shall deliver the Goods. The Customer shall pay."
    assert owed(text, parties) == {"deliver": ("Birch plc",), "pay": ("Acme Ltd",)}


def test_nobody_known_is_owed_nothing():
    assert owed("The Fee shall be paid.") == {"paid": None}
