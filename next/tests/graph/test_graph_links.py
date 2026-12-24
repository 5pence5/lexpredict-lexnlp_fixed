# SPDX-License-Identifier: MIT
import gc
import json
import time
from dataclasses import replace

import pytest

import lexnext
from lexnext.graph import (
    Amount,
    ContractGraph,
    Deadline,
    Facts,
    Norm,
    Reference,
    Term,
    ask,
    build_graph,
    facts_from_result,
    to_markdown,
)

from .helpers import GOLD, at, clause, load, norm, party
from .score_links import score


def links(graph, kind):
    return {(e.source, e.target) for e in graph.edges(kind)}


# Floors a little under the scores of the day, on the contracts used for tuning.
@pytest.mark.parametrize(
    ("kind", "floor"),
    [("bound", 0.98), ("due", 0.95), ("amount", 0.95), ("on_breach:shown", 0.93),
     # .85 until doubtful links stopped counting as certain. They are still in "shown".
     ("on_breach:specific", 0.8),
     ("overrides", 0.9), ("limits", 0.9)],
)  # fmt: skip
def test_tuning_contracts_stay_linked(kind, floor):
    dev = json.loads((GOLD / "split.json").read_text(encoding="utf-8"))["dev"]
    assert score(dev)[kind][2] >= floor


def test_it_means_the_party_in_the_condition():
    text = "Acme Ltd and Bolt Ltd agree. If Acme fails to deliver, it shall refund Bolt."
    facts = Facts(
        doc="d",
        text=text,
        parties=(party(text, "a", "Acme Ltd", "Acme"), party(text, "b", "Bolt Ltd", "Bolt")),
        norms=(
            norm(text, "n", "If Acme fails to deliver, it shall refund Bolt", bearer="it ",
                 conditions=["If Acme fails to deliver"]),
        ),
    )  # fmt: skip
    assert links(build_graph(facts), "bound") == {("n", "a")}


def test_a_partys_staff_are_not_the_party():
    text = "Acme Ltd agrees. Acme's employees shall wear badges."
    facts = Facts(
        doc="d",
        text=text,
        parties=(party(text, "a", "Acme Ltd", "Acme"),),
        norms=(norm(text, "n", "Acme's employees shall wear badges", bearer="Acme's employees"),),
    )
    assert not links(build_graph(facts), "bound")


def test_a_name_shared_by_two_parties_binds_neither():
    text = "Halden One Ltd and Halden Two Ltd agree. Halden shall pay."
    facts = Facts(
        doc="d",
        text=text,
        parties=(
            party(text, "a", "Halden One Ltd", "Halden"),
            party(text, "b", "Halden Two Ltd", "Halden"),
        ),
        norms=(norm(text, "n", "Halden shall pay", bearer="Halden"),),
    )
    assert not links(build_graph(facts), "bound")


def test_notwithstanding_and_subject_to_point_opposite_ways():
    text = "1 Pay. 2 Notwithstanding clause 1, wait. 3 Subject to clause 1, act."
    refs = [at(text, "clause 1"), at(text, "clause 1", 45)]
    facts = Facts(
        doc="d",
        text=text,
        clauses=(
            clause(text, "1", "1 Pay."),
            clause(text, "2", "2 Notwithstanding clause 1, wait."),
            clause(text, "3", "3 Subject to clause 1, act."),
        ),
        references=tuple(
            Reference(id=f"r{i}", start=s, end=e, targets=("c1",)) for i, (s, e) in enumerate(refs)
        ),
    )
    assert links(build_graph(facts), "overrides") == {("c2", "c1"), ("c1", "c3")}


def breaches(text, norms, **rest):
    """Return the failure links in a short contract between Orla Ltd and Pike Ltd."""
    return links(build_graph(contract(text, norms, **rest)), "on_breach")


def contract(text, norms, *, clauses=(), terms=(), refs=(), amounts=(), shared=None):
    full = "Orla Ltd and Pike Ltd agree. " + text
    return Facts(
        doc="d",
        text=full,
        parties=(party(full, "o", "Orla Ltd", "Orla"), party(full, "p", "Pike Ltd", "Pike")),
        clauses=tuple(clause(full, *c) for c in clauses),
        terms=tuple(
            Term(
                id=f"t{i}",
                start=at(full, quote)[0],
                end=at(full, quote)[1],
                term=name,
                uses=(at(full, name, at(full, quote)[1]),),
            )
            for i, (name, quote) in enumerate(terms)
        ),
        references=tuple(
            Reference(
                id=f"r{i}", start=at(full, quote)[0], end=at(full, quote)[1], targets=(target,)
            )
            for i, (quote, target) in enumerate(refs)
        ),
        norms=tuple(
            replace(norm(full, name, quote, **rest), conditions=(at(full, shared),))
            if shared and name.endswith("-credit")
            else norm(full, name, quote, **rest)
            for name, quote, rest in norms
        ),
        amounts=tuple(
            Amount(id=name, start=at(full, quote)[0], end=at(full, quote)[1], **rest)
            for name, quote, rest in amounts
        ),
    )


def duty(name, quote, bearer, **rest):
    return (name, quote, {"bearer": bearer, **rest})


def test_a_defined_event_leads_to_the_failures_its_clause_lists():
    text = (
        '1 "Trigger Event" means anything set out in clause 4. '
        "2 Pike shall pay the hire charge monthly. "
        "3 Pike shall insure the crane. Orla shall service the crane. "
        "4 The events are: (a) Pike has not paid the hire charge; "
        "(b) clause 3 is breached by Pike. "
        "5 If a Trigger Event occurs, Orla may collect the crane."
    )
    found = breaches(
        text,
        [
            duty("pay", "Pike shall pay the hire charge monthly", "Pike",
                 action="pay the hire charge"),
            duty("insure", "Pike shall insure the crane", "Pike", action="insure the crane"),
            duty("service", "Orla shall service the crane", "Orla", action="service the crane"),
            duty("collect", "If a Trigger Event occurs, Orla may collect the crane", "Orla",
                 kind="permission", conditions=["If a Trigger Event occurs"]),
        ],
        clauses=[
            ("2", "2 Pike shall pay the hire charge monthly."),
            ("3", "3 Pike shall insure the crane. Orla shall service the crane."),
            ("4", "4 The events are: (a) Pike has not paid the hire charge; "
                  "(b) clause 3 is breached by Pike."),
            ("4a", "(a) Pike has not paid the hire charge;", "c4"),
            ("4b", "(b) clause 3 is breached by Pike.", "c4"),
            ("5", "5 If a Trigger Event occurs, Orla may collect the crane."),
        ],
        terms=[("Trigger Event", '"Trigger Event" means anything set out in clause 4.')],
        refs=[("clause 4", "c4"), ("clause 3", "c3")],
    )  # fmt: skip
    assert found == {("pay", "collect"), ("insure", "collect")}


def test_each_failure_in_a_list_is_linked_on_its_own():
    condition = "If Pike (i) has not paid the toll or (ii) fails to clean the barge"
    found = breaches(
        "Pike shall pay the toll. Pike shall clean the barge. Pike shall wear a hat. "
        f"{condition}, Orla may end the hire.",
        [
            duty("pay", "Pike shall pay the toll", "Pike", action="pay the toll"),
            duty("clean", "Pike shall clean the barge", "Pike", action="clean the barge"),
            duty("hat", "Pike shall wear a hat", "Pike", action="wear a hat"),
            duty("end", f"{condition}, Orla may end the hire", "Orla", kind="permission",
                 conditions=[condition]),
        ],
    )  # fmt: skip
    assert found == {("pay", "end"), ("clean", "end")}


@pytest.mark.parametrize(
    "condition",
    ["If any amount is outstanding for ten days", "If a payment is more than a week late",
     "Whenever money due remains unpaid"],
)  # fmt: skip
def test_late_money_of_any_kind_reaches_every_payment_but_nothing_else(condition):
    found = breaches(
        "Pike shall pay the entry fee. Pike must top up the deposit. Pike shall not pay staff in "
        f"cash. Pike shall paint the hull. Orla shall pay the crew. {condition}, Pike shall pay "
        "interest.",
        [
            duty("fee", "Pike shall pay the entry fee", "Pike", action="pay the entry fee"),
            duty("top", "Pike must top up the deposit", "Pike", action="top up the deposit"),
            duty("cash", "Pike shall not pay staff in cash", "Pike", kind="prohibition",
                 action="pay staff in cash"),
            duty("paint", "Pike shall paint the hull", "Pike", action="paint the hull"),
            duty("crew", "Orla shall pay the crew", "Orla", action="pay the crew"),
            duty("interest", f"{condition}, Pike shall pay interest", "Pike",
                 action="pay interest", conditions=[condition]),
        ],
    )  # fmt: skip
    assert found == {("fee", "interest"), ("top", "interest")}


@pytest.mark.parametrize(
    "condition",
    ["If it does not", "If it has not", "If no sample is sent and none is offered",
     "Until Pike has done so"],
)  # fmt: skip
def test_a_bare_not_points_to_the_duty_before(condition):
    found = breaches(
        "1 Terms. 1.1 Orla shall sweep the yard. 1.2 Pike shall send a sample. "
        f"1.3 {condition}, Orla may stop work.",
        [
            duty("sweep", "Orla shall sweep the yard", "Orla", action="sweep the yard"),
            duty("sample", "Pike shall send a sample", "Pike", action="send a sample"),
            duty("stop", f"{condition}, Orla may stop work", "Orla", kind="permission",
                 action="stop work", conditions=[condition]),
        ],
        clauses=[
            ("1", "1 Terms. 1.1 Orla shall sweep the yard. 1.2 Pike shall send a sample. "
                  f"1.3 {condition}, Orla may stop work."),
            ("1.1", "1.1 Orla shall sweep the yard.", "c1"),
            ("1.2", "1.2 Pike shall send a sample.", "c1"),
            ("1.3", f"1.3 {condition}, Orla may stop work.", "c1"),
        ],
    )  # fmt: skip
    assert found == {("sample", "stop")}


def test_a_price_for_each_time_a_banned_act_is_done():
    found = breaches(
        "1 Pike shall not moor boats overnight. Pike shall lock the gate. "
        "On each occasion boats are moored overnight, Pike shall pay Orla £80.",
        [
            duty("moor", "Pike shall not moor boats overnight", "Pike", kind="prohibition",
                 action="moor boats overnight"),
            duty("lock", "Pike shall lock the gate", "Pike", action="lock the gate"),
            duty("fine", "On each occasion boats are moored overnight, Pike shall pay Orla £80",
                 "Pike", action="pay Orla £80",
                 conditions=["On each occasion boats are moored overnight"]),
        ],
        clauses=[
            ("1", "1 Pike shall not moor boats overnight. Pike shall lock the gate. On each "
                  "occasion boats are moored overnight, Pike shall pay Orla £80."),
        ],
    )  # fmt: skip
    assert found == {("moor", "fine")}


def test_a_price_for_each_thing_done_as_agreed_is_not_a_remedy():
    found = breaches(
        "1 Pike shall not resell tickets. For each guest who attends, Orla shall pay Pike £5.",
        [
            duty("resell", "Pike shall not resell tickets", "Pike", kind="prohibition",
                 action="resell tickets"),
            duty("fee", "For each guest who attends, Orla shall pay Pike £5", "Orla",
                 action="pay Pike £5", conditions=["For each guest who attends"]),
        ],
        clauses=[
            ("1", "1 Pike shall not resell tickets. For each guest who attends, "
                  "Orla shall pay Pike £5."),
        ],
    )  # fmt: skip
    assert not found


def test_the_second_half_of_a_remedy_shares_the_failure_of_the_first():
    found = breaches(
        "Pike shall trim the hedge. If Pike fails to trim the hedge, Orla may hire a gardener and "
        "Pike shall refund the expense. Pike shall pay the water costs.",
        [
            duty("trim", "Pike shall trim the hedge", "Pike", action="trim the hedge"),
            duty("hire", "If Pike fails to trim the hedge, Orla may hire a gardener", "Orla",
                 kind="permission", conditions=["If Pike fails to trim the hedge"]),
            duty("refund", "Pike shall refund the expense", "Pike", action="refund the expense"),
            duty("water", "Pike shall pay the water costs", "Pike", action="pay the water costs"),
        ],
    )  # fmt: skip
    assert found == {("trim", "hire"), ("trim", "refund")}


def test_not_having_agreed_is_not_a_failure():
    condition = "If they have not agreed the price by May"
    found = breaches(
        f"Pike shall tell Orla the price. {condition}, Orla may appoint a valuer.",
        [
            duty("tell", "Pike shall tell Orla the price", "Pike", action="tell Orla the price"),
            duty("valuer", f"{condition}, Orla may appoint a valuer", "Orla", kind="permission",
                 conditions=[condition]),
        ],
    )  # fmt: skip
    assert not found


def test_nobody_breaks_a_right_they_never_had():
    found = breaches(
        "Pike is not entitled to a refund. Pike shall feed the horse. "
        "If Pike commits a material breach, Orla may end this deal.",
        [
            duty("refund", "Pike is not entitled to a refund", "Pike", kind="prohibition"),
            duty("feed", "Pike shall feed the horse", "Pike", action="feed the horse"),
            duty("end", "If Pike commits a material breach, Orla may end this deal", "Orla",
                 kind="permission", conditions=["If Pike commits a material breach"]),
        ],
    )  # fmt: skip
    assert found == {("feed", "end")}


def test_either_of_them_means_the_two_just_named():
    text = (
        "Orla Ltd, Pike Ltd and Quay Ltd agree. "
        "If Orla and Pike disagree, either of them may call an expert."
    )
    facts = Facts(
        doc="d",
        text=text,
        parties=(
            party(text, "o", "Orla Ltd", "Orla"),
            party(text, "p", "Pike Ltd", "Pike"),
            party(text, "q", "Quay Ltd", "Quay"),
        ),
        norms=(
            norm(text, "n", "If Orla and Pike disagree, either of them may call an expert",
                 kind="permission", bearer="either of them",
                 conditions=["If Orla and Pike disagree"]),
        ),
    )  # fmt: skip
    assert links(build_graph(facts), "bound") == {("n", "o"), ("n", "p")}


def two_steps(condition, *, first="Pike shall mow the lawn", kind="permission"):
    """Link "Pike shall mow the lawn" and what follows, with a duty of Orla's before both."""
    rest = f"{condition}, Orla may hire a gardener"
    return breaches(
        f"1 Orla shall trim the hedge. 2 {first} by noon. {rest}.",
        [
            duty("hedge", "Orla shall trim the hedge", "Orla", action="trim the hedge"),
            duty("lawn", f"{first} by noon", "Pike", timing=["by noon"]),
            duty("hire", rest, "Orla", kind=kind, conditions=[condition]),
        ],
        clauses=[
            ("1", "1 Orla shall trim the hedge."),
            ("2", f"2 {first} by noon. {rest}."),
        ],
    )


@pytest.mark.parametrize(
    "condition",
    ["If Pike hasn't", "If the lawn isn't mown", "If the lawn is still not mown at dusk",
     "If the lawn hasn\u2019t been mown by then", "If the mowing falls short of that standard",
     "For each hour of delay", "Where the delay exceeds two hours", "If Pike misses it"],
)  # fmt: skip
def test_short_and_indirect_words_for_a_failure(condition):
    assert ("lawn", "hire") in two_steps(condition)
    assert ("hedge", "hire") not in two_steps(condition)


@pytest.mark.parametrize(
    "condition", ["If Pike asks", "If Orla agrees", "If more than two hours remain"]
)
def test_a_plain_condition_is_no_failure(condition):
    assert not two_steps(condition)


@pytest.mark.parametrize(
    ("bearer", "bound"),
    [("Neither side", {"o", "p"}), ("Either side", {"o", "p"}), ("Host Party", {"o", "p"}),
     ("the holder of the Shared Data", {"o", "p"}), ("the holder of the permit", set())],
)  # fmt: skip
def test_who_is_bound_without_a_name(bearer, bound):
    facts = contract(
        "Host Party means, for each visit, the party named as host in the diary. "
        f"Shared Data means the readings that either party takes. {bearer} may leave early.",
        [duty("n", f"{bearer} may leave early", bearer, kind="permission")],
        terms=[
            (name, quote)
            for name, quote in (
                ("Host Party", "Host Party means, for each visit, the party named as host"),
                ("Shared Data", "Shared Data means the readings that either party takes"),
            )
            if name in bearer
        ],
    )  # fmt: skip
    assert {who for _, who in links(build_graph(facts), "bound")} == bound


def test_our_guest_is_not_us():
    text = "Orla Ltd (we, our) and Pike Ltd (you) agree. You must be quiet near our guest."
    start = text.index("our guest")
    facts = Facts(
        doc="d",
        text=text,
        parties=(
            replace(party(text, "o", "Orla Ltd", "we", "our"), mentions=((start, start + 3),)),
            party(text, "p", "Pike Ltd", "You"),
        ),
        norms=(
            norm(text, "quiet", "You must be quiet", bearer="You"),
            norm(text, "guest", "our guest", bearer="our guest"),
        ),
    )
    assert links(build_graph(facts), "bound") == {("quiet", "p")}


@pytest.mark.parametrize(
    "late",
    ["Late amounts", "Any fee that is paid after its due date", "All overdue sums",
     "Any payment not made on its due date", "Payments that Pike makes late"],
)  # fmt: skip
def test_late_sums_in_any_word_order(late):
    found = breaches(
        f"Pike shall pay the entry fee. Pike shall sweep the hall. {late} bear interest at 4%.",
        [
            duty("fee", "Pike shall pay the entry fee", "Pike", action="pay the entry fee"),
            duty("sweep", "Pike shall sweep the hall", "Pike", action="sweep the hall"),
            ("interest", f"{late} bear interest at 4%", {"conditions": [late]}),
        ],
    )
    assert found == {("fee", "interest")}


def test_late_by_so_many_days_means_the_money_when_the_remedy_ends_on_payment():
    condition = "If Pike is over ten days late"
    found = breaches(
        f"Pike shall pay the toll. Pike shall wash the van. {condition}, Orla may keep the van "
        "until the toll has been paid.",
        [
            duty("toll", "Pike shall pay the toll", "Pike", action="pay the toll"),
            duty("wash", "Pike shall wash the van", "Pike", action="wash the van"),
            duty("keep", f"{condition}, Orla may keep the van until the toll has been paid",
                 "Orla", kind="permission", conditions=[condition]),
        ],
    )  # fmt: skip
    assert found == {("toll", "keep")}


def test_an_event_defined_by_the_list_itself_is_followed():
    listing = (
        'Each of these is a "Lapse Event": (a) Pike does not renew the permit; '
        "(b) Pike fails to feed the horses."
    )
    found = breaches(
        f"1 Pike shall renew the permit. Pike shall feed the horses. Pike shall wear boots. "
        f"2 {listing} 3 Upon a Lapse Event, Orla may take back the stable.",
        [
            duty("permit", "Pike shall renew the permit", "Pike", action="renew the permit"),
            duty("feed", "Pike shall feed the horses", "Pike", action="feed the horses"),
            duty("boots", "Pike shall wear boots", "Pike", action="wear boots"),
            duty("take", "Upon a Lapse Event, Orla may take back the stable", "Orla",
                 kind="permission", conditions=["Upon a Lapse Event"]),
        ],
        clauses=[
            ("2", f"2 {listing}"),
            ("2a", "(a) Pike does not renew the permit;", "c2"),
            ("2b", "(b) Pike fails to feed the horses.", "c2"),
        ],
        terms=[("Lapse Event", listing)],
    )  # fmt: skip
    assert found == {("permit", "take"), ("feed", "take")}


@pytest.mark.parametrize(
    ("condition", "kind"),
    [("If a boat docks without the flag required by clause 1", "permission"),
     ("that is not flagged as clause 1 requires", "exemption"),
     ("who breaks clause 1", "obligation")],
)  # fmt: skip
def test_a_failure_measured_by_a_clause(condition, kind):
    found = breaches(
        "1 Pike shall fly a flag. 2 Pike shall paint the dock. "
        f"3 Orla is free of the charge {condition}.",
        [
            duty("flag", "Pike shall fly a flag", "Pike", action="fly a flag"),
            duty("paint", "Pike shall paint the dock", "Pike", action="paint the dock"),
            duty("free", f"Orla is free of the charge {condition}", "Orla", kind=kind,
                 conditions=[condition]),
        ],
        clauses=[
            ("1", "1 Pike shall fly a flag."),
            ("2", "2 Pike shall paint the dock."),
            ("3", f"3 Orla is free of the charge {condition}."),
        ],
        refs=[(condition[condition.index("clause 1"):][:8], "c1")],
    )  # fmt: skip
    assert found == {("flag", "free")}


def test_this_article_means_the_whole_of_it():
    text = (
        "ARTICLE 2 2.1 Pike shall hold a licence. 2.2 If Pike is found without the licence "
        "required by this Article, Orla may close the bar."
    )
    condition = "If Pike is found without the licence required by this Article"
    found = breaches(
        f"1 Pike shall sweep. {text}",
        [
            duty("sweep", "Pike shall sweep", "Pike"),
            duty("licence", "Pike shall hold a licence", "Pike"),
            duty("close", f"{condition}, Orla may close the bar", "Orla", kind="permission",
                 conditions=[condition]),
        ],
        clauses=[
            ("1", "1 Pike shall sweep."),
            ("2", text),
            ("2.1", "2.1 Pike shall hold a licence.", "c2"),
            ("2.2", text[text.index("2.2") :], "c2"),
        ],
    )  # fmt: skip
    assert found == {("licence", "close")}


def test_a_missed_standard_leads_to_the_clause_that_sets_it():
    table = "9 Targets. Pike shall answer calls in a minute. Pike shall clean the lift daily."
    found = breaches(
        '1 "Target" means a level of service set in clause 9. 2 Pike shall report on the lift. '
        f"3 If Pike misses a Target twice, Orla may leave. {table}",
        [
            duty("report", "Pike shall report on the lift", "Pike"),
            duty("leave", "If Pike misses a Target twice, Orla may leave", "Orla",
                 kind="permission", conditions=["If Pike misses a Target twice"]),
            duty("calls", "Pike shall answer calls in a minute", "Pike"),
            duty("lift", "Pike shall clean the lift daily", "Pike"),
        ],
        clauses=[
            ("2", "2 Pike shall report on the lift."),
            ("3", "3 If Pike misses a Target twice, Orla may leave."),
            ("9", table),
        ],
        terms=[("Target", '"Target" means a level of service set in clause 9.')],
        refs=[("clause 9", "c9")],
    )  # fmt: skip
    assert found == {("calls", "leave"), ("lift", "leave")}


def test_a_table_row_joins_its_credit_to_its_own_standard():
    text = (
        "Pike shall meet each level and give the credit whenever it misses one. "
        "1 Open by eight | £5 per hour 2 Close by ten | £9 per hour"
    )
    found = breaches(
        text,
        [
            duty("open", "Open by eight", None),
            ("open-credit", "£5 per hour", {}),
            duty("close", "Close by ten", None),
            ("close-credit", "£9 per hour", {}),
        ],
        clauses=[("1", "1 Open by eight | £5 per hour"), ("2", "2 Close by ten | £9 per hour")],
        shared="whenever it misses one",
    )
    assert found == {("open", "open-credit"), ("close", "close-credit")}


def test_the_next_sentence_carries_the_remedy_on():
    condition = "If Pike fails to bring the tent"
    found = breaches(
        f"1 Pike shall bring the tent. Pike shall sing. {condition}, Orla may cancel. "
        "The fee must then be returned to Orla. Pike must smile.",
        [
            duty("tent", "Pike shall bring the tent", "Pike"),
            duty("sing", "Pike shall sing", "Pike"),
            duty("cancel", f"{condition}, Orla may cancel", "Orla", kind="permission",
                 conditions=[condition]),
            ("fee", "The fee must then be returned to Orla", {}),
            duty("smile", "Pike must smile", "Pike"),
        ],
        clauses=[
            ("1", f"1 Pike shall bring the tent. Pike shall sing. {condition}, Orla may cancel. "
                  "The fee must then be returned to Orla. Pike must smile."),
        ],
    )  # fmt: skip
    assert found == {("tent", "cancel"), ("tent", "fee")}


def test_an_option_not_taken_up_in_time_is_no_breach():
    condition = "If Pike does not ask in that time"
    text = (
        "1 Terms. 1.1 Pike shall log each visit within a day. "
        f"1.2 Pike may ask for a key within a week. 1.3 {condition}, Orla may sell the key."
    )
    found = breaches(
        text,
        [
            duty("log", "Pike shall log each visit within a day", "Pike", timing=["within a day"]),
            duty("ask", "Pike may ask for a key within a week", "Pike", kind="permission",
                 timing=["within a week"]),
            duty("sell", f"{condition}, Orla may sell the key", "Orla", kind="permission",
                 conditions=[condition]),
        ],
        clauses=[
            ("1", text),
            ("1.1", "1.1 Pike shall log each visit within a day.", "c1"),
            ("1.2", "1.2 Pike may ask for a key within a week.", "c1"),
            ("1.3", f"1.3 {condition}, Orla may sell the key.", "c1"),
        ],
    )  # fmt: skip
    assert not found


def test_a_cap_in_plain_words_reaches_a_price_cut_but_not_what_it_spares():
    text = (
        "1 Pike shall bake daily. If Pike fails to bake, Pike must knock £9 off the bill. "
        "2 Pike shall guard the till. If Pike fails to guard the till, Pike shall pay Orla £50. "
        "3 Pike never has to pay Orla more than £900, except under clause 2."
    )
    facts = contract(
        text,
        [
            duty("bake", "Pike shall bake daily", "Pike"),
            duty("knock", "If Pike fails to bake, Pike must knock £9 off the bill", "Pike",
                 conditions=["If Pike fails to bake"]),
            duty("guard", "Pike shall guard the till", "Pike"),
            duty("fine", "If Pike fails to guard the till, Pike shall pay Orla £50", "Pike",
                 conditions=["If Pike fails to guard the till"]),
            duty("cap", "Pike never has to pay Orla more than £900, except under clause 2",
                 "Pike", kind="exemption", exceptions=["except under clause 2"]),
        ],
        clauses=[
            ("1", text[: text.index("2 Pike")].strip()),
            ("2", text[text.index("2 Pike") : text.index("3 Pike")].strip()),
            ("3", text[text.index("3 Pike") :]),
        ],
        refs=[("clause 2", "c2")],
        amounts=[("most", "£900", {"kind": "cap", "value": "900", "currency": "GBP"})],
    )  # fmt: skip
    assert links(build_graph(facts), "limits") == {("most", "knock")}


# -- remedies that nothing could be tied to --------------------------------------


def adrift():
    """Build a contract with a remedy for a failure that no duty mentions."""
    condition = "If Pike neglects the orchard"
    return contract(
        f"1 Pike shall keep bees. Orla shall buy honey. 2 {condition}, Orla may plant vines.",
        [
            duty("bees", "Pike shall keep bees", "Pike"),
            duty("honey", "Orla shall buy honey", "Orla"),
            duty("vines", f"{condition}, Orla may plant vines", "Orla", kind="permission",
                 conditions=[condition]),
        ],
        clauses=[("1", "1 Pike shall keep bees. Orla shall buy honey.")],
    )  # fmt: skip


def test_a_remedy_with_no_known_cause_is_marked():
    graph = build_graph(adrift())
    assert not links(graph, "on_breach")
    assert {n.id for n in graph.nodes("duty") if n.attrs.get("unlinked")} == {"vines"}
    assert graph.node("vines").attrs["at_fault"] == ("p",)
    assert ContractGraph.from_json(graph.to_json()).to_dict() == graph.to_dict()


def test_a_judge_may_name_the_duty_and_sees_only_literal_words():
    asked = []

    def judge(passage, candidates):
        asked.append((passage, candidates))
        return ["bees"]

    facts = adrift()
    graph = build_graph(facts, judge=judge)
    ((passage, candidates),) = asked
    assert (passage.remedy, passage.quote, passage.at_fault) == (
        "vines", "If Pike neglects the orchard", ("p",),
    )  # fmt: skip
    assert [(c.duty, c.quote, c.clause, c.parties) for c in candidates] == [
        ("bees", "Pike shall keep bees", "1", ("p",))
    ]
    (edge,) = graph.edges("on_breach")
    assert (edge.source, edge.rule, edge.confidence) == ("bees", "judge", 0.6)
    assert edge.attrs["scope"] == "duty"
    assert "unlinked" not in graph.node("vines").attrs


def test_a_judge_is_not_asked_about_what_the_rules_have_linked():
    def judge(passage, candidates):
        raise AssertionError(passage)

    condition = "If Pike fails to keep bees"
    facts = contract(
        f"Pike shall keep bees. {condition}, Orla may leave.",
        [
            duty("bees", "Pike shall keep bees", "Pike"),
            duty("leave", f"{condition}, Orla may leave", "Orla", kind="permission",
                 conditions=[condition]),
        ],
    )  # fmt: skip
    assert links(build_graph(facts, judge=judge), "on_breach") == {("bees", "leave")}


def test_a_judge_that_finds_nothing_leaves_the_mark_and_one_that_invents_is_refused():
    assert build_graph(adrift(), judge=lambda *_: []).node("vines").attrs["unlinked"]
    for invented in ("nowhere", "honey"):  # honey is the other party's duty
        with pytest.raises(ValueError, match=invented):
            build_graph(adrift(), judge=lambda *_, name=invented: [name])


def test_every_link_from_the_text_has_evidence():
    graph = build_graph(load("services_uk"))
    for kind in ("due", "amount", "on_breach", "overrides", "limits", "refers_to"):
        for edge in graph.edges(kind):
            assert edge.evidence, edge


def test_cost_grows_with_length_not_its_square():
    base = load("services_uk")

    def copies(count):
        data = base.to_dict()
        out = {k: [] for k in ("clauses", "terms", "references", "norms", "deadlines", "amounts")}
        for i in range(count):
            shift = i * len(base.text)
            for name, items in out.items():
                for raw in data[name]:
                    items.append(_moved(raw, shift, i))
        return Facts.from_dict(
            {"doc": "d", "text": base.text * count, "parties": data["parties"], **out}
        )

    times = []
    for count in (4, 16):
        facts = copies(count)
        best = float("inf")
        for _ in range(3):  # a busy machine can only make a run slower, so the best one counts
            start = time.perf_counter()
            build_graph(facts)
            best = min(best, time.perf_counter() - start)
        times.append(best)
    assert times[1] < times[0] * 4 * 4  # four times the text; allow for noise and shared words


def _moved(value, shift, number, key=""):
    if isinstance(value, dict):
        return {k: _moved(v, shift, number, k) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_moved(v, shift, number, key) for v in value]
    if isinstance(value, str) and key in ("id", "parent", "targets"):
        return f"{value}#{number}"
    offsets = {"start", "end", "bearer", "action", "trigger", "base", "uses", "conditions",
               "exceptions", "timing", "counterparties"}  # fmt: skip
    return value + shift if isinstance(value, int) and key in offsets else value


@pytest.mark.parametrize(
    "condition",
    [
        "If Orla believes that this Agreement or any part of it has been violated",
        "In the event Pike is in default hereunder",
        "If Pike should fail to perform any of the obligations hereunder",
        "After any material violation of this Agreement",
    ],
)
def test_other_words_for_any_breach(condition):
    assert two_steps(condition) == {("lawn", "hire")}


def test_in_the_event_of_such_a_breach_means_the_duty_before():
    assert two_steps("In the event of such a breach") == {("lawn", "hire")}


@pytest.mark.parametrize(
    "condition",
    [
        "As long as the change does not alter the mowing of the lawn",
        "Provided that the lawn is not then being mowed",
    ],
)
def test_a_proviso_that_limits_a_right_is_no_failure(condition):
    assert two_steps(condition) == set()


def test_two_things_that_follow_from_one_failure_do_not_breach_each_other():
    text = (
        "The Client shall pay each invoice. If the Client does not pay an invoice, "
        "Pike shall send a reminder about the invoice and the Client shall pay a fee."
    )
    cond = "If the Client does not pay an invoice"
    first = norm(text, "b", "Pike shall send a reminder about the invoice", bearer="Pike")
    second = norm(text, "c", "the Client shall pay a fee", bearer="the Client")
    shared = (at(text, cond),)
    facts = Facts(
        doc="d",
        text=text,
        parties=(party(text, "pike", "Pike"), party(text, "client", "Client")),
        norms=(
            norm(text, "a", "The Client shall pay each invoice", bearer="The Client"),
            replace(first, conditions=shared),
            replace(second, conditions=shared),
        ),
    )
    found = {(e.source, e.target) for e in build_graph(facts).edges("on_breach")}
    assert found == {("a", "b"), ("a", "c")}


@pytest.mark.parametrize(
    ("said", "bound"),
    [
        ("This deed may be terminated by the Client on notice", {"client"}),
        ("This deed may be terminated by either party on notice", {"client", "pike"}),
        ("The report must be delivered by Friday to the Client", set()),
        ("The site must be left clean by staff of the Client", set()),
    ],
)
def test_who_acts_is_read_after_by(said, bound):
    text = f"Pike and Client agree. {said}."
    facts = Facts(
        doc="d",
        text=text,
        parties=(party(text, "pike", "Pike"), party(text, "client", "Client")),
        norms=(norm(text, "a", said, bearer=said.split(" m")[0]),),
    )
    assert {e.target for e in build_graph(facts).edges("bound")} == bound


def test_an_unpaid_balance_is_not_an_unpaid_deposit():
    found = breaches(
        "Pike shall pay the deposit. Pike shall pay the balance. "
        "If Pike fails to pay the balance, Pike shall pay a fine. "
        "If Pike fails to pay any sum due, Orla may stop.",
        [
            duty("deposit", "Pike shall pay the deposit", "Pike"),
            duty("balance", "Pike shall pay the balance", "Pike"),
            duty(
                "fine",
                "If Pike fails to pay the balance, Pike shall pay a fine",
                "Pike",
                conditions=["If Pike fails to pay the balance"],
            ),
            duty(
                "stop",
                "If Pike fails to pay any sum due, Orla may stop",
                "Orla",
                kind="permission",
                conditions=["If Pike fails to pay any sum due"],
            ),
        ],
    )
    assert {a for a, b in found if b == "fine"} == {"balance"}
    assert {"deposit", "balance"} <= {a for a, b in found if b == "stop"}


@pytest.mark.parametrize(
    "condition",
    [
        "If Pike is not in default under this Agreement",
        "If Pike has not breached this Agreement",
        "If Pike does not miss a mowing of the lawn",
        "If Pike has not failed to mow the lawn",
        "If the mowing of the lawn is never late",
    ],
)
def test_a_reward_for_keeping_a_promise_is_no_remedy(condition):
    assert two_steps(condition) == set()


def test_a_thing_named_after_a_party_is_not_the_party():
    facts = contract(
        "Pike Data shall be deleted. Pike shall rest. The Pike Personnel shall smile.",
        [
            duty("data", "Pike Data shall be deleted", "Pike Data"),
            duty("rest", "Pike shall rest", "Pike"),
            duty("smile", "The Pike Personnel shall smile", "The Pike Personnel"),
        ],
    )
    assert links(build_graph(facts), "bound") == {("rest", "p")}


@pytest.mark.parametrize("name", ["eBay", "3M Company", "de Vries BV", "\u0130nan Ltd"])
def test_names_that_do_not_start_with_a_plain_capital(name):
    text = f"{name} shall smile."
    facts = Facts(
        doc="d",
        text=text,
        parties=(party(text, "p", name),),
        norms=(norm(text, "n", f"{name} shall smile", bearer=name),),
    )
    assert links(build_graph(facts), "bound") == {("n", "p")}


def test_an_old_letter_in_a_name_does_not_stop_the_build():
    text = "Miss Jones shall smile. Mi\u017fs Jones shall rest."
    facts = Facts(
        doc="d",
        text=text,
        parties=(party(text, "p", "Miss Jones"),),
        norms=(norm(text, "n", "Mi\u017fs Jones shall rest", bearer="Mi\u017fs Jones"),),
    )
    assert links(build_graph(facts), "bound") == {("n", "p")}


def test_a_long_gap_in_a_cap_does_not_slow_the_build():
    text = "Orla shall smile. " + " " * 12_000 + "It is limited to \u00a35."
    start = text.index("smile. ") + 7
    facts = Facts(
        doc="d",
        text=text,
        norms=(Norm(id="n", start=start, end=len(text), kind="exemption"),),
        amounts=(
            Amount(
                id="a",
                start=len(text) - 3,
                end=len(text) - 1,
                kind="cap",
                value="5",
                currency="GBP",
            ),
        ),
    )
    begun = time.perf_counter()
    build_graph(facts)
    assert time.perf_counter() - begun < 1


def certain(text, norms, **rest):
    graph = build_graph(contract(text, norms, **rest))
    return {(e.source, e.target): e.attrs["certain"] for e in graph.edges("on_breach")}


def test_shared_words_far_away_are_only_something_to_check():
    text = (
        "1 Pike shall paint the red barn. 2 Orla shall feed the hens. "
        "3 If the red barn is not painted, Orla may hire a painter."
    )
    found = certain(
        text,
        [
            duty("barn", "Pike shall paint the red barn", "Pike"),
            duty("hens", "Orla shall feed the hens", "Orla"),
            duty(
                "hire",
                "If the red barn is not painted, Orla may hire a painter",
                "Orla",
                kind="permission",
                conditions=["If the red barn is not painted"],
            ),
        ],
        clauses=[
            ("1", "1 Pike shall paint the red barn."),
            ("2", "2 Orla shall feed the hens."),
            ("3", "3 If the red barn is not painted, Orla may hire a painter."),
        ],
    )
    assert found == {("barn", "hire"): False}


@pytest.mark.parametrize(
    "condition",
    [
        "If a third party has not mown the lawn",
        "If agreement is not reached on the lawn",
        "Failing such settlement about the lawn",
        "If Pike fails to pay its debts",
        "If this ends for reasons other than default by Pike",
    ],
)
def test_nobody_broke_a_duty(condition):
    assert not two_steps(condition)


def test_doing_it_without_consent_breaks_the_ban_wherever_it_stands():
    text = (
        "1 Pike shall not assign the lease without the consent of Orla. 2 Pike shall mow. "
        "3 Orla may end the lease if Pike assigns it without consent."
    )
    found = certain(
        text,
        [
            duty(
                "ban",
                "Pike shall not assign the lease without the consent of Orla",
                "Pike",
                kind="prohibition",
            ),
            duty("mow", "Pike shall mow", "Pike"),
            duty(
                "end",
                "Orla may end the lease if Pike assigns it without consent",
                "Orla",
                kind="right",
                conditions=["if Pike assigns it without consent"],
            ),
        ],
    )
    assert found == {("ban", "end"): True}


def test_a_remedy_for_any_such_breach_belongs_to_the_duty_before():
    text = "Pike shall not poach staff. Orla is entitled to an injunction for any such breach."
    found = certain(
        text,
        [
            duty("ban", "Pike shall not poach staff", "Pike", kind="prohibition"),
            duty(
                "stop",
                "Orla is entitled to an injunction for any such breach",
                "Orla",
                kind="right",
                conditions=["for any such breach"],
            ),
        ],
    )
    assert found == {("ban", "stop"): True}


def test_a_storm_excuses_and_is_not_a_price():
    text = (
        "Pike shall mow the lawn. "
        "Pike is not liable for any failure to perform caused by events beyond its control."
    )
    graph = build_graph(
        contract(
            text,
            [
                duty("mow", "Pike shall mow the lawn", "Pike"),
                duty(
                    "storm",
                    "Pike is not liable for any failure to perform caused by events beyond "
                    "its control",
                    "Pike",
                    kind="exemption",
                ),
            ],
        )
    )
    assert [(e.source, e.rule) for e in graph.edges("on_breach")] == [("mow", "excuse")]
    answer = to_markdown(ask(graph, "What must Pike do, and what happens if it does not?"))
    assert "May be an excuse for" in answer
    assert "After a breach" not in answer


def test_a_second_chance_is_not_what_a_breach_costs():
    text = (
        "Pike shall mow the lawn. "
        "On any breach of this Agreement, Pike has a right to cure the breach."
    )
    found = certain(
        text,
        [
            duty("mow", "Pike shall mow the lawn", "Pike"),
            duty(
                "cure",
                "On any breach of this Agreement, Pike has a right to cure the breach",
                "Pike",
                kind="right",
                conditions=["On any breach of this Agreement"],
            ),
        ],
    )
    assert not found


def test_defects_are_made_good_under_the_warranty_beside_them():
    text = (
        "1 Pike warrants the mower to be free from defects. "
        "Any defects must be repaired by Pike within a week."
    )
    found = certain(
        text,
        [
            duty("warranty", "Pike warrants the mower to be free from defects", "Pike"),
            duty("fix", "Any defects must be repaired by Pike within a week", "Pike"),
        ],
        clauses=[("1", text)],
    )
    assert found == {("warranty", "fix"): True}


@pytest.mark.parametrize(
    ("text", "due"),
    [
        ("Within 5 days of a request, Pike shall mow the lawn.", {("mow", "limit")}),
        ("Within 5 days of a request the bell rings. Pike shall mow the lawn.", set()),
    ],
)
def test_a_time_that_opens_a_sentence_belongs_to_its_duty(text, due):
    facts = contract(text, [duty("mow", "Pike shall mow the lawn", "Pike")])
    start, end = at(facts.text, "Within 5 days of a request")
    limit = Deadline(id="limit", start=start, end=end, relation="within", value=5, unit="day")
    assert links(build_graph(replace(facts, deadlines=(limit,))), "due") == due


def test_a_time_before_a_list_belongs_to_every_item():
    text = (
        "Pike agrees that by 1 May 2026 it will: A. mow the lawn; "
        "B. paint the gate by 3 June 2026; C. fix the roof. A. feed the cat."
    )
    quotes = ("mow the lawn", "paint the gate by 3 June 2026", "fix the roof", "feed the cat")
    facts = contract(text, [duty(q.split()[0], q, None) for q in quotes])
    limits = []
    for name, quote, day in (
        ("may", "by 1 May 2026", "2026-05-01"),
        ("june", "by 3 June 2026", "2026-06-03"),
    ):
        start, end = at(facts.text, quote)
        limits.append(Deadline(id=name, start=start, end=end, relation="by", date=day))
    assert links(build_graph(replace(facts, deadlines=tuple(limits))), "due") == {
        ("mow", "may"),
        ("paint", "june"),
        ("fix", "may"),
    }


@pytest.mark.parametrize(
    ("second", "linked"),
    [
        ("Construction will be completed by 1 May 2026.", True),
        ("Pike will do this by 1 May 2026.", True),
        ("Pike will call Rowe by 1 May 2026.", False),
    ],
)
def test_a_time_for_the_same_act_belongs_to_the_duty_before_it(second, linked):
    facts = contract(
        f"Pike shall build a ramp. {second}", [duty("build", "Pike shall build a ramp", "Pike")]
    )
    start, end = at(facts.text, "by 1 May 2026")
    limit = Deadline(id="may", start=start, end=end, relation="by", date="2026-05-01")
    found = links(build_graph(replace(facts, deadlines=(limit,))), "due")
    assert (("build", "may") in found) is linked


def test_a_blank_in_a_form_names_its_party():
    text = "[Buyer's name] must pay the fee."
    buyer = replace(party(text, "b", "[Buyer's name]"), name="buyer", mentions=((0, 14),))
    pay = norm(text, "pay", text[1:-1], bearer="Buyer's name")
    facts = Facts(doc="form", text=text, parties=(buyer,), norms=(pay,))
    assert links(build_graph(facts), "bound") == {("pay", "b")}


def test_a_cap_on_liability_is_no_remedy():
    cap = (
        "the total to Orla arising out of any breach of this Agreement "
        "shall not exceed the total amount payable by Orla"
    )
    facts = contract(
        f"Orla shall mow the lawn. {cap}.",
        [
            duty("mow", "Orla shall mow the lawn", "Orla"),
            duty(
                "cap",
                cap,
                None,
                kind="prohibition",
                action="exceed the total amount payable by Orla",
            ),
        ],
    )
    assert links(build_graph(facts), "on_breach") == set()


def test_a_chance_to_cure_in_the_timing_does_not_hide_a_remedy():
    if_broken = "If Pike breaches this Agreement"
    wait = "following notice and a period of 10 days in which Pike has the opportunity to cure it"
    sue = f"{if_broken}, Orla may sue Pike, {wait}"
    remedy = {"kind": "right", "action": "sue Pike", "conditions": (if_broken,)}
    found = [
        links(
            build_graph(
                contract(
                    f"Pike shall mow the lawn. {sue}.",
                    [
                        duty("mow", "Pike shall mow the lawn", "Pike"),
                        duty("sue", sue, "Orla", **remedy, **timing),
                    ],
                )
            ),
            "on_breach",
        )
        for timing in ({"timing": (wait,)}, {})
    ]
    assert found == [{("mow", "sue")}, set()]


IF_BROKEN = "If Pike breaches this Agreement"


def after_breach(remedy, *, condition=IF_BROKEN, act="mow the lawn", **rest):
    """Return whether a remedy is tied to one duty of Pike: True, False for unsure, or None."""
    first, second = f"Pike shall {act}", f"{condition}, {remedy}"
    found = certain(
        f"{first}. {second}.",
        [
            duty("act", first, "Pike", action=act),
            duty("remedy", second, None, conditions=[condition], **rest),
        ],
    )
    return found.get(("act", "remedy"))


def test_a_plain_breach_is_a_certain_link():
    assert after_breach("Orla may leave", kind="right", action="leave") is True


@pytest.mark.parametrize(
    "remedy",
    [
        "Orla waives its claims",
        "Orla submits to the jurisdiction of Rowe",
        "money is no adequate remedy",
        "the rest of the deal is not affected",
    ],
)
def test_words_that_give_nobody_a_remedy(remedy):
    assert after_breach(remedy) is None


@pytest.mark.parametrize("act", ["be governed by old law", "be deemed a tenant", "survive"])
def test_nobody_can_break_a_statement(act):
    assert after_breach("Orla may leave", act=act, kind="right", action="leave") is None


@pytest.mark.parametrize(
    "remedy",
    [
        "the duty of silence survives",
        "a waiver must be in writing",
        "Orla may disclose the terms",
        "the sole authority of the arbiter is to read the deal",
        "each side is responsible for any breach by its staff",
    ],
)
def test_words_about_a_breach_that_are_no_consequence(remedy):
    assert not after_breach(remedy)


@pytest.mark.parametrize(
    "condition",
    [
        "If Pike breaches any of said covenants in this Agreement",
        "If Pike breaches any of its obligations in respect of the fees",
        "On any subsequent default under this Agreement",
    ],
)
def test_a_breach_of_some_promises_is_only_a_lead_for_the_others(condition):
    assert not after_breach("Orla may leave", condition=condition, kind="right", action="leave")


def test_a_general_rule_that_costs_nobody_anything_is_only_a_lead():
    assert after_breach("Orla may paint", kind="right", action="paint") is False


@pytest.mark.parametrize(
    ("confirm", "said"),
    [
        (None, "To check, may apply after a breach of"),
        (lambda _: None, "To check, may apply after a breach of"),
        (lambda _: False, "To check, may apply after a breach of"),
        (lambda _: True, "After a breach of"),
    ],
)
def test_a_general_rule_is_stated_only_when_it_is_confirmed(confirm, said):
    remedy = f"{IF_BROKEN}, Orla may leave"
    rest = {"kind": "right", "action": "leave", "conditions": [IF_BROKEN]}
    graph = build_graph(
        contract(
            f"Pike shall mow the lawn. {remedy}.",
            [duty("mow", "Pike shall mow the lawn", "Pike"), duty("rule", remedy, "Orla", **rest)],
        )
    )
    question = "What must Pike do, and what happens if it does not?"
    answer = to_markdown(ask(graph, question, confirm=confirm))
    assert f"- {said} any of these" in answer
    assert ("Read each consequence in the text" in answer) == said.startswith("After")


def test_an_event_of_default_may_be_something_else_than_a_broken_duty():
    condition = "If an Event of Default occurs"
    assert after_breach("Orla may leave", condition=condition, kind="right") is False


@pytest.mark.parametrize(
    ("condition", "linked"),
    [
        ("If Pike is in default under the Barn Lease", None),
        ("If Pike is in default under this Agreement", True),
    ],
)
def test_a_default_under_another_contract_is_not_ours(condition, linked):
    assert after_breach("Orla may leave", condition=condition, kind="right") is linked


@pytest.mark.parametrize(
    ("condition", "sure"),
    [
        ("If Pike fails to comply with clause 1", True),
        ("If clause 1 is breached by Pike", True),
        ("If Pike fails to return the tools listed in clause 1", False),
    ],
)
def test_a_clause_that_is_only_named_may_not_be_the_one_broken(condition, sure):
    remedy = f"{condition}, Orla may leave"
    text = f"1 Pike shall mow the lawn. 2 {remedy}."
    found = certain(
        text,
        [
            duty("mow", "Pike shall mow the lawn", "Pike"),
            duty("leave", remedy, "Orla", kind="right", conditions=[condition]),
        ],
        clauses=[("1", "1 Pike shall mow the lawn."), ("2", f"2 {remedy}.")],
        refs=[("clause 1", "c1")],
    )
    assert found == {("mow", "leave"): sure}


@pytest.mark.parametrize(
    ("remedy", "linked"),
    [
        ("If any sum is not paid when due, Orla may charge interest", True),
        ("If Pike leaves, Orla shall pay any accrued but unpaid salary with interest", None),
        ("If Pike leaves, Orla may set off the unpaid balance", None),
    ],
)
def test_money_that_is_only_owed_is_not_late(remedy, linked):
    condition = remedy.split(",")[0]
    pay = "Pike shall pay the rent monthly"
    found = certain(
        f"{pay}. {remedy}.",
        [
            duty("pay", pay, "Pike"),
            duty("late", remedy, "Orla", kind="permission", conditions=[condition]),
        ],
    )
    assert found.get(("pay", "late")) is linked


@pytest.mark.parametrize(
    ("said", "sum_", "kind", "linked"),
    [
        ("Pike may buy 3% of the barn for £900", "3%", "percent", False),
        ("Pike may buy 3% of the barn for £900", "£900", "fixed", True),
        ("Pike shall pay 3% of the takings", "3%", "percent", True),
        ("Pike shall pay £2 in shares of par value £1 each", "£1", "fixed", False),
        ("Pike shall pay £2 instead of the current £1", "£1", "fixed", False),
        ("Pike shall pay £2 instead of the current £1", "£2", "fixed", True),
        ("Pike shall repay the 5% Senior Notes", "5%", "percent", False),
        ("Pike may act with at least 60% of the outstanding shares", "60%", "percent", False),
        ("Pike shall live within the greater of 5 miles or a walk", "the greater of 5 miles",
         "formula", False),
        ("Pike shall pay twelve months of base salary", "twelve months of base salary",
         "formula", True),
    ],
)  # fmt: skip
def test_only_what_is_paid_is_the_amount(said, sum_, kind, linked):
    facts = contract(f"{said}.", [duty("n", said, "Pike")], amounts=[("sum", sum_, {"kind": kind})])
    assert (("n", "sum") in links(build_graph(facts), "amount")) is linked


@pytest.mark.parametrize(
    ("meaning", "sum_", "linked"),
    [
        ('The "Fee" is £90.', "£90", True),
        ('"Goods" are hats, par value £1.', "£1", False),
        ('"Goods" are the hats that Pike bought last spring from a dealer in Rowe who had them '
         "for £7.", "£7", False),
    ],
)  # fmt: skip
def test_a_sum_near_a_definition_is_not_always_its_meaning(meaning, sum_, linked):
    name = "Fee" if "Fee" in meaning else "Goods"
    pay = f"Pike shall pay the {name} in cash"
    facts = contract(
        f"{meaning} {pay}.",
        [duty("n", pay, "Pike", action=pay[5:])],
        terms=[(name, meaning)],
        amounts=[("sum", sum_, {"kind": "fixed"})],
    )
    assert (("n", "sum") in links(build_graph(facts), "amount")) is linked


@pytest.mark.parametrize(
    ("said", "time_", "linked"),
    [
        ("Pike shall mow the lawn by 1 May 2026", "by 1 May 2026", True),
        ("Pike shall mow for each guest who was there in the prior week", "in the prior week",
         False),
        ("costs which are owed shall be paid by 1 May 2026", "by 1 May 2026", True),
        ("Pike shall keep the plan as in effect on 1 May 2026", "on 1 May 2026", False),
        ("Pike shall mow the lawns (as defined below) by 1 May 2026", "by 1 May 2026", True),
        ("Pike shall be appointed, effective as of 1 May 2026", "effective as of 1 May 2026",
         False),
        ("Effective as of 1 May 2026, Pike shall mow", "Effective as of 1 May 2026", True),
        ("Pike shall pay the wage paid immediately prior to the sale", "immediately", False),
        ("Pike shall mow the lawn immediately", "immediately", True),
    ],
)  # fmt: skip
@pytest.mark.parametrize("told", [True, False])
def test_a_time_that_limits_something_else_is_no_deadline(said, time_, linked, told):
    timing = {"timing": [time_]} if told else {}
    facts = contract(f"{said}.", [duty("n", said, None, **timing)])
    start, end = at(facts.text, time_)
    limit = Deadline(id="limit", start=start, end=end, relation="by")
    found = links(build_graph(replace(facts, deadlines=(limit,))), "due")
    assert (("n", "limit") in found) is linked


@pytest.mark.parametrize(
    ("meaning", "name", "times", "linked"),
    [
        ('This guarantee (the "Guarantee") is dated 1 May 2026.', "Guarantee",
         ["1 May 2026"], []),
        ('The deal of 1 May 2026, in force from 6 June 2026 (the "Start Date").', "Start Date",
         ["1 May 2026", "6 June 2026"], ["6 June 2026"]),
        ('The "Trial Period" is the time commencing on 1 May 2026.', "Trial Period",
         ["1 May 2026"], []),
        ('The "Due Date" is 1 May 2026.', "Due Date", ["1 May 2026"], ["1 May 2026"]),
    ],
)  # fmt: skip
def test_a_date_near_a_definition_is_not_always_its_meaning(meaning, name, times, linked):
    said = f"Pike shall mow the lawn by the {name}"
    facts = contract(
        f"{meaning} {said}.",
        [duty("n", said, "Pike", timing=[f"by the {name}"])],
        terms=[(name, meaning)],
    )
    limits = [
        Deadline(id=t, start=at(facts.text, t)[0], end=at(facts.text, t)[1], relation="on")
        for t in times
    ]
    found = links(build_graph(replace(facts, deadlines=tuple(limits))), "due")
    assert found == {("n", t) for t in linked}


@pytest.mark.parametrize(
    ("said", "kind", "linked"),
    [
        ("Orla may recover the cost from Pike", "right", False),
        ("Orla may give the keys to Pike", "permission", True),
        ("Orla shall buy hats from Pike", "obligation", True),
    ],
)
def test_a_right_used_against_a_party_is_not_owed_to_it(said, kind, linked):
    facts = contract(f"{said}.", [duty("n", said, "Orla", kind=kind, counterparties=["Pike"])])
    assert (("n", "p") in links(build_graph(facts), "owed_to")) is linked


def test_many_duties_and_failures_take_time_in_line_with_their_number():
    def built(count: int) -> float:
        parts = []
        for i in range(count):
            act = f"deliver the widget{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}s"
            one, other = ("Supplier", "Customer") if i % 2 else ("Customer", "Supplier")
            parts.append(
                f"{i + 1}. Duty. The {one} shall {act}. If the {one} fails to {act}, "
                f"the {other} may terminate this Agreement.\n\n"
            )
        lead = 'Between Acme Limited (the "Supplier") and Beta Limited (the "Customer").\n\n'
        found = lexnext.extract(lead + "".join(parts), locale="en-GB")
        facts = facts_from_result(found)
        times = []
        gc.disable()  # it falls into some runs and not into others
        try:
            for _ in range(3):
                start = time.process_time()
                build_graph(facts)
                times.append(time.process_time() - start)
        finally:
            gc.enable()
        return min(times)

    built(20)
    assert built(600) < 12 * built(100)  # six times as many; the square would be 36 times
