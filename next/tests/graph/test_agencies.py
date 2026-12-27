# SPDX-License-Identifier: MIT
"""A named public agent can owe duties of its own without becoming a signatory."""

from dataclasses import dataclass, replace

import pytest

from lexnext import extract
from lexnext.graph import ContractGraph, Facts, Query, ask, build_graph, facts_from_result, find
from lexnext.graph.who import Parties

from .helpers import norm, party
from .test_read_result import Builder, Named, Record


@dataclass(frozen=True)
class Government(Record):
    kind: str = "government"


VIA = "acting through the Northern Bay Service (NBS)"


def _lease(agency=VIA, *, label="NBS", owner="Island State", declared=True, direct=True):
    actor = f"The {label}" if direct else "The parties"
    b = Builder(
        f"Lease between {owner} (Owner), {agency}, and Pike. "
        f"{actor} must inspect boats. The Owner must notify Pike. "
        f"Pike must pay the {label}. Each party must retain records. "
        "The first two parties must pay fees. The other Party must reply."
    )
    public = b.add("party", owner, Government(owner, ("Owner", label)))
    trader = b.add("party", "Pike", Record("Pike"))
    if declared:
        b.add("term.definition", label, Named(label))
        # A title can occur twice, once for the officer and again for the alias.
        last = b.text.rindex(label, 0, b.text.index(", and Pike"))
        b.found[-1] = replace(b.found[-1], start=last, end=last + len(label))
    b.link("mention.refers_to", b.add("mention.party", "Owner"), public)
    b.link("mention.refers_to", b.add("mention.party", label), public)
    b.add("obligation", f"{actor} must inspect boats", actor=actor, action="inspect boats")
    b.add("obligation", "The Owner must notify Pike", actor="The Owner", action="notify Pike")
    b.add(
        "obligation",
        f"Pike must pay the {label}",
        actor="Pike",
        counterparty=f"the {label}",
        action=f"pay the {label}",
    )
    for who, action in (
        ("Each party", "retain records"),
        ("The first two parties", "pay fees"),
        ("The other Party", "reply"),
    ):
        b.add("obligation", f"{who} must {action}", actor=who, action=action)
    return b, public, trader


@pytest.mark.parametrize(
    ("clause", "label", "name"),
    [
        (VIA, "NBS", "Northern Bay Service"),
        ("acting by and through North Port Authority (“the NPA”)", "NPA", "North Port Authority"),
        (
            'represented by the Bay Administrator, Department of Ports ("Bay Administrator")',
            "Bay Administrator",
            "Bay Administrator",
        ),
    ],
)
def test_the_agent_acts_and_receives_without_joining_generic_party_lists(clause, label, name):
    b, state, trader = _lease(clause, label=label)
    facts = b.facts()
    assert facts == Facts.from_json(facts.to_json())
    principal, _, agent = facts.parties
    assert (principal.id, principal.aliases) == (state, ("Owner",))
    assert principal.mentions == (b.at("Owner"),)
    assert (agent.name, agent.range) == (name, b.at(name))
    assert agent.mentions == (b.at(label),)
    assert agent.rule == "graph.agency"
    people = Parties(facts)
    assert people.ids == (state, trader)
    assert people.lookup(label) == people.lookup(name) == agent.id
    assert people.resolve(b.at("The other Party"), [b.at("The Owner")]).parties == (trader,)
    assert not people.resolve(b.at("The other Party"), [b.at(f"The {label}")]).parties

    graph = build_graph(facts)
    assert graph.to_dict() == ContractGraph.from_json(graph.to_json()).to_dict()
    node = graph.node(agent.id)
    assert node.attrs["contracting"] is False
    assert [graph.quote(s) for s in node.spans] == [name]
    assert [x.id for x in graph.sources(agent.id, "contains")] == [f"doc:{facts.doc}"]
    inspect, notify, pay, keep, fees, _ = facts.norms
    assert [e.target for e in graph.out(inspect.id, "bound")] == [agent.id]
    assert [graph.quote(s) for s in graph.out(inspect.id, "bound")[0].evidence] == [f"The {label}"]
    assert [e.target for e in graph.out(notify.id, "bound")] == [state]
    assert [e.target for e in graph.out(pay.id, "owed_to")] == [agent.id]
    for action in (keep, fees):
        assert [e.target for e in graph.out(action.id, "bound")] == [state, trader]
    assert [m.duty for m in find(graph, Query(party=agent.id)).matches] == [inspect.id]
    for said in (label, name):
        assert [m.duty for m in ask(graph, f"What must the {said} do?").matches] == [inspect.id]


@pytest.mark.parametrize(
    "clause",
    [
        "mentioning the Northern Bay Service (NBS)",
        "acting through the Northern Bay Shelter (NBS)",
        "acting through the Southern Bay Service (NBS)",
        'acting through the Northern Bay Service (“NBS")',
        "acting through the Northern Bay Service (NBS or Owner)",
        "acting through the Northern Bay Service and Pike (NBS)",
        "acting through North Coast Service of Northern Bay (NBS)",
    ],
)
def test_ambiguous_labels_and_incomplete_agency_descriptions_are_left_alone(clause):
    b, _, _ = _lease(clause)
    assert len(b.facts().parties) == 2


@pytest.mark.parametrize("issue", ["role", "term", "government", "use", "duplicate", "other"])
def test_a_unique_government_label_and_a_named_duty_are_both_required(issue):
    b, _, _ = _lease(declared=issue != "term", direct=issue != "use")
    public, trader = b.found[:2]
    if issue == "role":
        b.found[0] = replace(public, value=Government(public.text, ("Owner",)))
    elif issue == "government":
        b.found[0] = replace(public, value=Record(public.text, ("Owner", "NBS")))
    elif issue == "duplicate":
        b.add("term.definition", "NBS", Named("NBS"))
    elif issue == "other":
        b.found[1] = replace(trader, value=Record("Pike", ("NBS",)))
    assert len(b.facts().parties) == 2


@pytest.mark.parametrize("place", ["Island State", "Coastal Territory of Orla"])
def test_an_office_introduced_in_full_needs_a_matching_territory_and_both_labels(place):
    body = "Island State Department of Fisheries"
    b = Builder(
        f"Agreement between {place} and Pike. A report reached the {body}, "
        "East Coast Division (the Department). The Department must inspect boats."
    )
    b.add("party", place, Government(place, ("Department", "Department of Fisheries")))
    b.add("party", "Pike", Record("Pike"))
    b.add("term.definition", "the Department", Named("Department"))
    b.add("obligation", "The Department must inspect boats", actor="The Department")
    facts = b.facts()
    if place == "Island State":
        public, _, agent = facts.parties
        assert not public.aliases
        assert (agent.name, agent.aliases) == (body, ("Department", "Department of Fisheries"))
        assert [e.target for e in build_graph(facts).edges("bound")] == [agent.id]
        b.found[0] = replace(b.found[0], value=Government(place, ("Department",)))
        assert len(b.facts().parties) == 2
    else:
        assert len(facts.parties) == 2


def test_reading_the_lease_keeps_the_original_extraction_intact():
    text = (
        "THIS LEASE is entered into by and between the Republic of Arcadia (Owner), "
        "acting through the Northern Bay Service (NBS), an agency of the Department of Parks, "
        "and Pike Trading Ltd (Tenant). The NBS must inspect boats. "
        "The Owner shall notify the Tenant. Each party shall retain records."
    )
    result = extract(text, locale="en")
    original = result.to_json()
    facts = facts_from_result(result)
    assert result.to_json() == original
    state, trader, agent = facts.parties
    assert (state.name, state.aliases) == ("Republic of Arcadia", ("Owner",))
    assert (agent.name, agent.aliases) == ("Northern Bay Service", ("NBS",))
    graph = build_graph(facts)
    assert [[e.target for e in graph.out(n.id, "bound")] for n in facts.norms] == [
        [agent.id],
        [state.id],
        [state.id, trader.id],
    ]


def test_the_office_cannot_join_an_identification_of_the_speakers():
    text = (
        "The agreement is between Orla State and Blue Harbour.\n"
        "We are made up of two organisations.\n"
        "- Orla State (OS): accounting.\n- Port Office (PO): inspections.\n\n"
        "We must inspect the harbour."
    )
    facts = Facts(
        doc="report",
        text=text,
        parties=(
            party(text, "state", "Orla State", "OS"),
            party(text, "harbour", "Blue Harbour"),
            replace(party(text, "office", "Port Office", "PO"), rule="graph.agency"),
        ),
        norms=(norm(text, "inspect", "We must inspect the harbour.", bearer="We"),),
    )
    assert not build_graph(facts).out("inspect", "bound")


OFFICE = "the Harbour Records Office (acting on behalf of the Island Ministry)"
REGULATOR = "Boats are regulated by Waycheck. Waycheck\u2019s regulatory powers include inspection."


def _programme(
    intro,
    actor,
    *,
    state="Island Ministry for Trade",
    public=Government,
    second="obligation",
    again=False,
):
    b = Builder(
        f"Agreement between {state} and Blue Ferry. {intro} "
        f"{actor} must check forms. {actor} must inspect boats. "
        "Both parties must provide reports. The other Party must respond."
    )
    b.add("party", state, public(state))
    b.add("party", "Blue Ferry", Record("Blue Ferry"))
    b.add("obligation", f"{actor} must check forms", actor=actor, action="check forms")
    if again:
        b.add("obligation", f"{actor} must check forms", actor=actor.removeprefix("The "))
    if second:
        b.add(second, f"{actor} must inspect boats", actor=actor, action="inspect boats")
    b.add("obligation", "Both parties must provide reports", actor="Both parties")
    return b


@pytest.mark.parametrize(
    ("intro", "actor"),
    [
        (OFFICE, "The Harbour Records Office"),
        (REGULATOR, "Waycheck"),
        (
            "The area is regulated by North Coast Authority; "
            "North Coast Authority's regulatory duties will continue.",
            "The North Coast Authority",
        ),
    ],
)
def test_an_independently_identified_body_holds_its_own_duties(intro, actor):
    b = _programme(intro, actor)
    facts = b.facts()
    principal, operator, agency = facts.parties
    name = actor.removeprefix("The ")
    assert (agency.name, agency.range) == (name, b.at(name))
    assert agency.mentions == tuple(n.bearer for n in facts.norms[:2])
    reader = Parties(Facts.from_json(facts.to_json()))
    assert reader.lookup(name) == agency.id
    assert reader.ids == (principal.id, operator.id)
    assert not reader.resolve(b.at("The other Party"), [agency.range]).parties
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    assert graph.node(agency.id).attrs["contracting"] is False
    assert [m.duty for m in ask(graph, f"What must {actor} do?").matches] == [
        n.id for n in facts.norms[:2]
    ]
    assert [e.target for e in graph.out(facts.norms[2].id, "bound")] == list(reader.ids)


@pytest.mark.parametrize(
    ("intro", "actor"),
    [
        ("Reports are kept by the Harbour Records Office.", "The Harbour Records Office"),
        (OFFICE.replace("acting on behalf of", "separate from"), "The Harbour Records Office"),
        (OFFICE.replace("Island Ministry", "City Council"), "The Harbour Records Office"),
        (OFFICE.replace("Office", "Team"), "The Harbour Records Team"),
        (REGULATOR.replace("Waycheck\u2019s", "Pike\u2019s"), "Waycheck"),
        (REGULATOR.replace("regulated", "operated"), "Waycheck"),
        (REGULATOR.replace("regulatory", "inspection"), "Waycheck"),
        (REGULATOR + " " + REGULATOR, "Waycheck"),
        (REGULATOR, "Waycheck Officers"),
    ],
)
def test_repetition_alone_cannot_establish_a_named_agency(intro, actor):
    assert len(_programme(intro, actor).facts().parties) == 2


@pytest.mark.parametrize("office", [True, False])
@pytest.mark.parametrize("issue", ["company", "alias", "definition", "single", "repeat", "may"])
def test_the_body_must_be_distinct_and_named_as_actor_in_two_duties(office, issue):
    intro, actor = (OFFICE, "The Harbour Records Office") if office else (REGULATOR, "Waycheck")
    b = _programme(
        intro,
        actor,
        public=Record if issue == "company" else Government,
        second={"single": None, "repeat": None, "may": "permission"}.get(issue, "obligation"),
        again=issue == "repeat",
    )
    name = actor.removeprefix("The ")
    if issue == "definition":
        b.add("term.definition", name, Named(name))
    if issue == "alias":
        b.found[1] = replace(b.found[1], value=Record("Blue Ferry", (name,)))
    assert len(b.facts().parties) == 2


def test_a_short_principal_name_must_refer_to_one_government():
    b = _programme(
        OFFICE,
        "The Harbour Records Office",
        state="Island Ministry for Trade and Island Ministry for Navigation",
    )
    b.add("party", "Island Ministry for Navigation", Government("Island Ministry for Navigation"))
    assert all(p.rule != "graph.agency" for p in b.facts().parties)
