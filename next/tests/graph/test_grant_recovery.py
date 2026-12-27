# SPDX-License-Identifier: MIT
"""Recovery needs the right information deadline or access to the right property."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

PERIOD = "within the period specified by Orla"
REQUEST = "supply any information requested by Orla"
MISSED = f"Pike has failed, {PERIOD}, to {REQUEST}"
DUE = "comply with the deadlines set by Orla for requests for information"
SITE = "grant Orla access to the project site"
DENIED = "access to the project site has been denied to Orla"
VISIT = "allow representatives of Orla to inspect the project"
BOOKS = "provide them with information and access to the original records"
STAFF = "access to the project site or any records has been denied to personnel authorised by Orla"


def grant(
    *,
    promise=DUE,
    actor="Pike",
    event=MISSED,
    other="allow Orla to inspect the equipment",
    modal="may",
    shape="plain",
    waiver="",
    gap="",
):
    primary = f"{actor} must {promise}"
    alternative = f"Pike shall {other}"
    lead = f"The grant {modal} be recovered"
    quote = full = f"{lead} if {event}{waiver}"
    conditions = [f"if {event}"]
    if shape == "detached":
        quote = f"{lead} on demand, where"
        full = f"{quote}:\n(a) {event}"
        conditions = [event]
    elif shape == "clipped":
        quote = f"{lead} if Pike has failed, {PERIOD}"
        conditions = ["if Pike has failed"]
    elif shape == "flat":
        quote = full = (
            f"{lead} where:\n\nthe project is cancelled {event} there has been a change in scope"
        )
        conditions = []
    split = promise.endswith(PERIOD)
    return saved(
        contract(
            f"{primary}. {gap}{alternative}. {full}.",
            [
                duty(
                    "primary",
                    primary,
                    actor,
                    action=promise.removesuffix(f" {PERIOD}"),
                    timing=[PERIOD] if split else [],
                ),
                duty("alternative", alternative, "Pike", action=other),
                duty(
                    "recovery",
                    quote,
                    "The grant",
                    kind="prohibition" if modal != "may" else "right",
                    action="be recovered",
                    conditions=conditions,
                    exceptions=[waiver] if waiver else [],
                ),
            ],
        )
    )


@pytest.mark.parametrize(
    ("promise", "event"),
    [
        (DUE, MISSED),
        (DUE, MISSED.replace("Orla, to", "Orla to")),
        (DUE, MISSED.replace("Pike", "Pike and/or its representative")),
        (DUE.replace("set by Orla", "that Orla sets"), MISSED),
        (f"{REQUEST} {PERIOD}", f"Pike fails to {REQUEST} {PERIOD}"),
        (SITE, DENIED),
        ("provide Orla with access to the records", "access to the records is denied to Orla"),
        ("give Orla access to the premises", "access to the premises was denied to Orla"),
    ],
)
def test_the_grantor_can_recover_for_a_specific_denial_or_missed_deadline(promise, event):
    graph = grant(promise=promise, event=event)
    (edge,) = graph.into("recovery", "on_breach")
    assert edge.source == "primary"
    assert edge.attrs == {"scope": "duty", "certain": True}
    (answer,) = describe(graph, "primary").consequences
    assert answer.stated
    assert [q.text for q in answer.why] == [event, f"Pike must {promise}"]
    assert not describe(graph, "alternative").consequences


@pytest.mark.parametrize("shape", ["detached", "clipped", "flat"])
def test_a_complete_trigger_can_be_reviewed_beside_incomplete_or_run_on_quotations(shape):
    graph = grant(shape=shape)
    (answer,) = describe(graph, "primary").consequences
    assert answer.why[0].text == MISSED
    assert not answer.stated
    if shape == "flat":
        assert not answer.certain
    else:
        assert MISSED not in answer.quote.text


def test_an_unresolved_deadline_setter_is_not_assumed_to_be_the_grantor():
    graph = grant(promise=DUE.replace("set by Orla", "that we set"))
    (answer,) = describe(graph, "primary").consequences
    assert not answer.certain
    assert not answer.stated


@pytest.mark.parametrize(
    "changes",
    [
        {"actor": "Orla"},
        {"promise": DUE.replace("Orla", "Pike")},
        {"promise": DUE + " under a different grant"},
        {"promise": "review deadlines for requests for information"},
        {"other": f"{REQUEST} {PERIOD}"},
        {"modal": "may not"},
        {"modal": "shall never"},
        {"event": MISSED.replace("Pike", "a reseller")},
        {"event": MISSED.replace("Orla,", "another firm,")},
        {"event": MISSED.replace("requested by Orla", "requested by Pike")},
        {"event": MISSED.replace("has failed", "has not failed")},
        {"event": MISSED + "'s staff"},
        {"event": f"Orla alleges that {MISSED}"},
        {"waiver": " unless Orla waives the deadline"},
        {"promise": SITE, "event": DENIED + "'s advisers"},
        {"promise": SITE, "event": DENIED.replace("Orla", "Pike")},
        {"promise": SITE, "event": DENIED.replace("been", "not been")},
        {"promise": SITE, "event": DENIED.replace("project site", "premises")},
        {"promise": SITE, "event": DENIED, "other": "give Orla access to the project site"},
    ],
)
def test_unrelated_recipients_denials_and_competing_duties_do_not_lead_to_recovery(changes):
    graph = grant(**changes)
    assert not graph.into("recovery", "on_breach")
    for key in ("primary", "alternative"):
        assert not any(c.stated for c in describe(graph, key).consequences)


def test_inspection_and_document_access_for_authorised_staff_are_only_possible_matches():
    graph = grant(promise=VISIT, other=BOOKS, event=STAFF)
    for key in ("primary", "alternative"):
        (answer,) = describe(graph, key).consequences
        assert not answer.certain
        assert not answer.stated
        assert [q.text for q in answer.why] == [STAFF, f"Pike must {VISIT}", f"Pike shall {BOOKS}"]


@pytest.mark.parametrize(
    "changes",
    [
        {"other": "provide them with a list of documents"},
        {"promise": VISIT.replace("project", "equipment")},
        {"gap": "A site manager may appoint a reviewer. "},
        {"event": STAFF.replace(" or any records", "")},
        {"actor": "Orla"},
    ],
)
def test_providing_access_to_them_needs_the_adjacent_inspection_duty(changes):
    graph = grant(**{"promise": VISIT, "other": BOOKS, "event": STAFF, **changes})
    assert not graph.into("recovery", "on_breach")
