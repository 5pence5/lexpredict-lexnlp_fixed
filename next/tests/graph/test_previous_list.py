# SPDX-License-Identifier: MIT
"""A reference to earlier warranties belongs to their own numbered list."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

LEAD = "Pike represents and warrants that its products will not:"
BREACH = "any breach of the foregoing representations or warranties"
WARRANTIES = "Pike warrants that it shall not:"
COVENANTS = "Pike covenants that it shall:"


def promises(
    *,
    lead=LEAD,
    failure=BREACH,
    actor="Pike",
    grant="shall indemnify Orla for",
    labels=("i", "ii", "iii"),
    separator="; ",
    between="",
    separate=False,
    kind="prohibition",
    extra="",
):
    acts = ["copy designs", "display logos", "publish instructions"]
    words = [f"({label}) {act}" for label, act in zip(labels, acts, strict=True)]
    listing = f"{lead} {words[0]}{separator}{words[1]}; or {words[2]}."
    remedy = f"{actor} {grant} {failure}{extra}"
    section = f"{listing} {between}{remedy}."
    other = "Pike shall inspect the samples"
    clauses = [("1", listing), ("2", remedy)] if separate else [("1", section)]
    return contract(
        f"{other}. {section} Orla shall retain invoices.",
        [
            duty("samples", other, "Pike"),
            *(duty(a, listing, None, kind=kind, action=a) for a in acts),
            duty("cover", remedy, actor, action=f"{grant} {failure}{extra}"),
            duty("invoices", "Orla shall retain invoices", "Orla"),
        ],
        clauses=clauses,
    )


@pytest.mark.parametrize(
    ("lead", "failure", "kind", "labels"),
    [
        (LEAD, BREACH, "prohibition", ("i", "ii", "iii")),
        (WARRANTIES, "breach of the above warranties", "prohibition", ("A", "B", "C")),
        (COVENANTS, "breach of the preceding covenants", "obligation", ("1", "2", "3")),
    ],
)
def test_the_earlier_promises_share_the_words_introducing_the_list(lead, failure, kind, labels):
    facts = promises(lead=lead, failure=failure, kind=kind, labels=labels)
    graph = saved(facts)
    links = graph.into("cover", "on_breach")
    assert {e.source for e in links} == {"copy designs", "display logos", "publish instructions"}
    for edge in links:
        assert edge.rule == "previous_list"
        assert edge.attrs == {"scope": "clause", "certain": True}
        cue, source = edge.evidence
        assert graph.quote(cue) == failure
        assert cue.start == facts.text.index(failure)
        assert graph.quote(source) == lead
        assert source.start == facts.text.index(lead)
        assert not any(c.stated for c in describe(graph, edge.source).consequences)


def test_shared_warranty_with_several_grounds_preserves_the_quoted_limb():
    lead = LEAD.replace("Pike", "Each party")
    facts = promises(
        lead=lead,
        actor="Each party",
        grant="shall indemnify the other for (a)",
        extra="; (b) a claim by a customer",
    )
    graph = saved(facts)
    edges = graph.into("cover", "on_breach")
    assert len(edges) == 3
    for edge in edges:
        assert [graph.quote(s) for s in edge.evidence] == [BREACH, lead]
        assert edge.evidence[0].start == facts.text.index(BREACH)


@pytest.mark.parametrize(
    "details",
    [
        {"between": "Orla warrants its own products. "},
        {"separate": True},
        {"lead": WARRANTIES},  # warranties alone do not say which representations
        {"lead": COVENANTS, "kind": "obligation"},
        {"lead": LEAD.replace("Pike", "A third party")},
        {"lead": LEAD.replace("Pike", "Neither Pike nor Orla")},
        {"lead": LEAD.replace("Pike", "Pike or Orla")},
        {"lead": LEAD.replace("Pike", "Orla")},
        {"lead": LEAD.replace("Pike", "If required, Pike")},
        {"actor": "Orla"},
        {"actor": "A third party"},
        {"kind": "obligation"},
        {"labels": ("i", "iii", "iv")},
        {"labels": ("a", "b", "a")},
        {"labels": ("1", "ii", "3")},
        {"separator": "; (a) display icons; "},
        {"separator": " (1) in print or (2) online; "},
        {"extra": " relating to the logos"},
        {"extra": " except for the last warranty"},
        {"grant": "shall have an opportunity to remedy"},
        {"grant": "shall not indemnify Orla for"},
        {"grant": "has no duty to indemnify Orla for"},
        {"failure": "no breach of the foregoing warranties"},
    ],
)
def test_no_links_for_an_uncertain_list_or_a_qualified_or_denied_claim(details):
    graph = saved(promises(**details))
    assert not any(e.attrs["certain"] for e in graph.into("cover", "on_breach"))


def test_another_partys_act_at_an_item_start_does_not_belong_to_the_speaker():
    facts = promises()
    elsewhere = next(n.bearer for n in facts.norms if n.id == "invoices")
    norms = tuple(
        replace(n, bearer=elsewhere) if n.id == "display logos" else n for n in facts.norms
    )
    edges = saved(replace(facts, norms=norms)).into("cover", "on_breach")
    assert {e.source for e in edges} == {"copy designs", "publish instructions"}


@pytest.mark.parametrize(
    ("condition", "named"),
    [
        ("If Pike breaches the foregoing warranties", True),
        ("Upon a breach of the foregoing warranties", True),
        ("If Orla breaches the foregoing warranties", False),
        ("If a third party breaches the foregoing warranties", False),
        ("If Delta breaches the foregoing warranties", False),
        ("Unless Pike breaches the foregoing warranties", False),
    ],
)
def test_a_named_defaulter_must_have_made_the_warranties(condition, named):
    listing = f"{WARRANTIES} (a) post files; or (b) share keys."
    claim = f"{condition}, Orla may suspend access"
    facts = contract(
        f"{listing} {claim}.",
        [
            duty("files", listing, "Pike", kind="prohibition", action="post files"),
            duty("keys", listing, "Pike", kind="prohibition", action="share keys"),
            duty(
                "off", claim, "Orla", kind="right", action="suspend access", conditions=[condition]
            ),
        ],
    )
    graph = saved(facts)
    sources = {e.source for e in graph.into("off", "on_breach") if e.attrs["certain"]}
    assert sources == ({"files", "keys"} if named else set())
    for edge in graph.into("off", "on_breach"):
        assert [graph.quote(s) for s in edge.evidence] == [condition, WARRANTIES]
