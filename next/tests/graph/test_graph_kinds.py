# SPDX-License-Identifier: MIT
"""The graph can request only the inputs it reads, including links from installed plug-ins."""

import pytest

from lexnext import (
    Candidate,
    Document,
    Engine,
    ExtractorSpec,
    LinkerSpec,
    Registry,
    RelationCandidate,
    default_engine,
    extract,
)
from lexnext.graph import ask, build_graph, facts_from_result, graph_kinds

_AGREEMENT = """This Agreement is between Orla Ltd (the "Buyer") and Pike Ltd (the "Seller").

1. Definitions
1.1 "Goods" means the valves in Schedule A.
1.2 "Start Date" means 03/04/2028.
2. Payment
2.1 The Buyer shall pay the Seller a fee of £800 within 20 days after the Start Date.
2.2 If the Buyer fails to pay, the Seller may charge 1% of the fee per month.
3. Delivery
3.1 The Seller shall deliver the Goods by 1 June 2028.
3.2 The Buyer must not resell the Goods until it pays the fee under section 2.1.

Schedule A
Valves
One replacement valve.
"""


@pytest.mark.parametrize("locale", ["en", "en-US", "en-GB"])
def test_focused_extraction_preserves_the_graph_quotes_and_answers(locale):
    document = Document(_AGREEMENT.replace("\n", "\r\n"))
    full = facts_from_result(extract(document, locale=locale))
    result = extract(document, locale=locale, kinds=graph_kinds(locale=locale))
    selected = facts_from_result(result)
    assert full.to_json() == selected.to_json()
    assert len(full.parties) == 2
    assert full.deadlines
    assert full.amounts
    assert any(c.parent for c in full.clauses)
    assert any(t.uses for t in full.terms)
    assert any(r.targets for r in full.references)
    graph = build_graph(selected)
    complete = build_graph(full)
    assert complete.to_json() == graph.to_json()
    for question in ("When must the Seller deliver?", "What must the Buyer pay?"):
        answer = ask(graph, question)
        assert answer.matches
        assert answer == ask(complete, question)


def test_a_question_does_not_require_every_extractor():
    engine = default_engine()
    kinds = graph_kinds(engine=engine)
    assert "clause.part_of" in kinds
    assert "term.refers_to" in kinds
    assert "reference.points_to" in kinds
    assert "mention.refers_to" in kinds
    assert "obligation" in kinds
    assert "citation" not in kinds
    selected = engine.plan("en", kinds=kinds)
    assert len(selected.steps) < len(engine.plan("en").steps)
    assert not selected.issues


class _Terms:
    spec = ExtractorSpec(
        id="local.definitions",
        version="1.0.0",
        kinds=frozenset({"term.definition", "custom.use"}),
        locales=frozenset({"en"}),
    )

    def extract(self, view, context):
        yield Candidate(kind="term.definition", start=0, end=4)
        if "custom.use" in context.wanted:
            pos = view.text.rindex("Rent")
            yield Candidate(kind="custom.use", start=pos, end=pos + 4)


class _Uses:
    spec = LinkerSpec(
        id="local.uses",
        version="1.0.0",
        locales=frozenset({"en"}),
        depends_on=frozenset({"term.definition", "custom.use"}),
        relations=frozenset({"term.refers_to"}),
    )

    def link(self, document, context):
        (term,) = context.results("term.definition")
        (use,) = context.results("custom.use")
        yield RelationCandidate(kind="term.refers_to", source_id=use.id, target_id=term.id)


class _Rights:
    spec = ExtractorSpec(
        id="local.rights",
        version="1.0.0",
        kinds=frozenset({"right.renewal"}),
        locales=frozenset({"en-GB"}),
    )

    def extract(self, view, context):
        yield Candidate(kind="right.renewal", start=view.text.index("Tenant"), end=len(view.text))


class _Unrelated:
    spec = ExtractorSpec(
        id="local.unrelated",
        version="1.0.0",
        locales=frozenset({"und"}),
        kinds=frozenset({"address"}),
    )

    def extract(self, view, context):
        raise AssertionError("unrelated extractor ran")


@pytest.mark.parametrize("locale", ["en-GB", "en", "fr"])
def test_only_request_available_kinds_and_keep_custom_link_targets(locale):
    registry = Registry()
    registry.add(_Terms())
    registry.add_linker(_Uses())
    registry.add(_Rights())
    registry.add(_Unrelated())
    engine = Engine(registry)
    kinds = graph_kinds(locale=locale, engine=engine)
    text = "Rent means the monthly charge. Tenant may renew at the same Rent."
    facts = facts_from_result(extract(text, kinds=kinds, locale=locale, engine=engine))
    if locale == "fr":
        assert not kinds
        assert not facts.terms
    else:
        assert "term.refers_to" in kinds
        assert "custom.use" not in kinds
        (term,) = facts.terms
        assert term.uses == ((text.rindex("Rent"), text.rindex("Rent") + 4),)
    if locale == "en-GB":
        assert "right.renewal" in kinds
        assert [n.kind for n in facts.norms] == ["right"]
    else:
        assert "right.renewal" not in kinds
        assert not facts.norms
