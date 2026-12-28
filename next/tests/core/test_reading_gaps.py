"""An omitted stretch of a file must not connect otherwise unrelated words."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from lexnext import (
    Annotation,
    Block,
    Candidate,
    Document,
    Link,
    Origin,
    Part,
    RelationCandidate,
    Span,
    extract,
)

from .fakes import Fake, PairLinker, engine, finder, spec


def test_only_a_marked_gap_breaks_a_match_even_in_a_normalised_view():
    text = "REF-\n\n  […]\n  0042"
    own = engine(finder("t.x", r"REF- \[…\] \d+", view="whitespace"))
    assert extract(text, locale="en", engine=own)[0].text == text
    start = text.index("[")
    doc = Document(text, annotations=(Annotation("reading.gap", start, start + 3),))
    result = extract(doc, locale="en", engine=own)
    assert not result
    assert [i.code for i in result.issues] == ["reading_gap"]


def test_a_gap_breaks_context_as_well_as_matches():
    def depends(view, context):
        if "a" in view.text:
            for hit in context.results("b"):
                yield Candidate(kind="both", start=hit.start, end=hit.end)

    own = engine(
        finder("t.a", "a", "a"),
        finder("t.b", "b", "b"),
        Fake(spec("t.depends", "both", depends_on={"b"}), depends),
        setup=lambda registry: registry.add_linker(PairLinker()),
    )
    text = "a[…]b"
    doc = Document(text, annotations=(Annotation("reading.gap", 1, 4),))
    assert extract(text, locale="en", engine=own).relations
    result = extract(doc, locale="en", engine=own)
    assert [e.text for e in result] == ["a", "b"]
    assert not result.relations


def test_positions_ids_parts_and_links_are_in_the_whole_document():
    def connected(view, context):
        for i, letter in enumerate(view.text):
            if letter == "d":
                yield Candidate(kind="def", start=i, end=i + 1, key=str(i))
            if letter == "u":
                yield Candidate(
                    kind="use",
                    start=i,
                    end=i + 1,
                    evidence=(Span(i - 2, i + 1),),
                    parts=(Part("where", i - 2, i - 1),),
                    links=(Link(kind="to", key=str(i - 2)),),
                )

    own = engine(Fake(spec("t.link", kinds={"def", "use"}, relations={"to"}), connected))
    text = "d u[…]d u"
    doc = Document(text, annotations=(Annotation("reading.gap", 3, 6),))
    full = extract(text, locale="en", engine=own)
    result = extract(doc, locale="en", engine=own)
    assert result.document is doc
    assert len(result) == len({e.id for e in result}) == 4
    assert result.extractions == full.extractions
    assert result.relations == full.relations


def test_every_section_has_its_own_structure_and_word_coordinates():
    seen = []

    def observe(view, context):
        seen.append(context.document)
        return ()

    own = engine(Fake(spec("t.observe"), observe))
    doc = Document(
        "a[…]b",
        source_id="example",
        blocks=(Block("parent", "clause", 0, 5), Block("child", "heading", 4, 5, "parent")),
        origins=(Origin(4, 5, "here"),),
        annotations=(Annotation("bold", 4, 5), Annotation("reading.gap", 1, 4)),
    )
    extract(doc, locale="en", engine=own)
    assert [part.text for part in seen] == ["a", "b"]
    assert seen[1].blocks == (Block("child", "heading", 0, 1),)
    assert seen[1].annotations == (Annotation("bold", 0, 1),)
    assert seen[1].origins == (Origin(0, 1, "here"),)
    assert seen[1].source_id == "example"


@given(st.lists(st.tuples(st.integers(0, 12), st.integers(0, 12)), min_size=1, max_size=12))
def test_overlapping_and_out_of_order_gaps_keep_every_unmarked_position(pairs):
    gaps = tuple(Annotation("reading.gap", min(a, b), max(a, b)) for a, b in pairs)
    doc = Document("abcdefghijkz", annotations=gaps)
    own = engine(finder("t.x", r"."))
    result = extract(doc, locale="en", engine=own)
    assert [e.start for e in result] == [
        i for i in range(len(doc.text)) if not any(g.start <= i < g.end for g in gaps)
    ]


def test_links_keep_their_evidence_and_never_reuse_a_local_id():
    class Evidence(PairLinker):
        def link(self, document, context):
            for c in super().link(document, context):
                yield RelationCandidate(
                    kind=c.kind,
                    source_id=c.source_id,
                    target_id=c.target_id,
                    evidence=(Span(0, len(document.text)),),
                )

    own = engine(
        finder("t.a", "a", "a"),
        finder("t.b", "b", "b"),
        setup=lambda registry: registry.add_linker(Evidence()),
    )
    doc = Document("a b[…]a b", annotations=(Annotation("reading.gap", 3, 6),))
    result = extract(doc, locale="en", engine=own)
    left, right = result.relations
    assert left.id != right.id
    assert left.evidence == (Span(0, 3),)
    assert right.evidence == (Span(6, 9),)
    assert (right.source_id, right.target_id) == (result[2].id, result[3].id)
