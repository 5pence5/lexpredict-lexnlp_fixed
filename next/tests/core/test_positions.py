from __future__ import annotations

import itertools
import pickle

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext import (
    Annotation,
    Block,
    Document,
    Label,
    Origin,
    Span,
    UngroundedSpanError,
    ViewBuilder,
)
from lexnext.core.document import line_and_column, line_starts
from lexnext.core.views import whitespace_view

ANY_TEXT = st.text(
    alphabet=st.one_of(
        st.characters(),
        st.characters(min_codepoint=0xD800, max_codepoint=0xDFFF, categories=["Cs"]),
        st.sampled_from("\r\n\0\u0301 \U0001f600"),
    )
)


@given(ANY_TEXT)
def test_utf_offsets_round_trip(text):
    document = Document(text)
    for offset in range(len(text) + 1):
        utf8 = len(text[:offset].encode("utf-8", "surrogatepass"))
        utf16 = len(text[:offset].encode("utf-16-le", "surrogatepass")) // 2
        assert document.to_utf8(offset) == utf8
        assert document.from_utf8(utf8) == offset
        assert document.to_utf16(offset) == utf16
        assert document.from_utf16(utf16) == offset


def test_utf_offsets_in_long_text():
    text = "aé€\U0001f600" * 2000
    document = Document(text)
    for offset in (0, 1023, 1024, 1025, 4097, len(text) - 1, len(text)):
        utf8 = len(text[:offset].encode())
        assert document.to_utf8(offset) == utf8
        assert document.from_utf8(utf8) == offset


@pytest.mark.parametrize(
    ("method", "offset"), [("from_utf8", 1), ("from_utf16", 1), ("to_utf8", 2)]
)
def test_bad_offsets_raise(method, offset):
    with pytest.raises(ValueError, match="offset"):
        getattr(Document("\U0001f600"), method)(offset)


EDITS = st.lists(
    st.tuples(
        st.sampled_from(["keep", "replace", "delete", "insert"]),
        st.integers(0, 4),
        st.sampled_from(["", "x", "yz"]),
    ),
    max_size=12,
)


@st.composite
def edited(draw):
    """A text, a view of it, and the source range of every view character."""
    text = draw(st.text("ab \n\U0001f600", max_size=20))
    builder = ViewBuilder(Document(text))
    shown, ranges, position = "", [], 0
    for operation, wanted, new in [*draw(EDITS), ("keep", len(text), "")]:
        count = min(wanted, len(text) - position)
        if operation == "keep":
            builder.keep(count)
            shown += text[position : position + count]
            ranges += [(i, i + 1) for i in range(position, position + count)]
        elif operation == "replace":
            builder.replace(count, new)
            shown += new
            ranges += [(position, position + count)] * len(new)
        elif operation == "delete":
            builder.delete(count)
        else:
            builder.insert(new)
            shown += new
            ranges += [(position, position)] * len(new)
        if operation != "insert":
            position += count
    return builder.build("edited"), shown, ranges, text


@settings(max_examples=500)
@given(edited(), st.data())
def test_view_map_matches_simple_reference(case, data):
    view, shown, ranges, text = case
    assert view.text == shown
    if shown:
        start = data.draw(st.integers(0, len(shown) - 1))
        end = data.draw(st.integers(start + 1, len(shown)))
        grounded = [r for r in ranges[start:end] if r[0] < r[1]]
        if grounded:
            expected = Span(min(r[0] for r in grounded), max(r[1] for r in grounded))
            assert view.to_source(start, end) == expected
        else:
            with pytest.raises(UngroundedSpanError):
                view.to_source(start, end)
    if text:
        start = data.draw(st.integers(0, len(text) - 1))
        end = data.draw(st.integers(start + 1, len(text)))
        showing = [i for i, (a, b) in enumerate(ranges) if a < b and a < end and start < b]
        expected_view = Span(showing[0], showing[-1] + 1) if showing else None
        assert view.to_view(Span(start, end)) == expected_view


@given(ANY_TEXT)
def test_whitespace_view(text):
    shown = whitespace_view(Document(text)).text
    assert not any(a.isspace() and b.isspace() for a, b in itertools.pairwise(shown))
    assert all(c == " " for c in shown if c.isspace())
    assert shown.split() == text.split()


def test_view_must_cover_the_source():
    builder = ViewBuilder(Document("abc"))
    builder.keep(2)
    with pytest.raises(ValueError, match="whole source"):
        builder.build("short")
    with pytest.raises(ValueError, match="past the end"):
        builder.keep(2)


def test_document_rejects_bytes():
    with pytest.raises(TypeError):
        Document(b"abc")  # type: ignore[arg-type]


def clauses():
    return Document(
        "1. One\n(a) Two",
        blocks=(
            Block("c1", "clause", 0, 14, label=Label("1.", "1", (1,), "automatic")),
            Block("c1a", "clause", 7, 14, parent="c1", label=Label("(a)", "1(a)", (1, 1))),
        ),
        annotations=(Annotation("comment", 3, 6, "why?", {"author": "x"}),),  # type: ignore[arg-type]
        origins=(Origin(0, 14, "pdf:page=1", {"x": 1.5}),),  # type: ignore[arg-type]
    )


def test_document_structure():
    document = clauses()
    assert [b.id for b in document.children(None)] == ["c1"]
    assert [b.id for b in document.children("c1")] == ["c1a"]
    assert document.block_at(8).id == "c1a"
    assert document.block_at(0).id == "c1"
    assert document.block_at(0, 14).id == "c1"
    assert document.origins_of(1, 2)[0].locator == "pdf:page=1"
    assert document.annotations[0].attributes == (("author", "x"),)
    copy = pickle.loads(pickle.dumps(document))
    assert copy == document
    assert hash(copy) == hash(document)
    assert copy.block("c1a").label.full == "1(a)"


def test_only_shared_characters_give_spans_and_origins_an_overlap():
    # Include empty ranges, identical starts, nested ranges and touching ends.
    spans = [Span(a, b) for a in range(6) for b in range(a, 6)]
    origins = tuple(Origin(s.start, s.end, f"piece:{i}") for i, s in enumerate(spans) if len(s))
    document = Document("abcde", origins=origins)
    for span in spans:
        positions = set(range(span.start, span.end))
        for other in spans:
            assert span.overlaps(other) == bool(
                positions.intersection(range(other.start, other.end))
            )
        assert document.origins_of(span.start, span.end) == tuple(
            o for o in origins if positions.intersection(range(o.start, o.end))
        )


@pytest.mark.parametrize(
    "blocks",
    [
        (Block("a", "clause", 0, 99),),
        (Block("a", "clause", 0, 1), Block("a", "clause", 1, 2)),
        (Block("a", "clause", 0, 1, parent="b"),),
        (Block("a", "clause", 0, 1), Block("b", "clause", 0, 2, parent="a")),
        (Block("a", "clause", 0, 1, parent="b"), Block("b", "clause", 0, 1, parent="a")),
    ],
)
def test_bad_blocks_raise(blocks):
    with pytest.raises(ValueError, match="block"):
        Document("abc", blocks=blocks)


def test_lines():
    starts = line_starts("ab\n\ncd")
    assert starts == [0, 3, 4]
    assert [line_and_column(starts, i) for i in (0, 2, 3, 4, 5)] == [
        (1, 1),
        (1, 3),
        (2, 1),
        (3, 1),
        (3, 2),
    ]
