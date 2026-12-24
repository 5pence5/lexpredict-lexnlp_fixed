from __future__ import annotations

import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lexnext import (
    Block,
    Candidate,
    ConfigurationError,
    DependencyCycleError,
    Document,
    DuplicateIdError,
    Engine,
    ExtractorError,
    Link,
    Part,
    Registry,
    Span,
    TextValue,
    UncalibratedError,
    UnknownExtractorError,
    UnknownKindError,
    UnsupportedLocaleError,
    extract,
)

from .fakes import Fake, PairLinker, Words, engine, finder, spec
from .test_positions import ANY_TEXT


def found(result):
    return [(e.kind, e.start, e.end) for e in result]


@given(ANY_TEXT)
def test_slices_always_equal_text(text):
    for view in ("source", "whitespace"):
        result = extract(
            text, locale="en", engine=engine(finder("t.words", r"\S+(?: \S+)?", view=view))
        )
        assert bool(result) == bool(text.split())
        for e in result:
            assert text[e.start : e.end] == e.text


def test_match_across_line_breaks_returns_the_original():
    result = extract(
        "see REF-\n\n  0042.",
        locale="en",
        engine=engine(finder("t.x", r"REF- \d+", view="whitespace")),
    )
    assert result[0].text == "REF-\n\n  0042"


# Locales


def test_locale_fallback():
    english = engine(finder("t.en", "x", locale="en"))
    result = extract("x", locale="en-GB", engine=english)
    assert result[0].locale == "en-GB"
    assert result[0].provenance.locale == "en"
    with pytest.raises(UnsupportedLocaleError, match="en"):
        extract("x", locale="es", kinds=["ref"], engine=english)
    british = engine(finder("t.gb", "x", locale="en-GB"))
    for sibling in ("en", "en-US"):
        with pytest.raises(UnsupportedLocaleError):
            extract("x", locale=sibling, kinds=["ref"], engine=british)
        assert not extract("x", locale=sibling, engine=british)


def test_closest_locale_wins_for_each_kind():
    both = engine(
        finder("t.gb", "x", locale="en-GB"),
        finder("t.en", "x", locale="en"),
        finder("t.other", "x", kind="other", locale="en"),
    )
    result = extract("x", locale="EN-gb", engine=both, overlaps="all")
    assert {e.provenance.extractor_id for e in result} == {"t.gb", "t.other"}


def test_bad_names_raise():
    one = engine(finder("t.date", "x", kind="date.effective"))
    with pytest.raises(UnknownKindError, match=r"date\.effective"):
        extract("x", locale="en", kinds=["date.efective"], engine=one)
    with pytest.raises(UnknownExtractorError, match=r"t\.date"):
        extract("x", locale="en", extractors=["t.dat"], engine=one)
    with pytest.raises(TypeError):
        extract("x", locale="en", kinds="date", engine=one)
    with pytest.raises(ValueError, match="BCP 47"):
        extract("x", locale="not a locale", engine=one)
    assert len(extract("x", locale="en", kinds=["date"], engine=one)) == 1


# Failures


def two_then_fail(view, context):
    yield Candidate(kind="ref", start=0, end=1)
    yield Candidate(kind="ref", start=1, end=2)
    raise RuntimeError("SECRET")


def test_failure_contributes_nothing(caplog):
    broken = engine(
        Fake(spec("t.bad"), two_then_fail),
        finder("t.good", "S", kind="good"),
        finder("t.next", "S", kind="next", depends_on={"ref"}),
        finder("t.after", "S", kind="after", depends_on={"next"}),
        finder("t.soft", "S", kind="soft", uses={"ref"}),
    )
    with caplog.at_level(logging.DEBUG, logger="lexnext"):
        result = extract("SECRET", locale="en", engine=broken, on_error="collect")
    assert found(result) == [("good", 0, 1), ("soft", 0, 1)]
    assert [(i.code, i.extractor_id) for i in result.issues] == [
        ("extractor_failed", "t.bad"),
        ("dependency_failed", "t.next"),
        ("dependency_failed", "t.after"),
    ]
    assert "SECRET" not in caplog.text + str(result.issues)
    with pytest.raises(ExtractorError) as caught:
        extract("SECRET", locale="en", engine=broken)
    assert "SECRET" not in str(caught.value) + repr(caught.value)
    assert isinstance(caught.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    "candidate",
    [
        {"start": 0, "end": 0},
        {"start": -1, "end": 1},
        {"start": 0, "end": 99},
        {"start": 0, "end": 7},
        {"start": 6, "end": 8},
        {"start": 0.0, "end": 1},
        {"kind": "SECRET"},
        {"value": "SECRET"},
        {"value": 1.5},
        {"alternatives": (TextValue("a"),)},
        {"value": TextValue("a"), "alternatives": ("SECRET",)},
        {"raw_score": float("nan")},
        {"raw_score": True},
        {"attributes": {"a": 1.5}},
        {"parts": (Part("a", 5, 7),)},
        {"parts": (Part("a", 0, 1, "SECRET"),)},
        {"evidence": (Span(6, 7),)},
        {"links": (Link(kind="undeclared", key="k"),)},
        {"links": (Link(kind="to", key="missing"),)},
        {"links": (Link(kind="to", block_id="missing"),)},
        {"links": (Link(kind="to", extraction_id="missing"),)},
    ],
)
def test_bad_candidates_are_errors(candidate):
    values = {"kind": "ref", "start": 0, "end": 1, **candidate}
    bad = engine(Fake(spec("t.bad", relations={"to"}), lambda v, c: [Candidate(**values)]))
    with pytest.raises(ExtractorError) as caught:
        extract("SECRET text", locale="en", engine=bad)
    assert "SECRET" not in str(caught.value)


def test_not_a_candidate():
    with pytest.raises(ExtractorError, match="Candidate"):
        extract("x", locale="en", engine=engine(Fake(spec("t.bad"), lambda v, c: [(0, 1)])))


# Building the engine


def test_cycles_duplicates_and_missing_pieces():
    with pytest.raises(DependencyCycleError):
        engine(finder("t.a", "x", "a", depends_on={"b"}), finder("t.b", "x", "b", depends_on={"a"}))
    with pytest.raises(DependencyCycleError):
        engine(finder("t.a", "x", "a", uses={"a"}))
    with pytest.raises(DuplicateIdError):
        engine(finder("t.a", "x"), finder("t.a", "y"))
    with pytest.raises(ConfigurationError, match="layer"):
        engine(finder("t.a", "x", layers={"sentences"}))
    with pytest.raises(ConfigurationError, match="view"):
        engine(finder("t.a", "x", view="nope"))


def test_engine_is_a_snapshot():
    registry = Registry()
    registry.add(finder("t.a", "x"))
    snapshot = Engine(registry)
    registry.add(finder("t.b", "y"))
    assert len(extract("xy", locale="en", engine=snapshot)) == 1


def test_supported():
    known = engine(
        finder("t.a", "x", "a", locale="en"),
        finder("t.b", "x", "b"),
        setup=lambda r: r.add_linker(PairLinker()),
    ).supported()
    assert [(k.kind, k.locales, k.extractor_ids, k.is_relation) for k in known] == [
        ("a", ("en",), ("t.a",), False),
        ("b", ("und",), ("t.b",), False),
        ("pair", ("und",), ("fake.pairs",), True),
    ]


def test_missing_dependency():
    lonely = engine(finder("t.a", "x", "a", depends_on={"b"}), finder("t.c", "x", "c"))
    result = extract("x", locale="en", engine=lonely)
    assert found(result) == [("c", 0, 1)]
    assert [(i.code, i.extractor_id) for i in result.issues] == [("dependency_unavailable", "t.a")]
    for choice in ({"kinds": ["a"]}, {"extractors": ["t.a"]}):
        with pytest.raises(UnsupportedLocaleError):
            extract("x", locale="en", engine=lonely, **choice)


# Dependencies, layers and context


def test_dependencies_run_first_and_stay_hidden():
    seen = []

    def run(view, context):
        seen.extend(e.text for e in context.results("b"))
        yield Candidate(kind="a", start=0, end=1)

    chained = engine(Fake(spec("t.a", "a", depends_on={"b"}), run), finder("t.b", "y", "b.sub"))
    result = extract("xyy", locale="en", kinds=["a"], engine=chained)
    assert found(result) == [("a", 0, 1)]
    assert seen == ["y", "y"]
    assert len(extract("xyy", locale="en", engine=chained)) == 3


def test_plugins_are_told_which_kinds_are_wanted():
    seen = []

    def run(view, context):
        seen.append(set(context.wanted))
        return ()

    two = Fake(spec("t.two", kinds=frozenset({"a", "b"})), run)
    reader = Fake(spec("t.reader", "c", uses=frozenset({"b"})), lambda view, context: ())
    both = engine(two, reader)
    both.extract("text", kinds=["a"], locale="en")
    both.extract("text", kinds=["c"], locale="en")
    both.extract("text", kinds=["a", "c"], locale="en")
    both.extract("text", locale="en")
    assert seen == [{"a"}, {"b"}, {"a", "b"}, {"a", "b"}]


def test_context_refuses_undeclared_reads():
    for read in (lambda c: c.results("b"), lambda c: c.layer("words")):
        nosy = engine(
            Fake(spec("t.a", "a"), lambda v, c, read=read: read(c)),
            finder("t.b", "x", "b"),
            setup=lambda r: r.add_layer(Words()),
        )
        with pytest.raises(ExtractorError) as caught:
            extract("x", locale="en", engine=nosy)
        assert isinstance(caught.value.__cause__, LookupError)


def test_layers_are_built_once_per_view():
    def run(view, context):
        return [Candidate(kind="ref", start=s.start, end=s.end) for s in context.layer("words")]

    words = Words()
    layered = engine(
        Fake(spec("t.a", layers={"words"}), run),
        Fake(spec("t.b", layers={"words"}), run),
        Fake(spec("t.c", layers={"words"}, view="whitespace"), run),
        setup=lambda r: r.add_layer(words),
    )
    result = extract("one\n\ntwo", locale="en", engine=layered)
    assert [e.text for e in result] == ["one", "two"]
    assert words.built == 2


def test_view_positions_of_earlier_results():
    seen = []

    def run(view, context):
        seen.extend(
            view.text[s.start : s.end]
            for e in context.results("b")
            if (s := context.to_view(e.span))
        )
        return []

    extract(
        "a \n\n target",
        locale="en",
        engine=engine(
            Fake(spec("t.a", "a", depends_on={"b"}, view="whitespace"), run),
            finder("t.b", "target", "b"),
        ),
    )
    assert seen == ["target"]


# Triggers


@pytest.mark.parametrize(
    ("trigger", "text", "runs"),
    [
        ("ref-", "a REF-1", True),
        ("REF", "ref", True),
        ("é", "É", False),
        ("É", "xÉ", True),
        ("z", "x", False),
    ],
)
def test_triggers(trigger, text, runs):
    result = extract(text, locale="en", engine=engine(finder("t.a", r"\S", triggers={trigger})))
    assert bool(result) is runs


# Overlaps


def test_longest_wins_and_kinds_do_not_compete():
    mixed = [finder("t.long", "abc"), finder("t.short", "bcd|b"), finder("t.other", "ab", "other")]
    assert found(extract("abcd", locale="en", engine=engine(*mixed))) == [
        ("ref", 0, 3),
        ("other", 0, 2),
    ]
    assert len(extract("abcd", locale="en", engine=engine(*mixed), overlaps="all")) == 3


@pytest.mark.parametrize(
    ("priorities", "winner"), [((0, 5), "t.b"), ((5, 0), "t.a"), ((1, 1), "t.a")]
)
def test_ties_do_not_depend_on_registration_order(priorities, winner):
    pair = [
        finder("t.a", "x", priority=priorities[0]),
        finder("t.b", "x", priority=priorities[1]),
    ]
    for order in (pair, pair[::-1]):
        result = extract("x", locale="en", engine=engine(*order))
        assert [e.provenance.extractor_id for e in result] == [winner]


@given(st.lists(st.tuples(st.integers(0, 30), st.integers(1, 8)), max_size=25))
def test_winners_match_a_simple_greedy_reference(spans):
    text = "x" * 40
    result = extract(
        text,
        locale="en",
        engine=engine(
            Fake(
                spec("t.a"),
                lambda v, c: [Candidate(kind="ref", start=s, end=s + n) for s, n in spans],
            )
        ),
    )
    kept = []
    for length, start in sorted(((-n, s) for s, n in set(spans))):
        if all(start - length <= a or b <= start for a, b in kept):
            kept.append((start, start - length))
    assert [(e.start, e.end) for e in result] == sorted(kept)


def test_nested_kinds_keep_their_overlaps():
    nested = engine(finder("t.a", "abc", nested=True), finder("t.b", "b"))
    assert len(extract("abc", locale="en", engine=nested)) == 2


def test_same_id_collapses_to_the_highest_score():
    def run(view, context):
        for score in (None, 0.2, 0.9, 0.5):
            yield Candidate(kind="ref", start=0, end=1, raw_score=score)

    result = extract("x", locale="en", engine=engine(Fake(spec("t.a"), run)), overlaps="all")
    assert [e.raw_score for e in result] == [0.9]


# Confidence


def table(version="1.0.0", kind="ref", plugin="t.a", **groups):
    return {
        "schema": "calibration/1",
        "extractor_id": plugin,
        "extractor_version": version,
        "kind": kind,
        "locale": "und",
        "groups": groups or {"*": {"knots": [[0.0, 0.1], [0.5, 0.6], [1.0, 0.95]]}},
        "fitted_on": {"dataset": "none", "examples": 10, "date": "2026-12-23"},
    }


def with_table(data, score=None, **more):
    return engine(finder("t.a", "x", score=score, **more), setup=lambda r: r.add_calibration(data))


@pytest.mark.parametrize(
    ("score", "expected"),
    [(-1, 0.1), (0.0, 0.1), (0.25, 0.35), (0.5, 0.6), (2, 0.95), (None, None)],
)
def test_calibration_curve(score, expected):
    (e,) = extract("x", locale="en", engine=with_table(table(), score))
    assert e.confidence == (None if expected is None else pytest.approx(expected))


def test_calibration_needs_an_exact_match():
    (e,) = extract(
        "x", locale="en", engine=with_table(table(version="1.0.0"), 0.5, version="1.0.1")
    )
    assert e.confidence is None
    assert e.raw_score == 0.5
    (e,) = extract("x", locale="en", engine=with_table(table(plain={"constant": 0.97})))
    assert e.confidence == 0.97
    (e,) = extract("x", locale="en", engine=with_table(table(other={"constant": 0.97})))
    assert e.confidence is None


def test_min_confidence():
    plain = engine(finder("t.a", "x"))
    assert extract("x", locale="en", engine=plain)[0].confidence is None
    with pytest.raises(UncalibratedError):
        extract("x", locale="en", engine=plain, min_confidence=0.5)
    assert extract("x", locale="en", engine=plain, min_confidence=0.5, on_uncalibrated="keep")
    assert not extract("x", locale="en", engine=plain, min_confidence=0.5, on_uncalibrated="drop")
    measured = with_table(table(), 0.5)
    assert extract("x", locale="en", engine=measured, min_confidence=0.6)
    assert not extract("x", locale="en", engine=measured, min_confidence=0.61)


@pytest.mark.parametrize(
    "groups",
    [
        {"*": {"constant": 1.5}},
        {"*": {"constant": 0.5, "knots": [[0, 1]]}},
        {"*": {"knots": []}},
        {"*": {"knots": [[0, 0.5], [0, 0.6]]}},
        {"*": {"knots": [[0, 0.5], [1, 0.4]]}},
        {"*": {"knots": [[float("nan"), 0.5]]}},
    ],
)
def test_bad_calibrations_raise(groups):
    with pytest.raises(ValueError, match="calibration"):
        Registry().add_calibration(table(**groups))


# Relations


def pairs(**more):
    return engine(
        finder("t.a", "a", "a", score=0.5),
        finder("t.b", "b", "b", score=0.5),
        setup=lambda r: (r.add_linker(PairLinker()), more.get("setup", lambda _: None)(r)),
    )


def test_linker():
    result = extract("a b", locale="en", engine=pairs())
    (relation,) = result.relations
    assert relation.source_id == result.of_kind("a")[0].id
    assert result.get(relation.target_id) is result.of_kind("b")[0]
    assert result.relations_from(relation.source_id, "pair") == (relation,)
    assert not extract("a b", locale="en", kinds=["a"], engine=pairs()).relations
    asked = extract("a b", locale="en", kinds=["pair"], engine=pairs())
    assert asked.relations == result.relations
    assert asked.extractions == result.extractions


def test_relation_goes_with_either_end():
    def setup(registry):
        registry.add_calibration(table(plugin="t.a", kind="a", plain={"constant": 0.9}))
        registry.add_calibration(table(plugin="t.b", kind="b", plain={"constant": 0.4}))
        registry.add_calibration(
            table(plugin="fake.pairs", kind="pair", **{"*": {"constant": 0.9}})
        )

    measured = pairs(setup=setup)
    assert len(extract("a b", locale="en", engine=measured, min_confidence=0.3).relations) == 1
    result = extract("a b", locale="en", engine=measured, min_confidence=0.5)
    assert found(result) == [("a", 0, 1)]
    assert not result.relations


def linked(view, context):
    yield Candidate(kind="def", start=0, end=1, key="d")
    yield Candidate(kind="use", start=2, end=3, links=(Link(kind="to", key="d"),))
    yield Candidate(kind="use", start=4, end=5, links=(Link(kind="to", block_id="b"),))


def test_links_between_candidates_and_to_blocks():
    document = Document("d u v", blocks=(Block("b", "clause", 0, 5),))
    own = engine(Fake(spec("t.a", kinds={"def", "use"}, relations={"to"}), linked))
    result = extract(document, locale="en", engine=own)
    assert [(r.target_type, r.target_id) for r in result.relations] == [
        ("extraction", result[0].id),
        ("block", "b"),
    ]
    only_uses = extract(document, locale="en", kinds=["use"], engine=own)
    assert [r.target_type for r in only_uses.relations] == ["block"]
    by_relation = extract(document, locale="en", kinds=["to"], engine=own)
    assert by_relation == result


def test_link_to_a_result_of_another_extractor():
    def run(view, context):
        target = context.results("b")[0]
        yield Candidate(kind="a", start=0, end=1, links=(Link(kind="to", extraction_id=target.id),))

    both = engine(
        Fake(spec("t.a", "a", depends_on={"b"}, relations={"to"}), run), finder("t.b", "b", "b")
    )
    result = extract("a b", locale="en", engine=both)
    assert result.relations[0].target_id == result.of_kind("b")[0].id


def test_link_to_an_overlap_loser_disappears():
    def run(view, context):
        yield Candidate(kind="def", start=0, end=1, key="d")
        yield Candidate(kind="def", start=0, end=3)
        yield Candidate(kind="use", start=4, end=5, links=(Link(kind="to", key="d"),))

    own = engine(Fake(spec("t.a", kinds={"def", "use"}, relations={"to"}), run))
    assert not extract("d d u", locale="en", engine=own).relations
    assert len(extract("d d u", locale="en", engine=own, overlaps="all").relations) == 1


# Repeatability


def test_threads_sharing_one_engine():
    shared = engine(finder("t.a", r"a\d+", "a"), finder("t.b", r"\d+", "b", depends_on={"a"}))
    texts = [f"a{i} and a{i + 1}" for i in range(200)]
    serial = [extract(t, locale="en", engine=shared) for t in texts]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(lambda t: extract(t, locale="en", engine=shared), texts)) == serial


def test_ids_do_not_depend_on_the_hash_seed():
    code = (
        "from tests.core.fakes import engine, finder\nfrom lexnext import extract\n"
        "e = engine(finder('t.a', 'x'), finder('t.b', 'y', 'b'))\n"
        "print(extract('x\\u00e9y', locale='en', engine=e).to_json())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONHASHSEED": seed, "PYTHONPATH": "."},
            check=True,
            capture_output=True,
        ).stdout
        for seed in ("0", "1", "2")
    }
    assert len(outputs) == 1
