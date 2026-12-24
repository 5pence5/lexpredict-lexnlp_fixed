"""One test for each defect found in the first review."""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

import pytest

from lexnext import (
    Block,
    Candidate,
    DependencyCycleError,
    Document,
    ExtractionResult,
    ExtractorError,
    IdentifierValue,
    Link,
    LinkerSpec,
    MoneyValue,
    PercentValue,
    ReferenceValue,
    Registry,
    RelationCandidate,
    TextValue,
    UnsupportedLocaleError,
    ViewBuilder,
    extract,
    extract_many,
)
from lexnext.core.values import value_type
from lexnext.testing import check_hostile
from tests.clock import least_seconds

from .fakes import (
    Fake,
    PairLinker,
    batch_engine,
    engine,
    finder,
    slow_loading_engine,
    spec,
    unsendable_engine,
)


def ids(result):
    return [e.provenance.extractor_id for e in result]


# Choosing extractors


def reader(plugin_id, kind, reads, seen):
    def run(view, context):
        seen.append([e.kind for e in context.results(reads)])
        yield Candidate(kind=kind, start=0, end=1)

    return Fake(spec(plugin_id, kind, uses={reads}), run)


def test_sub_kinds_can_read_their_parent():
    seen = []
    dates = engine(
        finder("t.date", "x", "date"),
        reader("t.effective", "date.effective", "date", seen),
        reader("t.expiry", "date.expiry", "date", seen),
    )
    assert len(extract("x", locale="en", engine=dates)) == 3
    assert seen == [["date"], ["date"]]


def test_a_circle_is_named_when_the_engine_is_built():
    with pytest.raises(DependencyCycleError, match=r"t\.a -> t\.b -> t\.a"):
        engine(finder("t.a", "x", "a", uses={"b"}), finder("t.b", "x", "b", uses={"a"}))


def test_naming_extractors_does_not_change_dependencies():
    three = engine(
        finder("t.a1", "x", "a", locale="en-GB"),
        finder("t.a2", "x", "a", locale="en", depends_on={"b"}),
        finder("t.b", "x", "b", locale="en-GB", depends_on={"a"}),
    )
    result = extract("x", locale="en-GB", extractors=["t.a2", "t.b"], engine=three)
    assert ids(result) == ["t.a2", "t.b"]


def test_general_extractor_replaces_one_that_cannot_run():
    both = engine(
        finder("t.gen", "x", "a", locale="en"),
        finder("t.gb", "x", "a", locale="en-GB", depends_on={"nothing"}),
    )
    assert ids(extract("x", locale="en-GB", kinds=["a"], engine=both)) == ["t.gen"]


def test_any_language_runs_next_to_a_language():
    both = engine(finder("t.any", "x"), finder("t.en", "y", locale="en"))
    assert ids(extract("x y", locale="en-GB", engine=both)) == ["t.any", "t.en"]


def test_unused_dependencies_do_not_run():
    def fail(view, context):
        raise RuntimeError

    mixed = engine(
        finder("t.c", "x", "c", depends_on={"aa", "zz"}),
        finder("t.d", "x", "c"),
        Fake(spec("t.dep", "aa"), fail),
    )
    assert ids(extract("x", locale="en", kinds=["c"], engine=mixed)) == ["t.d"]


def test_declared_locale_keeps_its_spelling():
    british = engine(finder("t.gb", "x", locale="en-GB"))
    assert extract("x", locale="EN-gb", engine=british)[0].provenance.locale == "en-GB"


def test_generators_are_accepted():
    one = engine(finder("t.a", "x", "a"))
    assert extract("x", locale="en", kinds=(k for k in ["a"]), engine=one)
    assert extract("x", locale="en", extractors=(k for k in ["t.a"]), engine=one)


def test_unmet_finds_typing_errors():
    assert engine(finder("t.a", "x", uses={"daet"})).unmet() == (("t.a", "daet"),)


# Relations


def pairs():
    return engine(
        finder("t.a", "a", "a"),
        finder("t.b", "b", "b"),
        setup=lambda r: r.add_linker(PairLinker()),
    )


def test_naming_a_linker_returns_its_relations():
    result = extract("a b", locale="en", extractors=["fake.pairs"], engine=pairs())
    assert len(result.relations) == 1
    assert ids(result) == ["t.a", "t.b"]
    with pytest.raises(UnsupportedLocaleError, match="chosen"):
        extract("a b", locale="en", kinds=["pair"], extractors=["t.a"], engine=pairs())


def test_naming_an_extractor_keeps_links_to_others():
    def run(view, context):
        yield Candidate(
            kind="a",
            start=0,
            end=1,
            links=(Link(kind="to", extraction_id=context.results("b")[0].id),),
        )

    both = engine(
        Fake(spec("t.a", "a", depends_on={"b"}, relations={"to"}), run), finder("t.b", "b", "b")
    )
    result = extract("a b", locale="en", extractors=["t.a"], engine=both)
    assert len(result.relations) == 1
    assert ids(result) == ["t.a", "t.b"]


def test_a_kind_request_does_not_mean_relations():
    def run(view, context):
        yield Candidate(
            kind="o.a",
            start=0,
            end=1,
            links=(Link(kind="o.to", extraction_id=context.results("b")[0].id),),
        )

    both = engine(
        Fake(spec("t.a", "o.a", depends_on={"b"}, relations={"o.to"}), run), finder("t.b", "b", "b")
    )
    assert ids(extract("a b", locale="en", kinds=["o"], engine=both)) == ["t.a"]


@pytest.mark.parametrize("bad", [{"raw_score": float("nan")}, {"rule_id": 5}])
def test_bad_links_are_isolated(bad):
    def run(view, context):
        yield Candidate(
            kind="ref", start=0, end=1, key="k", links=(Link(kind="to", key="k", **bad),)
        )

    broken = engine(Fake(spec("t.a", relations={"to"}), run))
    result = extract("x", locale="en", engine=broken, on_error="collect")
    assert [i.code for i in result.issues] == ["invalid_candidate"]


def test_wrong_target_type_is_an_error():
    @dataclass
    class Wrong:
        spec = LinkerSpec(
            id="t.l", version="1", relations={"pair"}, locales={"und"}, depends_on={"a"}
        )

        def link(self, document, context):
            (a,) = context.results("a")
            yield RelationCandidate(
                kind="pair", source_id=a.id, target_id=a.id, target_type="blcok"
            )

    wrong = engine(finder("t.a", "a", "a"), setup=lambda r: r.add_linker(Wrong()))
    with pytest.raises(ExtractorError, match="target_type"):
        extract("a", locale="en", engine=wrong)


def test_ends_go_when_confidence_removes_the_relation():
    result = extract(
        "a b",
        locale="en",
        kinds=["pair"],
        engine=pairs(),
        min_confidence=0.5,
        on_uncalibrated="drop",
    )
    assert not result
    assert not result.relations


# Views, overlaps and repeated reads


def test_a_view_must_have_its_registered_name():
    def build(document):
        builder = ViewBuilder(document)
        builder.delete(3)
        builder.keep_until(len(document.text))
        return builder.build("source")

    odd = engine(finder("t.a", "REF", view="acme.v"), setup=lambda r: r.add_view("acme.v", build))
    with pytest.raises(ExtractorError, match=r"acme\.v"):
        extract("xxxREF", locale="en", engine=odd)


def test_nested_only_exempts_its_own_results():
    three = engine(finder("t.a", "abc"), finder("t.b", "b"), finder("t.c", "zz", nested=True))
    assert ids(extract("abc", locale="en", engine=three)) == ["t.a"]


def test_results_are_merged_once():
    seen = set()

    def run(view, context):
        seen.update(id(context.results("b")) for _ in range(3))
        return []

    extract(
        "x",
        locale="en",
        engine=engine(
            Fake(spec("t.a", "a", uses={"b"}), run),
            finder("t.b", "x", "b.one"),
            finder("t.c", "x", "b.two"),
        ),
    )
    assert len(seen) == 1


def test_part_from_another_result_uses_view_positions():
    def run(view, context):
        (target,) = context.results("b")
        yield Candidate(kind="a", start=0, end=1, parts=(context.part("target", target),))

    both = engine(
        Fake(spec("t.a", "a", depends_on={"b"}, view="whitespace"), run), finder("t.b", "ABC", "b")
    )
    text = "x \n\n\n ABC BCD"
    (part,) = extract(text, locale="en", kinds=["a"], engine=both)[0].parts
    assert text[part.start : part.end] == "ABC"
    assert part.value == TextValue("ABC")


def test_optional_layers():
    def run(view, context):
        assert context.layer("sentences") == ()
        yield Candidate(kind="ref", start=0, end=1)

    alone = engine(Fake(spec("t.a", optional_layers={"sentences"}), run))
    assert len(extract("x", locale="en", engine=alone)) == 1


# Documents and results


def test_block_at_prefers_the_child_in_any_order():
    parent = Block("p", "clause", 0, 5)
    child = Block("c", "clause.text", 0, 5, parent="p")
    for blocks in ((parent, child), (child, parent)):
        assert Document("abcde", blocks=blocks).block_at(1).id == "c"
    overlapping = (Block("a", "x", 0, 4), Block("b", "x", 1, 3), Block("c", "x", 2, 5))
    document = Document("abcde", blocks=overlapping)
    assert [document.block_at(i).id for i in range(5)] == ["a", "b", "b", "c", "c"]


def test_lookups_do_not_scan_everything():
    size = 20_000
    blocks = [Block("root", "body", 0, size)]
    blocks += [Block(f"b{i}", "clause", i, i + 1, parent="root") for i in range(size)]
    document = Document("x" * size, blocks=tuple(blocks))

    def look() -> None:
        assert all(document.block_at(i).id == f"b{i}" for i in range(size))

    assert least_seconds(look, 2) < 2


def test_newer_fields_are_ignored():
    result = extract("a b", locale="en", engine=pairs())
    data = result.to_dict()
    data["relations"][0]["new"] = 1
    data["relations"][0]["provenance"]["new"] = 1
    data["extractions"][0]["new"] = 1
    data["extractions"][0]["provenance"]["new"] = 1
    data["issues"].append({"code": "a", "message": "b", "extractor_id": None, "new": 1})
    again = ExtractionResult.from_dict(data, "a b")
    assert again.relations == result.relations
    assert again.extractions == result.extractions


# Values


class Mode(Enum):
    A = "a"


@dataclass(frozen=True)
class Org:
    name: str


@dataclass(frozen=True)
class Person:
    name: str
    role: str = ""


@dataclass(frozen=True)
class Twins:
    who: Org | Person


@dataclass(frozen=True)
class DecimalOrText:
    x: Decimal | str


@dataclass(frozen=True)
class EnumOrText:
    x: Mode | str


@dataclass(frozen=True)
class HasType:
    type: str


@dataclass(frozen=True)
class HasFloat:
    x: float


@dataclass(frozen=True)
class HasSet:
    x: frozenset[str]


@dataclass(frozen=True)
class Fine:
    x: Org | MoneyValue | PercentValue | int | bool | str | tuple[Org, ...] | None


@pytest.mark.parametrize("cls", [Twins, DecimalOrText, EnumOrText, HasType, HasFloat, HasSet])
def test_unsafe_value_classes_are_refused(cls):
    with pytest.raises(TypeError, match=cls.__name__):
        value_type("t.x", cls)


@pytest.mark.parametrize(
    "x", [Org("a"), MoneyValue(1, "GBP"), PercentValue(1), 1, True, "1", (Org("a"),), None]
)
def test_safe_unions_round_trip(x):
    registry = Registry()
    registry.add_value("t.fine", Fine)
    registry.add_value("t.fine", Fine)
    again = registry.codec.decode(registry.codec.encode(Fine(x)))
    assert again == Fine(x)
    assert type(again.x) is type(x)


def test_shared_values_check_their_fields():
    pairs_ = (("judge", "B"), ("judge", "A"))
    assert ReferenceValue("gb", fields=pairs_).fields == (("judge", "A"), ("judge", "B"))
    assert ReferenceValue("gb", pinpoint={"art": "5"}).pinpoint == (("art", "5"),)
    with pytest.raises(ValueError, match="form"):
        ReferenceValue("gb", form="bogus")
    for make in (
        lambda: TextValue(5),
        lambda: IdentifierValue("gb.vat", 5),
        lambda: ReferenceValue("gb", id=5),
        lambda: ReferenceValue("gb", fields={"a": 1}),
    ):
        with pytest.raises(TypeError):
            make()


def test_fraction_keeps_every_digit():
    digits = "1.2345678901234567890123456789012345"
    assert str(PercentValue(Decimal(digits)).fraction) == "0.012345678901234567890123456789012345"


# Batches

OPTIONS = {"locale": "en", "engine_factory": batch_engine, "workers": 2}


def test_loading_does_not_count_towards_the_time_limit():
    results = extract_many(
        ["x"] * 3, locale="en", workers=1, timeout=0.6, engine_factory=slow_loading_engine
    )
    assert [len(r) for r in results] == [1, 1, 1]


def test_results_do_not_wait_for_a_slow_source():
    read = 0

    def source():
        nonlocal read
        for i in range(12):
            read += 1
            time.sleep(0.15)
            yield f"REF-{i}"

    results = extract_many(source(), max_pending=12, **OPTIONS)
    next(results)
    assert read < 12
    assert len(list(results)) == 11


@pytest.mark.parametrize("problem", [OSError("disk"), None])
def test_work_before_a_failing_source_is_kept(problem):
    def source():
        yield from (f"REF-{i}" for i in range(5))
        if problem is None:
            yield None
        raise problem

    results = extract_many(source(), max_pending=16, **OPTIONS)
    assert [len(next(results)) for _ in range(5)] == [1] * 5
    with pytest.raises(TypeError if problem is None else OSError):
        next(results)


def test_unsendable_values_are_explained():
    with pytest.raises(ValueError, match="top level"):
        list(extract_many(["x"], locale="en", workers=2, engine_factory=unsendable_engine))


def test_one_text_is_not_a_batch():
    with pytest.raises(TypeError, match="several"):
        extract_many("REF-1", **OPTIONS)


def test_causes_survive():
    with pytest.raises(ExtractorError) as caught:
        list(extract_many(["FAIL"], **OPTIONS))
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_a_worker_killed_while_idle_costs_nothing():
    results = extract_many((f"REF-{i}" for i in range(6)), max_pending=1, **OPTIONS)
    next(results)
    import multiprocessing

    for process in multiprocessing.active_children():
        process.kill()
        process.join()
    assert [len(r) for r in results] == [1] * 5


# The test kit


def test_hostile_check_reports_endless_patterns():
    begin = time.perf_counter()
    with pytest.raises(AssertionError, match="letters"):
        check_hostile(finder("t.slow", r"(?:a+)+b"), seconds=0.3)
    assert time.perf_counter() - begin < 10
