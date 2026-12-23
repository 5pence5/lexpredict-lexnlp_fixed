"""Small fake plug-ins shared by the core tests. Importable by batch workers."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from lexnext import (
    Candidate,
    Context,
    Engine,
    ExtractorSpec,
    LinkerSpec,
    Registry,
    RelationCandidate,
    Span,
    TextValue,
    TextView,
    ValueType,
)


@dataclass
class Fake:
    """An extractor made from a function."""

    spec: ExtractorSpec
    run: Callable[[TextView, Context], Iterable[Candidate]]

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        return self.run(view, context)


def spec(plugin_id: str, kind: str = "ref", locale: str = "und", **more: object) -> ExtractorSpec:
    values: dict[str, object] = {
        "id": plugin_id,
        "version": "1.0.0",
        "kinds": frozenset({kind}),
        "locales": frozenset({locale}),
    }
    return ExtractorSpec(**{**values, **more})  # type: ignore[arg-type]


def finder(plugin_id: str, pattern: str, kind: str = "ref", locale: str = "und", **more) -> Fake:
    """An extractor that returns every match of a pattern."""
    score = more.pop("score", None)
    compiled = re.compile(pattern)

    def run(view: TextView, context: Context) -> Iterable[Candidate]:
        for m in compiled.finditer(view.text):
            yield Candidate(
                kind=kind,
                start=m.start(),
                end=m.end(),
                value=TextValue(m[0]),
                raw_score=score,
                rule_id="plain",
            )

    return Fake(spec(plugin_id, kind, locale, **more), run)


@dataclass
class PairLinker:
    """Links each ``a`` to the next ``b``."""

    spec: LinkerSpec = field(
        default_factory=lambda: LinkerSpec(
            id="fake.pairs",
            version="1.0.0",
            relations=frozenset({"pair"}),
            locales=frozenset({"und"}),
            depends_on=frozenset({"a", "b"}),
        )
    )

    def link(self, document, context):
        for left, right in zip(context.results("a"), context.results("b"), strict=False):
            yield RelationCandidate(kind="pair", source_id=left.id, target_id=right.id)


@dataclass
class Words:
    """A layer of words."""

    id: str = "fake.words"
    version: str = "1.0.0"
    layer: str = "words"
    locales: frozenset[str] = frozenset({"und"})
    priority: int = 0
    built: int = 0

    def build(self, view: TextView) -> Iterable[Span]:
        self.built += 1
        return [Span(m.start(), m.end()) for m in re.finditer(r"\S+", view.text)]


def engine(*extractors: Fake, setup: Callable[[Registry], None] | None = None) -> Engine:
    registry = Registry()
    for extractor in extractors:
        registry.add(extractor)
    if setup is not None:
        setup(registry)
    return Engine(registry)


# Engine factories for batch workers


def batch_engine() -> Engine:
    """Finds references, and misbehaves on request."""

    def run(view: TextView, context: Context) -> Iterable[Candidate]:
        if "CRASH" in view.text:
            os._exit(7)
        if "HANG" in view.text:
            time.sleep(60)
        if "FAIL" in view.text:
            raise RuntimeError("it broke on SECRET")
        for m in re.finditer(r"REF-\d+", view.text):
            yield Candidate(kind="ref", start=m.start(), end=m.end(), value=TextValue(m[0]))

    return engine(Fake(spec("fake.batch"), run))


@dataclass(frozen=True, slots=True)
class Custom:
    name: str


def custom_value_engine() -> Engine:
    def run(view: TextView, context: Context) -> Iterable[Candidate]:
        yield Candidate(kind="ref", start=0, end=1, value=Custom(view.text[0]))

    return engine(
        Fake(spec("fake.custom"), run), setup=lambda r: r.add_value("fake.custom", Custom)
    )


def broken_factory() -> Engine:
    raise RuntimeError("no engine")


class SlowLoader:
    """Takes longer to load than the time limit of its test."""

    spec = spec("fake.slow")

    def __init__(self) -> None:
        self.ready = False

    def load(self) -> None:
        if not self.ready:
            time.sleep(0.8)
            self.ready = True

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        self.load()
        yield Candidate(kind="ref", start=0, end=1)


def slow_loading_engine() -> Engine:
    return engine(SlowLoader())


def unsendable_engine() -> Engine:
    @dataclass(frozen=True)
    class Local:
        x: int

    def write(value: Local) -> dict[str, int]:
        return {"x": value.x}

    def run(view: TextView, context: Context) -> Iterable[Candidate]:
        yield Candidate(kind="ref", start=0, end=1, value=Local(1))

    kind = ValueType("fake.local", Local, write, lambda data: Local(**data))
    return engine(Fake(spec("fake.local"), run), setup=lambda r: r.add_value_type(kind))
