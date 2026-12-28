# SPDX-License-Identifier: MIT
"""The optional model beside the rules, played here by a list of answers. All text is invented."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

from lexnext.extractors.terms import analyze, reader
from lexnext.extractors.terms.plugin import TermsExtractor
from lexnext.extractors.terms.reader import OnnxReader, Sighting, SightingKind
from lexnext.models import ModelFileError, ModelUnavailableError, Tokens
from lexnext.models.tools.pack import write_manifest


class Pointer:
    """Points at given words, the first time they occur after the previous ones."""

    def __init__(self, *words: tuple[str, SightingKind, float]) -> None:
        self.words = words

    def read(self, text: str) -> list[Sighting]:
        out, at = [], 0
        for words, kind, score in self.words:
            at = text.index(words, at)
            out.append(Sighting(at, at + len(words), kind, score))
            at += len(words)
        return out


def test_a_term_that_only_the_model_sees() -> None:
    text = "We lend you a van. That van, Unit Nine from here on, is ours. Clean Unit Nine weekly."
    assert analyze(text).definitions == ()
    result = analyze(text, Pointer(("Unit Nine", "term", 0.9)))
    assert [(d.term, d.rule) for d in result.definitions] == [("Unit Nine", "model")]
    assert [text[u.start : u.end] for u in result.uses][-1:] == ["Unit Nine"]


def test_a_doubtful_term_is_left_out() -> None:
    assert analyze("Price means ten dollars.").definitions
    text = "Price means ten dollars."
    assert analyze(text, Pointer()).definitions == ()
    assert analyze(text, Pointer(("Price", "term", 0.3))).definitions
    quoted = "“Price” means ten dollars."
    assert [d.term for d in analyze(quoted, Pointer()).definitions] == ["Price"]


def test_references_described_in_words() -> None:
    text = (
        "1. Opening Hours\n\nThe shop opens at nine.\n\n2. Late Fees\n\nThe fee is ten dollars.\n\n"
        "3. Other\n\nThe opening hours part above applies. The fees in the tariff of the port "
        "are extra.\n"
    )
    result = analyze(
        text,
        Pointer(
            ("opening hours part above", "reference", 0.9),
            ("tariff of the port", "outside", 0.9),
        ),
    )
    assert [(r.status, r.scope) for r in result.references] == [
        ("resolved", "internal"),
        ("external", "external"),
    ]
    assert result.get(result.references[0].targets[0]).start == 0


def test_a_reference_cut_by_a_page_break() -> None:
    text = "1. Fees\n\nThe fee is ten.\n\n2. Rent\n\nThe rent named in clause\n\n\n1 is due.\n"
    result = analyze(text, Pointer(("clause\n\n\n1", "reference", 0.9)))
    assert [(r.label, r.status) for r in result.references] == [("1", "resolved")]


def test_weak_sightings_change_nothing() -> None:
    text = "1. Fees\n\nThe fee is ten.\n\n2. Rent\n\nSee the fees part.\n"
    assert analyze(text, Pointer(("fees part", "reference", 0.4))).references == ()


def test_whole_schedules_and_this_schedule() -> None:
    text = (
        "1. Parts\n\nThe annexed papers bind us.\n\nSchedule 1\nPrices\n\nTen dollars.\n\n"
        "Schedule 2\nHours\n\nThis paper covers Mondays.\n"
    )
    result = analyze(
        text, Pointer(("annexed papers", "reference", 0.9), ("This paper", "reference", 0.9))
    )
    by = [[result.get(t).full for t in r.targets] for r in result.references]
    assert by == [[], ["Schedule 2"]]


def test_the_extractor_says_when_a_model_took_part() -> None:
    assert TermsExtractor().spec.id == "terms.contract"
    with_model = TermsExtractor(Pointer(("Unit Nine", "term", 0.9)))
    with_model.load()
    assert with_model.spec.id == "terms.model"
    assert with_model.spec.version == TermsExtractor.spec.version


def test_a_missing_model_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError):
        TermsExtractor(tmp_path)


def test_each_model_gives_its_own_version(tmp_path: Path) -> None:
    versions = set()
    for name, data in (("one", b"first"), ("two", b"second")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "tokenizer.json").write_bytes(data)
        write_manifest(
            folder, name="terms", version="1.0.0", max_tokens=8, licence="MIT", base="", labels={}
        )
        versions.add(TermsExtractor(folder).spec.version)
    assert len(versions) == 2
    assert all(v.startswith(f"{TermsExtractor.spec.version}+") for v in versions)


class Network:
    """Stands in for a loaded model: a token is one character, and capitals are terms."""

    def __init__(self, np: Any) -> None:
        self.np = np
        self.windows: list[int] = []

    def tokenize(self, texts: list[str]) -> list[Tokens]:
        [text] = texts
        out = []
        for at in range(0, len(text), 300):
            part = text[at : at + 300]
            ids = (1, *(ord(c) for c in part), 2)
            places = [(at + i, at + i + (not c.isspace())) for i, c in enumerate(part)]
            out.append(Tokens(0, ids, ((0, 0), *places, (0, 0))))
        return out

    def run(self, network: str, ids: list[list[int]]) -> list[Any]:
        assert network == "tagger"
        [row] = ids
        assert (row[0], row[-1]) == (1, 2)
        self.windows.append(len(row))
        scores = self.np.zeros((1, len(row), 7), dtype="float32")
        for i, c in enumerate(map(chr, row)):
            if c.isupper():
                scores[0, i, 2 if chr(row[i - 1]).isupper() or row[i - 1] == 32 else 1] = 0.9
        return [scores]

    def map[A, B](self, function: Callable[[A], B], items: Iterable[A]) -> list[B]:
        return [function(item) for item in items]


@pytest.mark.parametrize("size", [0, 100, 509, 510, 511, 760, 890, 891, 1500])
def test_long_texts_are_read_in_overlapping_windows(
    size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = Network(pytest.importorskip("numpy"))
    monkeypatch.setattr(reader, "open_model", lambda *_, **__: network)
    text = ".".join("ab" * 5 + ".XY Z" for _ in range(100))[:size]
    seen = OnnxReader("anywhere").read(text)
    want = [i for i in range(len(text)) if text[i - 1 : i + 1] == ".X"]
    assert [s.start for s in seen] == want
    assert {text[s.start : s.end] for s in seen[:-1]} <= {"XY Z"}
    assert all(n <= 512 for n in network.windows)


def test_each_join_keeps_the_scores_furthest_from_the_edge(monkeypatch: pytest.MonkeyPatch):
    np = pytest.importorskip("numpy")

    class Window(Network):
        def run(self, network: str, ids: list[list[int]]) -> list[Any]:
            [scores] = super().run(network, ids)
            scores[:, :, 0] = len(self.windows) / 4
            return [scores]

    model = Window(np)
    monkeypatch.setattr(reader, "open_model", lambda *_, **__: model)
    # 510 tokens per window with a stride of 380. The first join is at 380 + 65.
    scores = OnnxReader("anywhere")._scores([97] * 1271, 1, 2)
    assert scores[:, 0].tolist() == [0.25] * 445 + [0.5] * 380 + [0.75] * 380 + [1.0] * 66


@pytest.mark.parametrize("fault", ["missing_column", "missing_token", "nan"])
def test_incomplete_term_scores_do_not_drop_references(monkeypatch: pytest.MonkeyPatch, fault: str):
    np = pytest.importorskip("numpy")

    class Broken(Network):
        def run(self, network: str, ids: list[list[int]]) -> list[Any]:
            [scores] = super().run(network, ids)
            if fault == "missing_column":
                return [scores[:, :, :-2]]
            if fault == "missing_token":
                return [scores[:, :-1]]
            scores[0, 1, 0] = np.nan
            return [scores]

    monkeypatch.setattr(reader, "open_model", lambda *_, **__: Broken(np))
    with pytest.raises(ModelFileError, match="tagger"):
        OnnxReader("anywhere").read("See clause 12.")
