# SPDX-License-Identifier: MIT
"""The network beside the word model. The network here knows two words and nothing else."""

import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

import numpy as np
import onnx

from lexnext import Engine, Registry, Span
from lexnext.core.api import load_plugins
from lexnext.extractors.clauses.neural import (
    ClauseNetwork,
    NeuralClauseExtractor,
    _Text,
    register_with,
)
from lexnext.extractors.clauses.taxonomy import TYPES
from lexnext.models import ModelFileError, ModelUnavailableError, read_manifest
from lexnext.models.tools.pack import write_manifest
from tests.models.tiny import VOCABULARY, tokenizer

KINDS = sorted(TYPES, reverse=True)  # not the order of the word model
SAYS = {"tenant": "insurance", "pay": "publicity"}


def network(path: Path, nodes: list, given: tuple, found: tuple, **tensors) -> None:
    made = [onnx.numpy_helper.from_array(np.asarray(t), name) for name, t in tensors.items()]
    info = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(nodes, "g", [info(*given)], [info(*found)], made)
    sets = [onnx.helper.make_opsetid("", 18)]
    onnx.save(onnx.helper.make_model(graph, opset_imports=sets, ir_version=10), path)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A model where each word speaks for the type that ``SAYS`` gives, and every other word not."""
    kind, node = onnx.TensorProto, onnx.helper.make_node
    table = np.eye(len(VOCABULARY), dtype="float32")
    network(
        tmp_path / "encoder.onnx",
        [node("Gather", ["table", "ids"], ["hidden"])],
        ("ids", kind.INT64, [1, "tokens"]),
        ("hidden", kind.FLOAT, [1, "tokens", len(VOCABULARY)]),
        table=table,
    )
    weight = np.zeros((len(VOCABULARY), len(KINDS)), dtype="float32")
    for word, name in SAYS.items():
        weight[VOCABULARY.index(word), KINDS.index(name)] = 200
    network(
        tmp_path / "types.onnx",
        [node("MatMul", ["means", "weight"], ["a"]), node("Add", ["a", "plus"], ["types"])],
        ("means", kind.FLOAT, ["texts", len(VOCABULARY)]),
        ("types", kind.FLOAT, ["texts", len(KINDS)]),
        weight=weight,
        plus=np.full(len(KINDS), -9, dtype="float32"),
    )
    (tmp_path / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    describe(tmp_path, KINDS)
    return tmp_path


def describe(folder: Path, kinds: list[str]) -> None:
    write_manifest(
        folder,
        name="clause-types",
        version="1.0.0",
        max_tokens=64,
        licence="MIT",
        base="",
        labels={"types": kinds},
    )


def engine(folder: Path) -> Engine:
    registry = Registry()
    load_plugins(registry, skip={"extractors.clauses"})
    register_with(registry, folder)
    return Engine(registry)


def labels(folder: Path, text: str) -> dict[str, tuple[str, str]]:
    found = engine(folder).extract(text, extractors=["clauses.model"], locale="en")
    return {e.kind.removeprefix("clause."): (e.provenance.rule_id, e.text) for e in found}


def test_the_network_decides_with_the_word_model(folder: Path):
    text = "1. Something. The tenant shall do what nobody has ever read about in this place."
    assert labels(folder, text)["insurance"][0] == "text"
    assert "publicity" not in labels(folder, text)


def test_one_sentence_can_have_its_own_type(folder: Path):
    calm = "Nothing of note is said in this long and quiet sentence about blue stones by the sea. "
    text = f"1. Something. {calm * 12}Then somebody must pay for all the big blue stones."
    assert labels(folder, text)["publicity"][0] == "sentence"


def test_a_clause_longer_than_the_model_reads_at_once(folder: Path):
    text = "1. Something. " + "The tenant shall do this and that and more of it. " * 40
    assert "insurance" in labels(folder, text)


def test_sentence_scores_exclude_special_tokens_across_chunks(folder: Path):
    first = "the " * 60 + "tenant"
    second = "the pay the"
    text = f"{first} {second} tenant"
    split = len(first) + 1 + len(second)
    spans = (Span(0, len(first)), Span(len(first) + 1, split), Span(split + 1, len(text)))
    network = ClauseNetwork(folder)
    # Each chunk has 62 words plus two markers. The second sentence straddles the join.
    passage = _Text(text, tuple((s, s.start, s.end) for s in spans))
    [(_, a, b, c)] = network.read([passage])
    assert a[KINDS.index("insurance")] == pytest.approx(200 / 61 - 9)
    assert b[KINDS.index("publicity")] == pytest.approx(200 / 3 - 9)
    assert b[KINDS.index("insurance")] == -9
    assert c[KINDS.index("insurance")] == 191


def test_line_breaks_do_not_change_the_answer(folder: Path):
    text = "1. Something. The tenant shall do what nobody has read about.\n\nThey pay for the rest."
    joined = labels(folder, text.replace("\n\n", " "))
    assert labels(folder, text).keys() == joined.keys()


def test_every_model_has_its_own_version(folder: Path):
    first = NeuralClauseExtractor(folder)
    describe(folder, [*KINDS[1:], KINDS[0]])
    assert first.spec.id == "clauses.model"
    assert NeuralClauseExtractor(folder).spec.version != first.spec.version
    with pytest.raises(ModelFileError, match="changed"):
        first.load()
    describe(folder, KINDS)
    first.load()


def test_no_text_and_no_clauses(folder: Path):
    assert labels(folder, "") == {}
    assert labels(folder, "\n\n7\n\n") == {}


def test_a_folder_without_a_model(tmp_path: Path):
    with pytest.raises(ModelUnavailableError):
        NeuralClauseExtractor(tmp_path)


def test_a_model_of_another_kind(folder: Path):
    (folder / "types.onnx").unlink()
    describe(folder, KINDS)
    with pytest.raises(ModelFileError, match="clause model"):
        ClauseNetwork(folder)


@pytest.mark.parametrize("kinds", [KINDS[1:], [KINDS[0], *KINDS]])
def test_clause_types_must_occur_exactly_once(folder: Path, kinds: list[str]):
    describe(folder, kinds)
    with pytest.raises(ModelFileError, match="types"):
        ClauseNetwork(folder)


@pytest.mark.parametrize("columns", [1, len(KINDS) + 1])
def test_the_number_of_scores_must_match_the_clause_types(folder: Path, columns: int):
    kind = onnx.TensorProto
    network(
        folder / "types.onnx",
        [onnx.helper.make_node("MatMul", ["means", "weight"], ["types"])],
        ("means", kind.FLOAT, ["texts", len(VOCABULARY)]),
        ("types", kind.FLOAT, ["texts", columns]),
        weight=np.ones((len(VOCABULARY), columns), dtype="float32"),
    )
    describe(folder, KINDS)
    with pytest.raises(ModelFileError, match="types"):
        ClauseNetwork(folder).read([_Text("tenant", ())])


def test_confidence_belongs_to_one_model(folder: Path, monkeypatch: pytest.MonkeyPatch):
    text = "1. Something. The tenant shall do what nobody has ever read about in this place."
    run = {"extractors": ["clauses.model"], "locale": "en"}
    assert all(e.confidence is None for e in engine(folder).extract(text, **run))
    print_of = read_manifest(folder).fingerprint
    read = json.loads
    monkeypatch.setattr(
        "lexnext.extractors.clauses.neural.json.loads",
        lambda s: {**found, "fingerprint": print_of} if "groups" in (found := read(s)) else found,
    )
    assert all(e.confidence is not None for e in engine(folder).extract(text, **run))
