# SPDX-License-Identifier: MIT
"""The passage plug-in, with a network that knows two words and nothing else."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

import numpy as np
import onnx

from lexnext import Engine, Registry
from lexnext.extractors.passages import (
    KINDS,
    NAMES,
    PassageExtractor,
    PassageNetwork,
    register_with,
)
from lexnext.extractors.passages.network import cut
from lexnext.models import ModelFileError, ModelUnavailableError
from lexnext.models.tools.pack import write_manifest
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling
from lexnext.with_models import engine_with_models
from tests.models.tiny import VOCABULARY, tokenizer

SAYS = {"tenant": ("Parties", 0.9), "pay": ("Insurance", 0.8), "shall": ("Insurance", 0.4)}
SAMPLES = [
    "1. Rent. The tenant shall pay the rent to the landlord on the first day of each month.",
    "The Supplier must do this.\n\nThe Tenant, if any, may pay.",
]


def save(path: Path, nodes: list, given: tuple, found: tuple, **tensors) -> None:
    made = [onnx.numpy_helper.from_array(np.asarray(t), name) for name, t in tensors.items()]
    info = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(nodes, "g", [info(*given)], [info(*found)], made)
    sets = [onnx.helper.make_opsetid("", 18)]
    onnx.save(onnx.helper.make_model(graph, opset_imports=sets, ir_version=10), path)


def describe(folder: Path, names: tuple[str, ...], most: int = 12) -> None:
    write_manifest(
        folder,
        name="contract-passages",
        version="1.0.0",
        max_tokens=most,
        licence="MIT",
        base="",
        labels={"marks": list(names)},
    )


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A model where a few words answer a question, with the score that ``SAYS`` gives."""
    kind, node = onnx.TensorProto, onnx.helper.make_node
    save(
        tmp_path / "encoder.onnx",
        [node("Gather", ["table", "ids"], ["hidden"])],
        ("ids", kind.INT64, [1, "tokens"]),
        ("hidden", kind.FLOAT, [1, "tokens", len(VOCABULARY)]),
        table=np.eye(len(VOCABULARY), dtype="float32"),
    )
    weight = np.zeros((len(VOCABULARY), len(NAMES)), dtype="float32")
    for word, (name, score) in SAYS.items():
        weight[VOCABULARY.index(word), NAMES.index(name)] = score
    save(
        tmp_path / "marks.onnx",
        [node("MatMul", ["hidden", "weight"], ["marks"])],
        ("hidden", kind.FLOAT, ["tokens", len(VOCABULARY)]),
        ("marks", kind.FLOAT, ["tokens", len(NAMES)]),
        weight=weight,
    )
    (tmp_path / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    describe(tmp_path, NAMES)
    return tmp_path


def found(folder: Path, text: str, **options) -> list[tuple[str, str]]:
    registry = Registry()
    register_with(registry, folder)
    return [(e.kind, e.text) for e in Engine(registry).extract(text, locale="en", **options)]


def test_words_and_their_questions(folder: Path):
    assert found(folder, SAMPLES[0]) == [
        ("passage.parties", "tenant"),
        ("passage.insurance", "shall pay"),
    ]


def test_the_score_and_the_name_that_cuad_uses(folder: Path):
    registry = Registry()
    register_with(registry, folder)
    party, _ = Engine(registry).extract(SAMPLES[0], locale="en")
    assert party.value.normalized == "Parties"
    assert party.raw_score == pytest.approx(0.9)
    assert party.confidence is None
    assert party.provenance.extractor_id == "passages.model"


def test_every_question_has_its_own_kind():
    assert len(NAMES) == 41
    assert len(set(KINDS.values())) == 41
    assert KINDS["Rofr/Rofo/Rofn"] == "passage.rofr_rofo_rofn"
    assert KINDS["Unlimited/All-You-Can-Eat-License"] == "passage.unlimited_all_you_can_eat_license"


def test_only_the_wanted_questions(folder: Path):
    assert found(folder, SAMPLES[0], kinds=["passage.parties"]) == [("passage.parties", "tenant")]


@pytest.mark.parametrize("before", range(40))
def test_an_answer_at_the_edge_of_a_window(folder: Path, before: int):
    text = "the " * before + "shall pay" + " the" * 30
    assert found(folder, text) == [("passage.insurance", "shall pay")]


def test_windows_cover_every_token():
    assert list(cut(0, 8)) == []
    assert list(cut(8, 8)) == [(0, 8)]
    assert list(cut(9, 8)) == [(0, 8), (6, 9)]
    assert list(cut(3, 1)) == [(0, 1), (1, 2), (2, 3)]


def test_a_lower_limit_finds_more_and_changes_the_version(folder: Path):
    usual, low = PassageExtractor(folder), PassageExtractor(folder, least=0.3)
    assert usual.spec.version != low.spec.version
    registry = Registry()
    registry.add(low)
    text = "They shall do it."
    assert found(folder, text) == []
    assert [e.text for e in Engine(registry).extract(text, locale="en")] == ["shall"]
    with pytest.raises(ValueError, match="least"):
        PassageExtractor(folder, least=0)


def test_no_text(folder: Path):
    assert found(folder, "") == []
    assert found(folder, " \n\n ") == []


def test_what_every_extractor_must_do(folder: Path):
    extractor = PassageExtractor(folder)
    extractor.load()
    check_extractor(extractor, SAMPLES, "en")
    check_fragments(extractor, SAMPLES)
    check_hostile(extractor, samples=SAMPLES)
    check_scaling(extractor, SAMPLES[0])


def test_beside_all_other_extractors(folder: Path):
    inside = folder / "passages"
    inside.mkdir()
    for path in [p for p in folder.iterdir() if p.is_file()]:
        path.rename(inside / path.name)
    makers = {i for item in engine_with_models(folder).supported() for i in item.extractor_ids}
    assert {"passages.model", "clauses.linear"} <= makers


def test_a_folder_without_a_model(tmp_path: Path):
    with pytest.raises(ModelUnavailableError):
        PassageExtractor(tmp_path)


def test_a_model_for_other_questions(folder: Path):
    describe(folder, NAMES[1:])
    with pytest.raises(ModelFileError, match="passage model"):
        PassageNetwork(folder)
