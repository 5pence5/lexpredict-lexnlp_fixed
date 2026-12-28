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
    write_marks(tmp_path, weight)
    (tmp_path / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    describe(tmp_path, NAMES)
    return tmp_path


def write_marks(folder: Path, weight: np.ndarray) -> None:
    kind, node = onnx.TensorProto, onnx.helper.make_node
    save(
        folder / "marks.onnx",
        [node("MatMul", ["hidden", "weight"], ["marks"])],
        ("hidden", kind.FLOAT, ["tokens", len(VOCABULARY)]),
        ("marks", kind.FLOAT, ["tokens", weight.shape[1]]),
        weight=weight,
    )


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


def test_selecting_columns_keeps_the_scores_with_their_questions(folder: Path):
    describe(folder, tuple(reversed(NAMES)))
    network = PassageNetwork(folder)
    text = "the tenant shall pay " * 11
    all_found = network.passages(text)
    assert len({p.name for p in all_found}) == 2
    for page in all_found[:2]:
        assert network.passages(text, [page.name]) == [p for p in all_found if p.name == page.name]
    assert network.passages(text, []) == []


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


def test_limits_either_side_of_one_score_have_different_versions(folder: Path):
    # The model returns 0.8 in single precision, just above 0.8 in double precision.
    versions = set()
    for least, expected in [(0.80000001, ["pay"]), (0.80000002, [])]:
        registry = Registry()
        extractor = PassageExtractor(folder, least=least)
        versions.add(extractor.spec.version)
        registry.add(extractor)
        assert [e.text for e in Engine(registry).extract("pay", locale="en")] == expected
    assert len(versions) == 2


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


@pytest.mark.parametrize("names", [NAMES[1:], (*NAMES, NAMES[0])])
def test_a_model_with_missing_or_duplicate_questions(folder: Path, names: tuple[str, ...]):
    describe(folder, names)
    with pytest.raises(ModelFileError, match="passage model"):
        PassageNetwork(folder)


def test_one_column_cannot_answer_all_questions(folder: Path):
    write_marks(folder, np.ones((len(VOCABULARY), 1), dtype="float32"))
    describe(folder, NAMES)
    with pytest.raises(ModelFileError, match="marks"):
        PassageNetwork(folder).passages("tenant", ["Parties"])


@pytest.mark.parametrize("score", [1.5, -0.1, np.nan, np.inf])
def test_marks_must_be_scores_from_zero_to_one(folder: Path, score: float):
    write_marks(folder, np.full((len(VOCABULARY), len(NAMES)), score, dtype="float32"))
    describe(folder, NAMES)
    with pytest.raises(ModelFileError, match="marks"):
        PassageNetwork(folder).passages("tenant")
