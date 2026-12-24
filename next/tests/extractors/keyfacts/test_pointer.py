# SPDX-License-Identifier: MIT
"""The model that points at the end. The networks here know a few words and nothing else."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

import numpy as np
import onnx

from lexnext import DateValue, Engine, Registry, Span
from lexnext.core.api import load_plugins
from lexnext.extractors.keyfacts import EndValue, PointedKeyFactsExtractor
from lexnext.extractors.keyfacts.plugin import register_with
from lexnext.extractors.keyfacts.pointer import BUCKETS, EndPointer, phrases
from lexnext.models import ModelFileError, ModelUnavailableError
from lexnext.models.tools.pack import write_manifest
from lexnext.with_models import engine_with_models
from tests.models.tiny import VOCABULARY, tokenizer

MADE = "This Agreement is made on 1 March 2020 between Alder Ltd and Birch Ltd. "
PLAIN = "The parties wish each other well in all that they do. "
SHOWS = "The tenant pays 5 dollars for the seat; the season is 1 June 2020 to 31 May 2023. "
RULED = "This Agreement shall end on 30 June 2021. "


def network(path: Path, nodes: list, given: tuple, found: tuple, **tensors) -> None:
    made = [onnx.numpy_helper.from_array(np.asarray(t), name) for name, t in tensors.items()]
    info = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(nodes, "g", [info(*given)], [info(*found)], made)
    sets = [onnx.helper.make_opsetid("", 18)]
    onnx.save(onnx.helper.make_model(graph, opset_imports=sets, ir_version=10), path)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A model to which a sentence states the end when it has the word "tenant"."""
    kind, node = onnx.TensorProto, onnx.helper.make_node
    size = len(VOCABULARY)
    at = tmp_path / "ends"
    at.mkdir()
    network(
        at / "words.onnx",
        [
            node("Gather", ["table", "ids"], ["rows"]),
            node("ReduceSum", ["rows"], ["score"], keepdims=0),
        ],
        ("ids", kind.INT64, ["phrases"]),
        ("score", kind.FLOAT, []),
        table=np.zeros(BUCKETS, dtype="float32"),
    )
    network(
        at / "encoder.onnx",
        [node("Gather", ["table", "ids"], ["hidden"])],
        ("ids", kind.INT64, [1, "tokens"]),
        ("hidden", kind.FLOAT, [1, "tokens", size]),
        table=np.eye(size, dtype="float32"),
    )
    weight = np.zeros((2 * size, 1), dtype="float32")
    weight[size + VOCABULARY.index("tenant")] = 1000
    network(
        at / "points.onnx",
        [node("MatMul", ["means", "weight"], ["a"]), node("Add", ["a", "plus"], ["scores"])],
        ("means", kind.FLOAT, ["texts", 2 * size]),
        ("scores", kind.FLOAT, ["texts", 1]),
        weight=weight,
        plus=np.full(1, -5, dtype="float32"),
    )
    (at / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    describe(at)
    return at


def describe(folder: Path) -> None:
    about = {"version": "1.0.0", "max_tokens": 64, "licence": "MIT", "base": "", "labels": {}}
    write_manifest(folder, name="contract-end", **about)


def end(folder: Path, text: str):
    registry = Registry()
    load_plugins(registry, skip={"extractors.keyfacts"})
    register_with(registry, folder)
    found = Engine(registry).extract(text, kinds=["contract.end"], locale="en")
    return next(iter(found), None)


def test_the_model_finds_an_end_that_the_rules_do_not(folder: Path):
    found = end(folder, MADE + PLAIN + SHOWS)
    assert found.value == EndValue("date", DateValue(2023, 5, 31))
    assert found.provenance.extractor_id == "keyfacts.model"
    assert found.provenance.rule_id == "model-date"


@pytest.mark.parametrize("gap", ["\n", "\n\n"])
@pytest.mark.parametrize("tail", ["", PLAIN * 10])
def test_a_date_on_the_next_line_is_not_displaced_by_a_later_payment(folder: Path, gap, tail):
    words = f"The tenant's last day is:{gap}31 May 2023."
    text = MADE + words + " Rent is due on 1 April 2024. " + tail
    found = end(folder, text)
    assert found.value.date == DateValue(2023, 5, 31)
    assert found.text == words
    (part,) = found.parts
    assert text[part.start : part.end] == "31 May 2023"


def test_the_rules_keep_what_they_find_when_the_model_sees_nothing(folder: Path):
    found = end(folder, MADE + PLAIN + RULED)
    assert found.value.date == DateValue(2021, 6, 30)
    assert found.provenance.rule_id == "date"


def test_a_sure_model_takes_another_sentence_than_the_rules(folder: Path):
    assert end(folder, MADE + RULED + SHOWS).value.date == DateValue(2023, 5, 31)


def test_a_sentence_that_both_choose_stays_as_the_rules_read_it(folder: Path):
    text = MADE + "This Agreement with the tenant shall end on 30 June 2021."
    assert end(folder, text).provenance.rule_id == "date"


def test_no_end_and_no_text(folder: Path):
    assert end(folder, MADE + PLAIN) is None
    assert end(folder, "") is None
    assert EndPointer(folder).point("", []) == []


def test_the_sentence_of_the_rules_always_gets_a_score(folder: Path):
    text = PLAIN * 40
    spans = [Span(i * len(PLAIN), (i + 1) * len(PLAIN) - 1) for i in range(40)]
    seen = {p.span for p in EndPointer(folder).point(text, spans, (39,))}
    assert spans[39] in seen
    assert len(seen) < 40


def test_a_long_sentence(folder: Path):
    text = "The tenant " + "shall pay and " * 600 + "leave."
    assert EndPointer(folder).point(text, [Span(0, len(text))])[0].score > -5


def test_phrases_do_not_depend_on_the_digits():
    assert phrases("Ends on 31 May 2023", "", 0.5) == phrases("ends on 12 May 1999", "", 0.5)
    assert phrases("Ends", "", 0.0) != phrases("Ends", "", 0.5)


def test_one_folder_for_all_models(folder: Path):
    engine = engine_with_models(folder.parent)
    makers = {i for item in engine.supported() for i in item.extractor_ids}
    assert "keyfacts.model" in makers
    assert "keyfacts.rules" not in makers


def test_a_folder_that_holds_no_such_model(folder: Path, tmp_path: Path):
    with pytest.raises(ModelUnavailableError):
        PointedKeyFactsExtractor(tmp_path)
    (folder / "points.onnx").unlink()
    describe(folder)
    with pytest.raises(ModelFileError, match="contract ends"):
        EndPointer(folder)
