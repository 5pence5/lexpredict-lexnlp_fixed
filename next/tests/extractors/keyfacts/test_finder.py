# SPDX-License-Identifier: MIT
"""The model that marks the sentences of each kind. This network knows one word for each kind."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

import numpy as np
import onnx

from lexnext import DateValue, Engine, Registry
from lexnext.core.api import load_plugins
from lexnext.extractors.keyfacts.finder import RuleFinder, units
from lexnext.extractors.keyfacts.loosely import READ_LOOSELY, read_loosely
from lexnext.extractors.keyfacts.plugin import register_with_finder
from lexnext.models import ModelFileError
from lexnext.models.tools.pack import write_manifest
from lexnext.with_models import engine_with_models
from tests.models.tiny import VOCABULARY, tokenizer

KINDS = ("contract.audit", "contract.end", "contract.law")
WORDS = {"tenant": 0, "shall": 1, "pay": 2}
MADE = "This Agreement is made on 1 March 2020 between Alder Ltd and Birch Ltd. "
LAW = "This Agreement is governed by the laws of Kenya. "


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    kind, node = onnx.TensorProto, onnx.helper.make_node
    size = len(VOCABULARY)
    first = np.full((size, len(KINDS)), -3, dtype="float32")
    every = np.zeros((size, len(KINDS)), dtype="float32")
    for word, k in WORDS.items():
        every[VOCABULARY.index(word), k] = 1000
    every[VOCABULARY.index("tenant"), 2] = -9000
    info = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(
        [node("Gather", ["a", "ids"], ["rule_first"]), node("Gather", ["b", "ids"], ["rule_all"])],
        "g",
        [info("ids", kind.INT64, [1, "tokens"])],
        [info(n, kind.FLOAT, [1, "tokens", len(KINDS)]) for n in ("rule_first", "rule_all")],
        [onnx.numpy_helper.from_array(t, n) for n, t in (("a", first), ("b", every))],
    )
    sets = [onnx.helper.make_opsetid("", 18)]
    at = tmp_path / "rules"
    at.mkdir()
    onnx.save(onnx.helper.make_model(graph, opset_imports=sets, ir_version=10), at / "encoder.onnx")
    (at / "tokenizer.json").write_text(tokenizer(), encoding="utf-8")
    describe(at, {"kinds": KINDS})
    return at


def describe(folder: Path, labels: dict) -> None:
    about = {"version": "1.0.0", "max_tokens": 512, "licence": "MIT", "base": "", "labels": labels}
    write_manifest(folder, name="contract-rules", **about)


def found(folder: Path, text: str) -> list:
    registry = Registry()
    load_plugins(registry, skip={"extractors.keyfacts"})
    register_with_finder(registry, folder)
    return list(Engine(registry).extract(text, kinds=["contract"], locale="en"))


def test_a_sentence_that_the_rules_miss_is_added_and_read(folder):
    text = MADE + LAW + "Upon 10 days notice each party lets the tenant see its books of account."
    (audit,) = [e for e in found(folder, text) if e.kind == "contract.audit"]
    assert text[audit.start : audit.end].startswith("Upon 10 days")
    assert audit.provenance.rule_id == "model"
    assert audit.value.scope == "both"
    assert audit.value.notice.count == 10
    assert audit.provenance.extractor_id == "keyfacts.finder"


def test_what_the_rules_found_stays_unless_the_model_is_sure(folder):
    assert [e.value.name for e in found(folder, MADE + LAW) if e.kind == "contract.law"] == [
        "Kenya"
    ]
    denied = LAW.replace("Kenya", "Kenya, as the tenant wishes")
    assert not [e for e in found(folder, MADE + denied) if e.kind == "contract.law"]


def test_a_law_without_a_place_is_not_reported(folder):
    assert not [e for e in found(folder, MADE + "They pay for it.") if e.kind == "contract.law"]


def test_the_model_points_at_the_end(folder):
    text = MADE + "\n\nThe season shall close on 31 May 2023."
    (end,) = [e for e in found(folder, text) if e.kind == "contract.end"]
    assert end.value.date == DateValue(2023, 5, 31)


def test_an_empty_text_needs_no_model(folder):
    assert not found(folder, "  ")


def test_windows_cover_a_long_text(folder):
    text = "The tenant is here. " * 400
    spans = units(text)
    scores = RuleFinder(folder).scores(text, spans)
    assert len(scores) == len(spans) > 50
    assert all(s["contract.audit"] > 0 for s in scores)


def test_units_are_sentences_and_items():
    text = "1. Term. It runs for Acme Inc. Limited until May. (a) First.\n(b) second;\n\nThird " + (
        "word " * 500
    )
    parts = [text[s.start : s.end] for s in units(text)]
    assert "(b) second;" in parts
    assert all(p == p.strip() and len(p) <= 1100 for p in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())


def test_a_folder_of_models_is_enough(folder):
    engine = engine_with_models(folder.parent)
    makers = {i for item in engine.supported() for i in item.extractor_ids}
    assert "keyfacts.finder" in makers
    assert "keyfacts.rules" not in makers


def test_another_model_is_refused(folder):
    describe(folder, {})
    with pytest.raises(ModelFileError, match="contract rules"):
        RuleFinder(folder)


@pytest.mark.parametrize(
    ("kind", "text", "wanted"),
    [
        (
            "assignment",
            "Neither party may assign it without consent.",
            {"rule": "consent", "scope": "both"},
        ),
        ("assignment", "The Buyer shall not transfer it.", {"rule": "barred", "scope": "one"}),
        ("assignment", "The Lender may assign it.", {"rule": "free"}),
        (
            "renewal",
            "It renews automatically for successive years.",
            {"how": "automatic", "repeats": True},
        ),
        ("renewal", "There is no right to renew it.", {"how": "none"}),
        ("renewal", "It may be extended by mutual agreement.", {"how": "agreed"}),
        ("renewal", "The Tenant may extend it.", {"how": "optional"}),
        (
            "non_solicit",
            "He shall not hire staff or call on customers.",
            {"whom": ("staff", "customers")},
        ),
        ("first_refusal", "It must match the offer.", {"form": "match"}),
        ("first_refusal", "It has a first right to negotiate.", {"form": "negotiation"}),
        ("first_refusal", "It has a right of first refusal.", {"form": "refusal"}),
        ("first_refusal", "It shall offer them first to him.", {"form": "offer"}),
        ("ip_ownership", "He hereby assigns all inventions.", {"how": "assigned"}),
        ("ip_ownership", "They are works made for hire.", {"how": "for_hire"}),
        ("ip_ownership", "He shall assign all inventions.", {"how": "promised"}),
        ("ip_ownership", "All inventions belong to it.", {"how": "owned"}),
        ("no_challenge", "He releases all claims.", {"form": "release"}),
        ("no_challenge", "He will not contest the marks.", {"form": "contest"}),
        ("no_challenge", "He will bring no action.", {"form": "sue"}),
        ("exclusivity", "It is the exclusive agent.", {"form": "rights"}),
        ("exclusivity", "It shall purchase the goods only from him.", {"form": "purchase"}),
        ("exclusivity", "It will deal with nobody else.", {"form": "others"}),
        ("insurance", "The Bank is an additional insured.", {"additional_insured": True}),
        ("non_compete", "He shall not work for a rival.", {"scope": "one"}),
        ("termination", "Either party may end it.", {"scope": "both", "notice": None}),
        ("change_of_control", "Then all shares move.", {"effect": "other"}),
        ("law", "The courts of France alone.", {"name": "France"}),
    ],
)
def test_a_known_sentence_is_read_loosely(kind, text, wanted):
    name = f"contract.{kind}"
    assert name in READ_LOOSELY
    value = read_loosely(name, text, 0, len(text), ())
    assert {key: getattr(value, key) for key in wanted} == wanted
