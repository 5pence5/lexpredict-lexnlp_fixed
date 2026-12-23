from __future__ import annotations

import json
from importlib import resources

import jsonschema
import pytest

from lexnext import (
    Block,
    Candidate,
    Document,
    ExtractionResult,
    Link,
    MoneyValue,
    Part,
    RunSettings,
    Span,
    extract,
)

from .fakes import Fake, engine, spec


def everything(view, context):
    yield Candidate(
        kind="a",
        start=0,
        end=5,
        value=MoneyValue(10, "GBP"),
        alternatives=(MoneyValue(10, "USD"),),
        raw_score=0.5,
        rule_id="r",
        evidence=(Span(6, 7),),
        parts=(Part("who", 0, 2), Part("who", 3, 5, MoneyValue(1))),
        attributes={"z": None, "b": True, "c": 1, "a": "é"},
        key="k",
    )
    yield Candidate(
        kind="a", start=6, end=7, links=(Link(kind="to", key="k"), Link(kind="to", block_id="b"))
    )


@pytest.fixture
def result():
    document = Document("abcde f \U0001f600", "file.txt", blocks=(Block("b", "clause", 0, 3),))
    return extract(
        document, locale="en", engine=engine(Fake(spec("t.a", "a", relations={"to"}), everything))
    )


def schema():
    path = resources.files("lexnext.core").joinpath("schema/extraction-1.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_json_matches_the_schema_and_round_trips(result):
    data = json.loads(result.to_json())
    jsonschema.Draft202012Validator.check_schema(schema())
    jsonschema.validate(data, schema())
    assert ExtractionResult.from_dict(data, result.document.text) == result
    assert len(result.relations) == 2
    assert result[0].parts_of("who")[1].value == MoneyValue(1)
    assert result[0].attribute("c") == 1
    assert "\U0001f600" not in result.to_json()
    assert hash(ExtractionResult.from_dict(data, result.document)) == hash(result)


def test_from_dict_refuses_other_texts(result):
    data = result.to_dict()
    with pytest.raises(ValueError, match="not the one"):
        ExtractionResult.from_dict(data, "abcde g")
    data["extractions"][0]["start"] = 1
    with pytest.raises(ValueError, match="position"):
        ExtractionResult.from_dict(data, result.document)


def test_sequence(result):
    assert len(result) == 2
    assert result[0] in result
    assert result[:1] == (result[0],)
    assert result.within(5, 8) == (result[1],)
    assert "abcde" not in repr(result) + repr(result.document)


def test_a_result_says_how_it_was_made(result):
    assert result.settings == RunSettings(("t.a",), "longest", None)
    data = json.loads(result.to_json())
    assert ExtractionResult.from_dict(data, result.document).settings == result.settings
    del data["settings"]  # as saved before the field existed
    assert ExtractionResult.from_dict(data, result.document).settings is None
    plugins = engine(Fake(spec("t.a", "a", relations={"to"}), everything))
    made = extract(result.document, locale="en", engine=plugins, overlaps="all")
    assert made.settings == RunSettings(("t.a",), "all")
