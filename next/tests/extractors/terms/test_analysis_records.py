from __future__ import annotations

import dataclasses
import json
import pickle

import pytest

from lexnext.extractors.terms import Analysis, Definition, Use, analyze


def test_an_import_is_addressable_and_survives_the_export():
    words = "Terms defined in the Fee Letter have the same meaning in this Deed"
    text = f"1. Terms. {words}.\n2. Price. Pay the fee."
    result = analyze(text)
    (source,) = result.imports
    assert source.instrument == "Fee Letter"
    assert source in tuple(result)
    assert result.get(source.id) is source
    assert result.get(source.clause) is result.clauses[0]
    data = json.loads(json.dumps(result.to_dict()))
    assert data["schema"] == "terms/1"
    assert "text" not in data
    (exported,) = data["imports"]
    assert exported == dataclasses.asdict(source)
    assert text[exported["start"] : exported["end"]] == words


def test_the_indexes_keep_source_order_and_do_not_change_the_result():
    text = "Fee fee Fee fee Fee fee."
    result = Analysis(
        text=text,
        definitions=(
            Definition(id="body", term="Fee", start=0, end=3, kind="means", body=(0, 7)),
            Definition(id="annex", term="Fee", start=8, end=11, kind="means", body=(8, 15)),
        ),
        uses=(
            Use(id="first", definition="annex", start=16, end=19),
            Use(id="second", definition="body", start=20, end=23),
        ),
    )
    before = pickle.dumps(result)
    data = result.to_dict()
    assert result.uses_of("Fee") == result.uses
    assert result.uses_of("fee") == ()
    for item in result:
        assert result.get(item.id) is item
    with pytest.raises(KeyError, match="unknown"):
        result.get("unknown")
    assert result.to_dict() == data
    assert pickle.dumps(result) == before
    changed = dataclasses.replace(result, uses=result.uses[1:])
    with pytest.raises(KeyError, match="first"):
        changed.get("first")
    assert changed.uses_of("Fee") == result.uses[1:]
