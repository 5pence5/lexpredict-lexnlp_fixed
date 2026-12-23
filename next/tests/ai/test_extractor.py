"""Tests for fields that run as an extractor inside the core."""

import json
import re

import pytest

from lexnext import Document, Engine, ExtractionResult, MoneyValue, Registry, TextValue, extract
from lexnext.ai import Field, FieldExtractor, ModelError, Request, fill
from lexnext.ai.prompts import PROMPT_VERSION
from lexnext.core.errors import ExtractorError
from lexnext.testing import check_extractor
from tests.ai.fakes import Fake, Said, gives, long_document, wanted
from tests.core.fakes import finder

FEE = "The Buyer shall pay a fee of $5,000 within 30 days."
LAW = "This Agreement is governed by the laws of England."
TEXT = f"😀 {FEE}\n\n{LAW}"

FIELDS = [
    Field("fee", "the fee", "money"),
    Field("law", "the governing law", kind="law.governing"),
    Field("english", "is it English law", "yes_no"),
    Field("cap", "a cap", "money"),
]
ITEMS = {
    "fee": ({"amount": "5000", "currency": None}, [FEE]),
    "law": ("the laws of England", [LAW]),
    "english": (True, [LAW, FEE]),
}


def read(request: Request) -> Said:
    """Give each value whose quotes are all shown."""
    names = wanted(request)
    known = {n: ITEMS[n] for n in names if n in ITEMS}
    shown = {n for n, (_, quotes) in known.items() if all(q in request.document for q in quotes)}
    return gives(**{n: [known[n]] if n in shown else [] for n in names})


def engine(model: Fake, fields: list[Field] = FIELDS, **options: object) -> Engine:
    registry = Registry()
    registry.add(FieldExtractor(fields, model=model, **options))
    return Engine(registry)


def test_values_become_extractions() -> None:
    result = extract(TEXT, locale="en", engine=engine(Fake(read)))
    found = {e.kind: e for e in result}
    assert set(found) == {"answer.fee", "law.governing", "answer.english"}
    fee, law, english = (found[k] for k in ("answer.fee", "law.governing", "answer.english"))
    assert (fee.text, fee.evidence) == (FEE, ())
    assert isinstance(fee.value, MoneyValue)
    # A text value stands at the words themselves, with the whole quote as evidence.
    assert (law.text, law.value) == ("the laws of England", TextValue("the laws of England"))
    assert [TEXT[s.start : s.end] for s in law.evidence] == [LAW]
    assert (english.text, english.value) == (LAW, TextValue("yes"))
    assert [TEXT[s.start : s.end] for s in english.evidence] == [FEE]
    assert [e.provenance.rule_id for e in (fee, law, english)] == ["stated", "stated", "judged"]
    assert fee.confidence is None
    assert (fee.attribute("field"), fee.attribute("model")) == ("fee", "fake")
    assert PROMPT_VERSION in fee.provenance.extractor_version


def test_doubtful_values_do_not_join_the_results() -> None:
    def blind(request: Request) -> Said:
        return "unclear" if "is it English law" in request.task else "yes"

    result = extract(TEXT, locale="en", engine=engine(Fake(read, blind=blind)))
    assert {e.kind for e in result} == {"answer.fee", "law.governing"}


def test_the_rules_for_plug_ins_hold() -> None:
    samples = [TEXT, Document(LAW), "", "Nothing here.", long_document(FEE, LAW)]
    check_extractor(FieldExtractor(FIELDS, model=Fake(read)), samples, "en")
    masked = FieldExtractor(
        FIELDS, model=Fake(read), mask={"Seller": "Party Two"}, window_tokens=600, workers=3
    )
    check_extractor(masked, samples, "en")


def test_results_survive_json() -> None:
    using = engine(Fake(read))
    result = extract(TEXT, locale="en", engine=using)
    text = result.to_json()
    again = ExtractionResult.from_dict(json.loads(text), TEXT, codec=using.codec)
    assert again == result
    for item in json.loads(text)["extractions"]:
        assert TEXT[item["start"] : item["end"]]


def test_masked_names_come_back_at_the_right_place() -> None:
    text = "😀 Acme  Ltd shall pay Bolt Co."
    field = Field("payer", "who pays")
    model = Fake(gives(payer=[("Party One", "Party One shall pay Bolt Co.")]))
    using = engine(model, [field], mask={"Acme Ltd": "Party One"})
    (found,) = extract(text, locale="en", engine=using)
    assert (found.text, found.value) == ("Acme  Ltd", TextValue("Acme Ltd"))
    assert "Acme" not in model.requests[0].document


def test_values_join_the_results_of_other_extractors() -> None:
    registry = Registry()
    registry.add(finder("plain.law", re.escape("England"), kind="place"))
    registry.add(FieldExtractor(FIELDS, model=Fake(read), extractor_id="ai.terms"))
    result = extract(TEXT, locale="de", engine=Engine(registry))
    assert {e.kind for e in result} == {"answer.fee", "law.governing", "answer.english", "place"}


def test_the_model_is_not_used_when_nobody_asks_for_its_kinds() -> None:
    model = Fake(read)
    registry = Registry()
    registry.add(finder("plain.law", "England", kind="place"))
    registry.add(FieldExtractor(FIELDS, model=model))
    assert len(extract(TEXT, locale="en", kinds=["place"], engine=Engine(registry))) == 1
    assert model.requests == []


@pytest.mark.parametrize("failure", [ModelError("timeout", "slow"), "junk"])
def test_a_part_that_was_not_read_fails_the_extractor(failure: Said) -> None:
    text = long_document(FEE, LAW)
    # The fee is found, but nobody knows what the part with the law says.
    model = Fake(lambda r: failure if LAW in r.document else read(r))
    using = engine(model, window_tokens=600)
    with pytest.raises(ExtractorError, match=r"ai\.fields"):
        extract(text, locale="en", engine=using)
    result = extract(text, locale="en", engine=using, on_error="collect")
    assert len(result) == 0
    assert [i.extractor_id for i in result.issues] == ["ai.fields"]
    assert "Buyer" not in result.issues[0].message


def test_reading_only_the_relevant_part_is_no_failure() -> None:
    text = long_document(FEE, LAW)
    using = engine(Fake(read), window_tokens=600, read="relevant")
    assert "answer.cap" not in {e.kind for e in extract(text, locale="en", engine=using)}


def test_refused_and_conflicting_values_give_no_extraction() -> None:
    fee = Field("fee", "the fee", "money")
    text = "The fee is $5. The fee is $6."
    two = gives(fee=[({"amount": n, "currency": None}, f"The fee is ${n}.") for n in ("5", "6")])
    assert fill(text, [fee], model=Fake(two))["fee"].status == "conflict"
    assert len(extract(text, locale="en", engine=engine(Fake(two), [fee]))) == 0
    invented = gives(fee=[({"amount": "7", "currency": None}, "The fee is $7.")])
    assert len(extract(text, locale="en", engine=engine(Fake(invented), [fee]))) == 0


def test_a_field_with_many_values_gives_many_extractions() -> None:
    text = "The fee is $5. The fee is $6."
    fee = Field("fee", "every fee", "money", many=True)
    both = gives(fee=[({"amount": n, "currency": None}, f"The fee is ${n}.") for n in ("5", "6")])
    result = extract(text, locale="en", engine=engine(Fake(both), [fee]))
    assert [e.text for e in result] == ["The fee is $5.", "The fee is $6."]
