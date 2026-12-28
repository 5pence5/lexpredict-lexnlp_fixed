"""The optional model that says what amounts are for, with a stand-in for the network."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lexnext import Engine, Registry
from lexnext.extractors.money import analyse, encoder
from lexnext.extractors.money.encoder import PurposeEncoder
from lexnext.extractors.money.plugin import register, register_with_model
from lexnext.models import ModelFileError, ModelUnavailableError

LABELS = ("fee", "rent", "other")
TEXT = "The Tenant shall pay $500 a month. The Agent is paid 5% of sales."


class FakeModel:
    """Tokens are words. The network says "rent" when a tenant comes before the amount."""

    def __init__(self, name: str = "money-purpose") -> None:
        self.folder = Path("somewhere")
        self.manifest = SimpleNamespace(
            id=name,
            version="1.0.0",
            fingerprint="0123456789abcdef",
            labels={"purpose": LABELS},
            files={"encoder": None},
        )
        self.words = ["[start]", "[end]"]
        self.seen: list[list[str]] = []

    def tokenize(self, texts: Sequence[str]) -> list[Any]:
        out = []
        for number, text in enumerate(texts):
            ids = []
            for word in text.split():
                if word not in self.words:
                    self.words.append(word)
                ids.append(self.words.index(word))
            out.append(SimpleNamespace(text=number, ids=(0, *ids, 1)))
        return out

    def run(self, network: str, ids: list[tuple[int, ...]]) -> list[Any]:
        assert network == "encoder"
        words = [self.words[k] for k in ids[0]]
        self.seen.append(words)
        flat = [[0.0, 0.0, 0.0] for _ in words]
        rent = [[0.0, 4.0 if "%" not in word else -4.0, 0.0] for word in words]
        return ["hidden", [flat], [rent], [flat]]

    def map(self, function: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
        return [function(item) for item in items]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeModel:
    model = FakeModel()
    monkeypatch.setattr(encoder, "open_model", lambda *_, **__: model)
    (tmp_path / "money-purpose").mkdir()
    monkeypatch.setenv("LEXNEXT_MODELS", str(tmp_path))
    return model


def test_the_model_reads_the_words_around_each_amount(fake: FakeModel) -> None:
    start = TEXT.index("$500")
    [(label, probability)] = PurposeEncoder()(TEXT, [(start, start + 4)])
    assert label == "rent"
    assert probability == pytest.approx(0.9647, abs=1e-3)
    assert fake.seen[0][:7] == ["[start]", "The", "Tenant", "shall", "pay", ">>$500<<", "a"]
    assert fake.seen[0][-1] == "[end]"


def test_long_text_is_cut_as_in_training(fake: FakeModel) -> None:
    text = "a " * 600 + "$5" + " b" * 600
    PurposeEncoder()(text, [(1200, 1202)])
    assert (fake.seen[0].count("a"), fake.seen[0].count("b")) == (150, 60)
    assert ">>$5<<" in fake.seen[0]


def test_a_model_can_ask_for_what_stands_above(fake: FakeModel) -> None:
    fake.manifest.labels["context"] = ("title", "headings", "lead")
    rows = "\n".join(f"Row {n} | 1,00{n}" for n in range(9))
    lead = "The Supplier pays these sums to the Buyer each year."
    text = f"Supply Agreement\n\nRebates\n{lead}\n{rows}\nLast | £5"
    start = text.index("£5")
    PurposeEncoder()(text, [(start, start + 2)])
    words = fake.seen[0]
    parts = " ".join(words).split("[end]")
    assert parts[0].startswith("[start] Supply Agreement Rebates")  # the title: how it begins
    assert parts[1:3] == [" Supply Agreement ", " Rebates "]
    assert parts[3].startswith(" Supply Agreement")  # the passage, which already has the sentence
    assert ">>£5<<" in parts[3]


def test_nothing_to_ask() -> None:
    assert analyse("No amounts here.", purposes=lambda *_: []).terms == ()


def test_results_name_the_model(fake: FakeModel) -> None:
    with_model, without = Registry(), Registry()
    register_with_model(with_model)
    register(without)
    result = Engine(with_model).extract(TEXT, locale="en")
    terms = [f for f in result if f.kind.startswith(("payment.", "measure."))]
    assert terms[0].value.purpose == "rent"
    assert {f.provenance.extractor_id for f in terms} == {"money.model"}
    assert {f.provenance.extractor_version.split("+")[1] for f in terms} == {"1.0.0.01234567"}
    plain = Engine(without).extract(TEXT, locale="en")
    assert {f.provenance.extractor_id for f in plain} == {"money.en"}


def test_the_wording_of_a_cap_still_decides() -> None:
    text = "The Supplier's liability shall not exceed $500."
    [found] = analyse(text, purposes=lambda _, places: [("fee", 0.9)] * len(places)).terms
    assert (found.term.purpose, found.term.is_cap) == ("liability", True)


def test_words_are_kept_only_when_both_agree() -> None:
    text = "The monthly rent is $500."
    [plain] = analyse(text).terms
    assert plain.purpose_words
    [same] = analyse(text, purposes=lambda *_: [("rent", 0.9)]).terms
    [other] = analyse(text, purposes=lambda *_: [("fee", 0.8)]).terms
    assert (same.purpose_words, same.purpose_probability) == (plain.purpose_words, 0.9)
    assert (other.purpose_words, other.term.purpose) == (None, "fee")


def test_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEXNEXT_MODELS", raising=False)
    with pytest.raises(ModelUnavailableError):
        register_with_model(Registry())


def test_a_model_for_something_else(fake: FakeModel) -> None:
    fake.manifest.id = "obligations"
    with pytest.raises(ModelFileError):
        PurposeEncoder()


def test_the_same_purpose_cannot_have_two_scores(fake: FakeModel) -> None:
    fake.manifest.labels["purpose"] = ("rent", "rent", "fee")
    with pytest.raises(ModelFileError, match="purpose"):
        PurposeEncoder()


def test_the_scores_must_match_the_purposes(fake: FakeModel) -> None:
    fake.manifest.labels["purpose"] = ("fee", "rent")
    start = TEXT.index("$500")
    with pytest.raises(ModelFileError, match="purpose"):
        PurposeEncoder().chances(TEXT, [(start, start + 4)])


@pytest.mark.parametrize("fault", ["missing_view", "nan"])
def test_each_view_needs_finite_scores(
    fake: FakeModel, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    original = fake.run

    def broken(network: str, ids: list[tuple[int, ...]]) -> list[Any]:
        results = original(network, ids)
        if fault == "missing_view":
            return results[-2:]
        results[-1][0][0][0] = float("nan")
        return results

    monkeypatch.setattr(fake, "run", broken)
    start = TEXT.index("$500")
    with pytest.raises(ModelFileError, match="purpose"):
        PurposeEncoder()(TEXT, [(start, start + 4)])
