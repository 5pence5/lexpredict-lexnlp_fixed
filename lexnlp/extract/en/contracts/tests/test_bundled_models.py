"""Behaviour of the contract models that ship inside the package."""

from __future__ import annotations

import pytest

from lexnlp.extract.en.contracts.predictors import (
    ProbabilityPredictorContractType,
    ProbabilityPredictorIsContract,
)

LEASE_BODY = (
    "between Oak Property LLC, a Delaware limited liability company (the Landlord), and Pine Stores Inc. "
    "(the Tenant). 1. Premises. The Landlord leases to the Tenant the premises at the address below for a term of "
    "five years. 2. Rent. The Tenant shall pay the base rent in advance on the first day of each month. "
    "3. Default. If the Tenant fails to pay rent within ten days after notice, the Landlord may terminate. "
    "4. Governing Law. This document is governed by the laws of the State of New York. IN WITNESS WHEREOF, the "
    "parties have executed this document as of the date first written above."
)
LEASE = "LEASE AGREEMENT\n\nThis Lease Agreement is made as of March 1, 2024 " + LEASE_BODY
OPINION = (
    "UNITED STATES COURT OF APPEALS. Argued May 2, 2011. Decided July 8, 2011. Before the panel, Circuit Judges. "
    "The plaintiff appeals from the judgment of the district court granting summary judgment to the defendant on the "
    "claim for breach of the agreement. We review the grant of summary judgment de novo. The complaint alleged that "
    "the defendant failed to perform. For the reasons that follow, we affirm the judgment of the district court. "
) * 12


@pytest.fixture(autouse=True)
def default_models(monkeypatch) -> None:
    monkeypatch.delenv("LEXNLP_CONTRACT_TYPE_MODEL_TAG", raising=False)
    monkeypatch.delenv("LEXNLP_IS_CONTRACT_MODEL_TAG", raising=False)

    def refuse(tag):
        raise AssertionError(f"the bundled model should not need the catalog, asked for {tag}")

    monkeypatch.setattr("lexnlp.ml.predictor.get_path_from_catalog", refuse)


class TestIsContract:
    def test_tells_a_contract_from_an_opinion_about_one(self) -> None:
        predictor = ProbabilityPredictorIsContract()
        assert predictor.is_contract(LEASE) is True
        assert predictor.is_contract(OPINION) is False

    def test_does_not_need_the_word_agreement(self) -> None:
        deed = "DEED OF LEASE\n\nThis Deed is made on 1 March 2024 " + LEASE_BODY
        assert "agreement" not in deed.lower()
        assert ProbabilityPredictorIsContract().is_contract(deed)

    def test_same_text_gives_the_same_answer(self) -> None:
        predictor = ProbabilityPredictorIsContract()
        first = predictor.is_contract(LEASE, return_probability=True)
        assert first == predictor.is_contract(LEASE, return_probability=True)
        assert isinstance(first[1], float)

    def test_finds_an_attached_contract_only_when_asked(self) -> None:
        predictor = ProbabilityPredictorIsContract()
        attached = OPINION + LEASE * 4
        assert not predictor.is_contract(attached)
        assert predictor.is_contract(attached, scan_whole_document=True)

    @pytest.mark.parametrize("scan", [False, True])
    def test_blank_text_is_not_a_contract(self, scan: bool) -> None:
        predictor = ProbabilityPredictorIsContract()
        assert predictor.is_contract(" \n ", return_probability=True, scan_whole_document=scan) == (False, 0.0)


class TestContractType:
    @pytest.mark.parametrize(
        ("title", "expected"),
        [("EMPLOYMENT AGREEMENT", "EMPLOYMENT AGREEMENT"), ("FRANCHISE AGREEMENT", "FRANCHISE AGREEMENT")],
    )
    def test_uses_the_title(self, title: str, expected: str) -> None:
        text = f"{title}\n\nThis {title.title()} is entered into by the parties named below."
        assert ProbabilityPredictorContractType().detect_contract_type(text) == expected

    def test_long_documents_get_the_same_answer_as_their_opening(self) -> None:
        predictor = ProbabilityPredictorContractType()
        text = LEASE + " " * 4000 + "employment salary employee " * 5000
        whole = predictor.make_predictions(text, top_n=3)
        opening = predictor.make_predictions(text[:4000], top_n=3)
        assert whole.to_dict() == opening.to_dict()

    def test_blank_text_is_unknown(self) -> None:
        assert ProbabilityPredictorContractType().detect_contract_type("  ", unknown_classification="?") == "?"

    def test_probabilities_sum_to_one(self) -> None:
        predictor = ProbabilityPredictorContractType()
        assert predictor.make_predictions(LEASE, top_n=1000).sum() == pytest.approx(1.0)
