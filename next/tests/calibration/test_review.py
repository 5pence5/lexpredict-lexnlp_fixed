import json
import random
import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from lexnext import Candidate, Engine, ExtractionResult, ExtractorSpec, Registry, TextValue
from lexnext.calibration import (
    ConfidenceModel,
    Observation,
    Reviewer,
    build_reviewer,
    fit,
    leave_one_type_out,
    observe,
)
from lexnext.calibration import review as review_module
from lexnext.calibration.certify import MissLimit
from lexnext.core.plugins import Context
from lexnext.core.views import TextView

from .worlds import observations


class Finder:
    """Finds ``<letter><digits>`` with one rule per letter. ``b`` scores by its digits."""

    def __init__(self, name: str, pattern: str) -> None:
        self.spec = ExtractorSpec(
            id=name, version="1.0.0", kinds=frozenset({"code"}), locales=frozenset({"en"})
        )
        self._pattern = re.compile(pattern)

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        for m in self._pattern.finditer(view.text):
            yield Candidate(
                kind="code",
                start=m.start(),
                end=m.end(),
                value=TextValue(m[0]),
                rule_id=m[0][0],
                raw_score=int(m[0][1:]) / 100 if m[0][0] == "b" else None,
            )


def engine() -> Engine:
    registry = Registry()
    registry.add(Finder("codes.wide", r"[abc][0-9]{2}"))
    registry.add(Finder("codes.narrow", r"a[0-9]{2}"))
    return Engine(registry)


def labelled(rng: random.Random, documents: int) -> list[Observation]:
    """``a`` is nearly always right, ``b`` as often as it says, ``c`` hardly ever."""
    out: list[Observation] = []
    run = engine()
    for d in range(documents):
        codes = [f"{letter}{rng.randrange(100):02d}" for letter in "aabbcc"]
        result = run.extract(" ".join(codes), locale="en", overlaps="all")
        right = {}
        for e in result:
            chance = {"a": 0.99, "b": int(e.text[1:]) / 100, "c": 0.03}[e.text[0]]
            right.setdefault(e.start, rng.random() < chance)
        ids = {e.id for e in result if right[e.start]}
        out += observe(result, unit=f"d{d}", contract_type=f"t{d % 5}", correct=ids)
    return out


@pytest.fixture(scope="module")
def reviewer() -> Reviewer:
    return build_reviewer(labelled(random.Random(1), 300), dataset="codes", date="2026-12-23")


def test_agreement_is_counted_between_rules_not_repeats() -> None:
    result = engine().extract("a01 c02", locale="en", overlaps="all")
    assert [(o.rule_id, o.support) for o in observe(result, unit="u")] == [
        ("a", 1),
        ("a", 1),
        ("c", 0),
    ]


def test_a_rule_does_not_support_itself() -> None:
    result = engine().extract("c02 x", locale="en", overlaps="all")
    again = replace(result[0], id="again", end=result[0].end + 2)
    doubled = ExtractionResult(result.document, (result[0], again))
    assert [o.support for o in observe(doubled, unit="u")] == [0, 0]


def test_a_document_is_sorted(reviewer: Reviewer) -> None:
    result = engine().extract("a01 b50 b99 c02", locale="en", overlaps="all")
    review = reviewer.review(result, contract_type="t1")
    assert "a01" in [d.extraction.text for d in review.accepted]
    waiting = [d.extraction.text for d in review.to_review]
    assert waiting[0] == "b50"
    assert waiting[-1] == "c02"
    assert review.dropped == ()
    assert review.known_type
    assert not reviewer.review(result, contract_type="new").known_type
    places = [d.extraction.start for d in (*review.accepted, *review.to_review)]
    assert sorted(places) == [0, 4, 8, 12]


def test_weak_claims_are_dropped_only_under_a_miss_limit(reviewer: Reviewer) -> None:
    limited = Reviewer(reviewer.model, reviewer.policy, MissLimit(0.2, 0.1, 0.1, 100, 0.0))
    review = limited.review(
        engine().extract("b50 c02", locale="en", overlaps="all"), contract_type="t1"
    )
    assert [d.extraction.text for d in review.dropped] == ["c02"]


def test_an_unmeasured_extractor_always_goes_to_a_person(reviewer: Reviewer) -> None:
    registry = Registry()
    registry.add(Finder("codes.other", r"a[0-9]{2}"))
    result = Engine(registry).extract("a01", locale="en", overlaps="all")
    (decision,) = reviewer.review(result, contract_type="t1").to_review
    assert (decision.confidence, decision.reason) == (None, "never measured")


def test_the_reviewer_survives_json(reviewer: Reviewer) -> None:
    again = Reviewer.from_dict(json.loads(json.dumps(reviewer.to_dict())))
    assert again == reviewer
    with pytest.raises(ValueError, match="review-policy/1"):
        Reviewer.from_dict({})


def test_core_shows_the_fitted_confidence() -> None:
    model = fit(labelled(random.Random(2), 60), dataset="codes", date="d", use_support=False)
    registry = Registry()
    registry.add(Finder("codes.wide", r"[abc][0-9]{2}"))
    for table in model.tables():
        if table["extractor_id"] == "codes.wide":
            registry.add_calibration(table)
    kept = Engine(registry).extract("a01 c02", locale="en", min_confidence=0.8)
    assert [e.text for e in kept] == ["a01"]


def test_every_type_is_held_out_once() -> None:
    items = observations(random.Random(3), units=120, types=4)
    results = leave_one_type_out(items, error=0.3)
    assert [r.contract_type for r in results] == ["t0", "t1", "t2", "t3"]
    for result in results:
        assert not any(c.estimate.known_type for c in result.claims)
        assert result.error is None or 0 <= result.error <= 1


def test_whole_types_are_kept_apart_for_an_unseen_type_promise() -> None:
    items = observations(random.Random(4), units=300, types=60)
    reviewer = build_reviewer(items, dataset="x", date="d", error=0.3, unit="contract_type")
    (certificate,) = reviewer.policy.certificates
    assert certificate.threshold is not None
    assert certificate.units <= 30


def test_an_unseen_or_forgotten_type_goes_to_a_person_unless_asked(reviewer: Reviewer) -> None:
    result = engine().extract("a01", locale="en", overlaps="all")
    for name in (None, "new", "T1"):
        review = reviewer.review(result, contract_type=name)
        assert review.accepted == ()
        assert review.to_review[0].reason == "contract type not measured"
    asked = reviewer.review(result, contract_type="new", accept_unseen_types=True)
    assert [d.extraction.text for d in asked.accepted] == ["a01"]


def test_a_kind_without_a_certificate_goes_to_a_person(reviewer: Reviewer) -> None:
    result = engine().extract("a01", locale="en", overlaps="all")
    empty = Reviewer(reviewer.model, replace(reviewer.policy, certificates=()))
    (decision,) = empty.review(result, contract_type="t1").to_review
    assert decision.reason == "no certificate"


def test_every_extraction_is_in_one_list(reviewer: Reviewer) -> None:
    result = engine().extract("a01 b50 c02", locale="en", overlaps="all")
    review = reviewer.review(result, contract_type="t1")
    lists = (review.accepted, review.to_review, review.dropped, review.superseded)
    assert sorted(d.extraction.id for part in lists for d in part) == sorted(e.id for e in result)
    assert len(review.superseded) == 1


def test_changed_extractors_void_the_promise(reviewer: Reviewer) -> None:
    done = reviewer.review_text(engine(), "a01", locale="en", contract_type="t1")
    assert len(done.accepted) == 1
    registry = Registry()
    registry.add(Finder("codes.wide", r"[abc][0-9]{2}"))
    with pytest.raises(ValueError, match=r"codes\.narrow"):
        reviewer.review_text(Engine(registry), "a01", locale="en", contract_type="t1")
    registry.add(Finder("codes.other", r"a[0-9]{2}"))
    result = Engine(registry).extract("a01", locale="en", overlaps="all")
    review = reviewer.review(result, contract_type="t1")
    assert review.accepted == ()
    assert len(review.to_review) == 2


def test_measuring_and_checking_use_different_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[str]] = []
    real = review_module.fit

    def spy(items: list[Observation], **options: Any) -> ConfidenceModel:
        seen.append({o.unit for o in items})
        return real(items, **options)

    monkeypatch.setattr(review_module, "fit", spy)
    items = observations(random.Random(5), units=100)
    reviewer = build_reviewer(items, dataset="x", date="d", error=0.4)
    (fitted,) = seen
    assert len(fitted) == 50
    assert reviewer.policy.certificates[0].units <= 50
