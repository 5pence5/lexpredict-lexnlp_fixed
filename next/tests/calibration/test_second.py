import json
import random
from dataclasses import replace

import pytest

from lexnext import Engine
from lexnext.calibration import (
    Claim,
    Observation,
    Opinion,
    Reviewer,
    Scored,
    SecondOpinion,
    build_reviewer,
    fit_second,
    leave_one_type_out,
    observe,
    quality,
)

from .test_review import engine
from .worlds import claims, observations, sigmoid

READER = "reader-1"


def read(rng: random.Random, item: Observation, skill: float) -> Opinion:
    """Score a claim. The more skill, the better right and wrong come apart."""
    odds = rng.gauss(skill if item.correct else -skill, 1.0)
    return Opinion(READER, sigmoid(3 * odds + 2))  # far too sure, and too kind


def with_opinions(items: list[Claim], rng: random.Random, skill: float) -> list[Claim]:
    return [replace(c, item=replace(c.item, opinion=read(rng, c.item, skill))) for c in items]


def test_a_good_reader_sharpens_confidence_and_keeps_it_honest() -> None:
    rng = random.Random(1)
    learn = with_opinions(claims(rng, "a", 300, honest=0.0), rng, 1.0)
    fresh = with_opinions(claims(rng, "b", 300, honest=0.0), rng, 1.0)
    second = fit_second(learn)
    assert second is not None

    def measure(items: list[Claim]) -> tuple[float, float]:
        found = quality([Scored(c.confidence, bool(c.item.correct), c.item.unit) for c in items])
        return found.brier, found.calibration_error

    before, after = measure(fresh), measure(second.apply(fresh))
    assert after[0] < 0.8 * before[0]
    assert after[1] < 0.04


@pytest.mark.parametrize("skill", [0.0, -1.0])
def test_a_reader_that_does_not_help_hardly_counts(skill: float) -> None:
    rng = random.Random(2)
    items = with_opinions(claims(rng, "a", 300, honest=0.0), rng, skill)
    second = fit_second(items)
    assert second is not None
    assert 0 <= second.weight < 0.03
    assert second.trust > 0.5


def test_kinds_without_opinions_keep_their_confidence() -> None:
    rng = random.Random(3)
    read_kind = with_opinions(claims(rng, "a", 50, honest=0.0, kind="duty"), rng, 1.0)
    other = claims(rng, "a", 50, honest=0.0, kind="date")
    second = fit_second([*read_kind, *other])
    assert second is not None
    assert second.kinds == {"duty"}
    assert second.apply(other) == other
    assert fit_second(other) is None


def test_partly_read_or_mixed_opinions_are_refused() -> None:
    rng = random.Random(4)
    bare = claims(rng, "a", 20, honest=0.0)
    items = with_opinions(bare, rng, 1.0)
    second = fit_second(items)
    assert second is not None
    with pytest.raises(ValueError, match="no second opinion"):
        fit_second([*items[1:], bare[0]])
    with pytest.raises(ValueError, match="no second opinion"):
        second.apply(bare)
    other = replace(items[0], item=replace(items[0].item, opinion=Opinion("reader-2", 0.5)))
    with pytest.raises(ValueError, match="several models"):
        fit_second([*items[1:], other])
    with pytest.raises(ValueError, match="'reader-1' was measured, not 'reader-2'"):
        second.apply([other])
    with pytest.raises(ValueError, match="between 0 and 1"):
        replace(items[0].item, opinion=Opinion(READER, float("nan")))


def test_a_reader_that_could_not_say_leaves_the_confidence_alone() -> None:
    rng = random.Random(8)
    items = with_opinions(claims(rng, "a", 60, honest=0.0), rng, 1.0)
    silent = [replace(c, item=replace(c.item, opinion=Opinion(READER, None))) for c in items[:9]]
    second = fit_second([*silent, *items[9:]])
    assert second == fit_second(items[9:])
    assert second is not None
    assert second.apply(silent) == silent
    assert not second.missing(silent[0].item)
    assert fit_second(silent) is None


def test_the_proven_limit_holds_and_more_is_accepted() -> None:
    broken, gains = 0, []
    for seed in range(12):
        rng = random.Random(seed)
        items = observations(rng, units=160)
        both = [replace(o, opinion=read(rng, o, 1.0)) for o in items]
        new = observations(rng, units=200, first_type=0)
        fresh = [replace(o, opinion=read(rng, o, 1.0)) for o in new]
        alone = build_reviewer(items, dataset="", date="", error=0.15)
        reviewer = build_reviewer(both, dataset="", date="", error=0.15)
        assert reviewer.second is not None
        plain = [c for c in alone.model.claims(new) if alone.policy.accepts(c)]
        rated = reviewer.second.apply(reviewer.model.claims(fresh))
        passed = [c for c in rated if reviewer.policy.accepts(c)]
        broken += sum(not c.item.correct for c in passed) > 0.15 * len(passed)
        gains.append(
            sum(bool(c.item.correct) for c in passed) - sum(bool(c.item.correct) for c in plain)
        )
    assert broken <= 3  # each may fail with a chance of 1 in 10
    assert sorted(gains)[2] > 0


def _labelled(run: Engine, rng: random.Random, documents: int) -> list[Observation]:
    out: list[Observation] = []
    for d in range(documents):
        text = " ".join(f"{letter}{rng.randrange(100):02d}" for letter in "aabbcc")
        result = run.extract(text, locale="en", overlaps="all")
        right = {e.start: rng.random() < {"a": 0.9, "b": 0.6, "c": 0.3}[e.text[0]] for e in result}
        said = {start: Opinion(READER, 0.95 if ok else 0.1) for start, ok in right.items()}
        out += observe(
            result,
            unit=f"d{d}",
            contract_type=f"t{d % 3}",
            correct={e.id for e in result if right[e.start]},
            opinions={e.id: said[e.start] for e in result},
        )
    return out


def test_a_claim_nobody_read_goes_to_a_person_until_it_is_read() -> None:
    run = engine()
    items = _labelled(run, random.Random(5), 200)
    reviewer = build_reviewer(items, dataset="codes", date="2026-12-23")
    reviewer = Reviewer.from_dict(json.loads(json.dumps(reviewer.to_dict())))
    result = run.extract("a01 b50 c02", locale="en", overlaps="all")

    first = reviewer.review(result, contract_type="t0")
    assert not first.accepted
    assert {d.reason for d in first.to_review} == {"no second opinion"}

    asked = [d.extraction for d in first.to_review]
    said = {e.id: Opinion(READER, 0.95 if e.text != "c02" else 0.1) for e in asked}
    then = reviewer.review(result, contract_type="t0", opinions=said)
    assert {d.extraction.text for d in then.accepted} == {"a01", "b50"}
    assert [d.extraction.text for d in then.to_review] == ["c02"]


def test_the_stored_form_says_that_a_second_model_is_needed() -> None:
    items = _labelled(engine(), random.Random(6), 60)
    with_reader = build_reviewer(items, dataset="", date="")
    without = build_reviewer([replace(o, opinion=None) for o in items], dataset="", date="")
    assert with_reader.to_dict()["schema"] == "review-policy/2"
    assert without.to_dict()["schema"] == "review-policy/1"
    assert without.second is None
    assert Reviewer.from_dict(without.to_dict()).second is None
    assert isinstance(Reviewer.from_dict(with_reader.to_dict()).second, SecondOpinion)


def test_unseen_types_are_rated_with_the_second_opinion_too() -> None:
    items = _labelled(engine(), random.Random(7), 90)
    for kept_out in leave_one_type_out(items, error=0.2):
        wrong = [c.confidence for c in kept_out.claims if not c.item.correct]
        right = [c.confidence for c in kept_out.claims if c.item.correct]
        assert max(wrong) < min(right)
