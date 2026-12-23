import json
import math
import random
from dataclasses import replace
from itertools import pairwise

import pytest

from lexnext import Calibration
from lexnext.calibration import (
    ConfidenceModel,
    Observation,
    Scored,
    Source,
    fit,
    quality,
    reliability,
)
from lexnext.calibration.algebra import invert, mean_sigmoid, multiply

from .worlds import MODEL, RULES, observations


@pytest.fixture(scope="module")
def world() -> list[Observation]:
    return observations(random.Random(1), units=300)


@pytest.fixture(scope="module")
def model(world: list[Observation]) -> ConfidenceModel:
    return fit(world, dataset="made up", date="2026-12-23")


def confidence(model: ConfidenceModel, item: Observation) -> float:
    estimate = model.estimate(item)
    assert estimate is not None
    return estimate.confidence


def scored(model: ConfidenceModel, items: list[Observation]) -> list[Scored]:
    return [Scored(c.confidence, bool(c.item.correct), c.item.unit) for c in model.claims(items)]


def test_confidences_are_right_on_new_documents(model: ConfidenceModel) -> None:
    fresh = observations(random.Random(2), units=1500)
    raw = [Scored(o.raw_score, bool(o.correct), o.unit) for o in fresh if o.raw_score is not None]
    assert quality(raw).calibration_error > 0.2
    assert quality(scored(model, fresh)).calibration_error < 0.03


def test_rules_get_their_own_precision(model: ConfidenceModel) -> None:
    found = {
        rule: model.sources[RULES].estimate(rule, None).confidence
        for rule in ("good", "fair", "poor")
    }
    assert found["good"] == pytest.approx(0.92, abs=0.04)
    assert found["fair"] == pytest.approx(0.62, abs=0.06)
    assert found["poor"] == pytest.approx(0.18, abs=0.05)


def test_a_rule_seen_twice_is_not_trusted_blindly() -> None:
    items = [Observation(f"d{i}", RULES, "new", correct=True) for i in range(2)]
    items += [Observation(f"d{i}", RULES, "old", correct=i % 2 == 0) for i in range(100)]
    estimate = fit(items, dataset="x", date="d").sources[RULES].estimate("new", None)
    assert 0.55 < estimate.confidence < 0.9
    assert estimate.high - estimate.low > 0.3


def test_an_unseen_type_moves_confidence_to_the_middle_as_far_as_types_differ() -> None:
    def gap(type_sd: float) -> float:
        items = observations(random.Random(3), units=400, types=20, type_sd=type_sd)
        source = fit(items, dataset="x", date="d").sources[RULES]
        inside = [source.estimate("good", None, 0, f"t{t}").confidence for t in range(20)]
        unseen = source.estimate("good", None, 0, "never seen")
        assert not unseen.known_type
        return sum(inside) / 20 - unseen.confidence

    assert abs(gap(0.0)) < 0.03
    spread = observations(random.Random(3), units=400, types=20, type_sd=1.5)
    source = fit(spread, dataset="x", date="d").sources[RULES]
    assert source.type_sd > 1
    assert source.estimate("good", None).low < 0.7


def test_confidence_for_unseen_types_is_honest_on_average() -> None:
    known = observations(random.Random(4), units=600, types=30, type_sd=1.0)
    unseen = observations(random.Random(5), units=3000, types=200, type_sd=1.0, first_type=100)
    model = fit(known, dataset="x", date="d")
    assert quality(scored(model, unseen)).calibration_error < 0.05


def test_confidence_never_falls_when_the_score_or_agreement_rises() -> None:
    rng = random.Random(6)
    items = [  # the score is worse than useless here
        Observation(f"d{i}", MODEL, None, s, i % 3, None, rng.random() > s)
        for i, s in ((i, rng.random()) for i in range(400))
    ]
    source = fit(items, dataset="x", date="d").sources[MODEL]
    curve = [source.estimate(None, k / 50).confidence for k in range(51)]
    assert all(b >= a - 1e-12 for a, b in pairwise(curve))
    assert source.estimate(None, 0.5, 3).confidence >= source.estimate(None, 0.5).confidence


def test_picking_the_best_of_several_claims_does_not_inflate_confidence() -> None:
    def crowd(seed: int, units: int) -> list[Observation]:
        """Six extractors see the same words, each with its own noise."""
        rng = random.Random(seed)
        out = []
        for u in range(units):
            odds = rng.gauss(0, 1.5)
            right = rng.random() < 1 / (1 + math.exp(-odds))
            for k in range(6):
                score = 1 / (1 + math.exp(-odds - rng.gauss(0, 1.5)))
                source = Source(f"m{k}", "1", "date", "en")
                out.append(
                    Observation(f"u{u}", source, None, score, 3, None, right, (f"u{u}", 0, 9))
                )
        return out

    model = fit(crowd(2, 300), dataset="x", date="d")
    fresh = crowd(101, 2000)
    assert len(model.claims(fresh)) == 2000
    naive = []
    for start in range(0, len(fresh), 6):
        rated = [(confidence(model, o), o) for o in fresh[start : start + 6]]
        top, best = max(rated, key=lambda pair: pair[0])
        naive.append(Scored(top, bool(best.correct), best.unit))
    assert quality(naive).calibration_error > 0.12
    assert quality(scored(model, fresh)).calibration_error < 0.06


def test_a_huge_document_does_not_decide() -> None:
    small = [Observation(f"d{i}", RULES, "r", correct=True) for i in range(40)]
    huge = [Observation("huge", RULES, "r", correct=False) for _ in range(400)]
    source = fit(small + huge, dataset="x", date="d").sources[RULES]
    assert source.dependence > 0.5
    assert source.estimate("r", None).confidence > 0.8


def test_tables_give_the_core_the_same_numbers(world: list[Observation]) -> None:
    model = fit(world, dataset="made up", date="2026-12-23", use_support=False)
    tables = {t["extractor_id"]: Calibration.from_dict(t) for t in model.tables()}
    for rule in ("good", "poor"):
        assert (
            tables["rules"].apply(rule, None)
            == model.sources[RULES].estimate(rule, None).confidence
        )
    for score in (0.05, 0.4, 0.8, 0.97):
        told = tables["model"].apply(None, score)
        assert told == pytest.approx(
            model.sources[MODEL].estimate(None, score).confidence, abs=0.01
        )
    assert tables["rules"].apply("unknown rule", None) == pytest.approx(0.55, abs=0.15)


def test_tables_refuse_a_model_that_counts_agreement(model: ConfidenceModel) -> None:
    with pytest.raises(ValueError, match="use_support=False"):
        model.tables()


def test_the_model_survives_json(model: ConfidenceModel, world: list[Observation]) -> None:
    again = ConfidenceModel.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again == model
    assert again.claims(world[:50]) == model.claims(world[:50])
    broken = model.to_dict()
    broken["places"][0]["weights"].pop()
    with pytest.raises(ValueError, match="damaged"):
        ConfidenceModel.from_dict(broken)


def test_what_was_never_measured_has_no_confidence(
    model: ConfidenceModel, world: list[Observation]
) -> None:
    newer = replace(world[0], source=RULES._replace(extractor_version="2"))
    assert model.estimate(newer) is None
    assert model.claims([newer]) == []


def test_order_of_the_input_does_not_matter(world: list[Observation]) -> None:
    items = world[:300]
    shuffled = random.Random(0).sample(items, len(items))
    one = fit(items, dataset="x", date="d").sources[MODEL].estimate(None, 0.7).confidence
    two = fit(shuffled, dataset="x", date="d").sources[MODEL].estimate(None, 0.7).confidence
    assert one == pytest.approx(two, abs=1e-6)


def test_unlabelled_or_missing_data_is_refused(world: list[Observation]) -> None:
    with pytest.raises(ValueError, match="right or wrong"):
        fit([replace(world[0], correct=None)], dataset="x", date="d")
    with pytest.raises(ValueError, match="at least one"):
        fit([], dataset="x", date="d")


@pytest.mark.parametrize(
    "scores", [[-40.0, 3.0, 900.0], [0.5] * 3, [0.0, 1.0, 1.0], [-1e308, 0.0, 1e308]]
)
def test_any_scale_of_scores_works(scores: list[float]) -> None:
    items = [Observation(f"d{i}", MODEL, None, s, correct=i > 0) for i, s in enumerate(scores)]
    model = fit(items, dataset="x", date="d", use_support=False)
    for table in model.tables():
        Calibration.from_dict(table)
    for score in (*scores, 1e9, -1e9, 1e308, -1e308, math.nan, math.inf):
        assert 0 <= model.sources[MODEL].estimate(None, score).confidence <= 1


def test_equal_confidences_share_a_bin() -> None:
    items = [Scored(0.7, i < 7, str(i)) for i in range(10)]
    (only,) = reliability(items)
    assert (only.stated, only.actual, only.count) == (pytest.approx(0.7), 0.7, 10)


def test_algebra() -> None:
    matrix = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]
    inverse = invert(matrix)
    for i, row in enumerate(matrix):
        product = multiply(inverse, row)
        assert product == pytest.approx([float(i == j) for j in range(3)])
    with pytest.raises(ValueError, match="positive definite"):
        invert([[0.0]])
    assert mean_sigmoid(0, 4) == pytest.approx(0.5)
    rng = random.Random(0)
    sampled = [mean_sigmoid(rng.gauss(1, 1.5), 0) for _ in range(40000)]
    assert mean_sigmoid(1, 2.25) == pytest.approx(sum(sampled) / 40000, abs=0.005)


def test_nothing_is_claimed_beyond_the_measured_scores() -> None:
    items = [Observation(f"d{i}", MODEL, None, 0.4 + i / 1000, correct=i > 40) for i in range(200)]
    source = fit(items, dataset="x", date="d", use_support=False).sources[MODEL]
    assert source.estimate(None, 0.99) == source.estimate(None, 0.599)
    few = [Observation(f"d{i}", MODEL, None, 0.05 + i / 40, correct=True) for i in range(15)]
    source = fit(few, dataset="x", date="d", use_support=False).sources[MODEL]
    curve = [source.estimate(None, k / 100).confidence for k in range(101)]
    assert all(b >= a - 1e-12 for a, b in pairwise(curve))


def test_tables_cover_unscored_missing_and_unknown_rules() -> None:
    rng = random.Random(3)
    items = []
    for i in range(200):
        items.append(Observation(f"d{i}", MODEL, None, correct=True))
        items.append(Observation(f"d{i}", MODEL, "bad", correct=i % 10 == 0))
        items.append(Observation(f"d{i}", MODEL, "None", correct=i % 2 == 0))
        items.append(Observation(f"d{i}", MODEL, "head", rng.random(), correct=i % 3 > 0))
    model = fit(items, dataset="x", date="d", use_support=False)
    (table,) = [Calibration.from_dict(t) for t in model.tables()]
    source = model.sources[MODEL]
    for rule in ("bad", "None"):
        assert table.apply(rule, None) == source.estimate(rule, None).confidence
    unknown = table.apply("never seen", None)
    assert unknown is not None
    assert unknown <= source.estimate("never seen", None).confidence
    assert table.apply("head", 0.5) == pytest.approx(
        source.estimate("head", 0.5).confidence, abs=0.02
    )
    with pytest.raises(ValueError, match="may not be called"):
        fit([Observation("d", MODEL, "*", correct=True)], dataset="x", date="d")


def test_two_files_with_one_name_stay_apart() -> None:
    items = [
        Observation(f"u{i}", RULES, "r", correct=True, place=("contract.pdf", 0, 5))
        for i in range(30)
    ]
    assert len(fit(items, dataset="x", date="d").claims(items)) == 30


def test_the_order_of_equal_claims_does_not_matter() -> None:
    pair = [
        Observation("u", RULES, "r", correct=right, place=("d", 0, 5), key=key)
        for right, key in ((True, "b"), (False, "a"))
    ]
    model = fit(pair, dataset="x", date="d")
    assert [c.item.key for c in model.claims(pair)] == ["a"]
    assert [c.item.key for c in model.claims(pair[::-1])] == ["a"]


def test_a_clause_inside_a_clause_is_kept() -> None:
    outer, inner = (
        Observation("u", RULES, "r", correct=True, place=("d", 0, end)) for end in (90, 20)
    )
    model = fit([outer, inner], dataset="x", date="d")
    assert model.claims([outer, inner]) == model.claims([outer]) + model.claims([inner])


def test_damaged_numbers_are_refused(model: ConfidenceModel) -> None:
    data = model.to_dict()
    data["votes"][0]["weights"][0] = math.nan
    with pytest.raises(ValueError, match="damaged"):
        ConfidenceModel.from_dict(data)
