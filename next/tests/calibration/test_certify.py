import math
import random

import pytest

from lexnext.calibration import (
    AuditMonitor,
    Claim,
    Estimate,
    Fact,
    Observation,
    Policy,
    Source,
    certify,
    limit_missed,
    mix_change,
    units_needed,
)
from lexnext.calibration.certify import tally
from lexnext.calibration.evidence import Tally, error_limit, gains, log_evidence

from .worlds import claims


def true_error(policy: Policy, population: list[Claim], error: float) -> float:
    """The promised quantity, measured on a huge population: positive if broken."""
    (certificate,) = policy.certificates
    if certificate.threshold is None:
        return -1.0
    tallies = tally(population, certificate.threshold, lambda c: c.item.unit)
    return -math.fsum(gains(tallies, error, certificate.cap)) / len(tallies)


@pytest.mark.parametrize("honest", [0.0, 0.7, 1.5])
def test_the_promise_is_kept(honest: float) -> None:
    """Also when confidences are far too high, sizes differ and mistakes cluster."""
    rng = random.Random(7)
    population = claims(rng, "p", 5000, honest=honest)
    broken = certified = 0
    trials = 100
    for trial in range(trials):
        policy = certify(
            claims(rng, f"a{trial}-", 60, honest=0.0),  # tuned in a kinder world
            claims(rng, f"b{trial}-", 120, honest=honest),
            error=0.15,
            risk=0.1,
        )
        certified += policy.certificates[0].threshold is not None
        broken += true_error(policy, population, 0.15) > 0
    # 0.1 is the promise; leave room for three standard errors of 100 trials.
    assert broken / trials <= 0.1 + 3 * math.sqrt(0.09 / trials)
    if honest == 0:
        assert certified > trials / 2


def test_evidence_against_a_true_limit_is_rare_in_the_worst_case() -> None:
    rng = random.Random(8)
    alarms = 0
    for _ in range(4000):
        tallies = [Tally(1, float(rng.random() < 0.1)) for _ in range(60)]
        alarms += log_evidence(gains(tallies, 0.1, 1.0), 0.5) >= math.log(10)
    assert alarms / 4000 <= 0.1


def test_error_limit_covers_the_truth() -> None:
    rng = random.Random(9)
    missed = 0
    for _ in range(300):
        tallies = [Tally(4, sum(rng.random() < 0.2 for _ in range(4))) for _ in range(50)]
        missed += error_limit(tallies, 0.1, 4) < 0.2
    assert missed / 300 <= 0.13
    assert error_limit([], 0.1, 1) == pytest.approx(1)


def test_too_few_documents_are_refused_with_the_number_needed() -> None:
    rng = random.Random(10)
    policy = certify(
        claims(rng, "a", 50, honest=-3), claims(rng, "b", 10, honest=-3), error=0.05, risk=0.1
    )
    (certificate,) = policy.certificates
    assert certificate.threshold is None
    assert "at least 45 are needed" in certificate.reason
    assert units_needed(0.05, 0.1) == 45
    assert not any(policy.accepts(c) for c in claims(rng, "c", 5, honest=0))


def test_every_kind_can_have_its_own_promise() -> None:
    rng = random.Random(11)

    def both(prefix: str, units: int) -> list[Claim]:
        good = claims(rng, prefix, units, honest=-3, kind="date")
        return good + claims(rng, prefix, units, honest=4, kind="party")

    policy = certify(both("a", 100), both("b", 200), per="kind", error=0.1, risk=0.1)
    found = {c.segment: c for c in policy.certificates}
    assert found["date"].threshold is not None
    assert found["party"].threshold is None
    assert found["date"].risk == pytest.approx(0.05)
    (stranger,) = claims(rng, "s", 1, honest=0, kind="money")[:1]
    assert policy.threshold(stranger.item) is None


def test_shared_documents_and_types_are_refused() -> None:
    rng = random.Random(12)
    one = claims(rng, "a", 20, honest=0)
    with pytest.raises(ValueError, match="share"):
        certify(one, one)
    with pytest.raises(ValueError, match="share"):
        certify(one[: len(one) // 2], one[len(one) // 2 :], unit="contract_type")
    with pytest.raises(ValueError, match="no certificate of its own"):
        certify(one, one, unit="contract_type", per="contract_type")


def test_types_count_once_each_for_unseen_types() -> None:
    rng = random.Random(13)
    policy = certify(
        claims(rng, "a", 100, honest=-3),
        claims(rng, "b", 100, honest=-3),
        unit="contract_type",
        error=0.1,
        risk=0.1,
    )
    (certificate,) = policy.certificates
    assert certificate.threshold is None  # 10 types can never prove 10%
    assert "10 checked units; at least 22" in certificate.reason


def test_the_floor_holds_whatever_the_average_allows() -> None:
    rng = random.Random(14)
    policy = certify(claims(rng, "a", 100, honest=-3), claims(rng, "b", 200, honest=-3), error=0.1)
    threshold = policy.certificates[0].threshold
    assert threshold is not None
    assert threshold >= 0.8


def test_missed_facts_stay_below_the_limit() -> None:
    rng = random.Random(15)

    def facts(units: int) -> list[Fact]:
        return [
            Fact(f"u{u}", None if rng.random() < 0.02 else rng.betavariate(3, 1))
            for u in range(units)
            for _ in range(5)
        ]

    population = facts(20000)
    broken = 0
    for _ in range(60):
        limit = limit_missed(facts(150), fitted_units=(), missed=0.1, risk=0.1)
        assert limit.threshold is not None
        assert limit.never_found < 0.1
        lost = sum(f.confidence is None or f.confidence < limit.threshold for f in population)
        broken += lost / len(population) > 0.1
    assert broken <= 13
    hopeless = limit_missed([Fact(f"u{u}", None) for u in range(50)], fitted_units=())
    assert hopeless.threshold is None
    assert hopeless.never_found == pytest.approx(1)


def test_audits_rarely_raise_false_alarms_and_soon_notice_a_change() -> None:
    rng = random.Random(16)
    false = 0
    for _ in range(300):
        monitor = AuditMonitor(error=0.1, false_alarm=0.1)
        false += any(
            monitor.add(2, 2, sum(rng.random() < 0.1 for _ in range(2))) for _ in range(400)
        )
    assert false / 300 <= 0.1

    delays = []
    for _ in range(50):
        monitor = AuditMonitor(error=0.1)
        for _ in range(500):  # a long good record first
            monitor.add(2, 2, sum(rng.random() < 0.03 for _ in range(2)))
        assert not monitor.alarm
        delay = 1
        while not monitor.add(2, 2, sum(rng.random() < 0.4 for _ in range(2))):
            delay += 1
        delays.append(delay)
    assert sorted(delays)[25] < 40


def test_a_changed_mix_is_seen_and_the_same_mix_is_not() -> None:
    rng = random.Random(17)
    old = claims(rng, "a", 60, honest=0)
    assert mix_change(old, claims(rng, "b", 40, honest=0), draws=199).p_value > 0.02
    changed = mix_change(old, claims(rng, "c", 40, honest=0, kind="party"), draws=199)
    assert changed.p_value == pytest.approx(0.005)
    assert changed.distance == pytest.approx(1)


def one_rule_world(prefix: str, sizes: list[int], wrong: list[int]) -> list[Claim]:
    """Units with a given number of claims, all at 0.95, and a given number wrong."""
    source = Source("x", "1", "date", "en")
    estimate = Estimate(0.95, 0.9, 0.99, known_type=True)
    return [
        Claim(Observation(f"{prefix}{u}", source, correct=i >= bad), estimate)
        for u, (size, bad) in enumerate(zip(sizes, wrong, strict=True))
        for i in range(size)
    ]


def test_a_few_long_bad_documents_are_not_averaged_away() -> None:
    sizes = [5] * 390 + [300] * 10
    tuning = one_rule_world("a", [5] * 100, [0] * 100)
    bad = certify(tuning, one_rule_world("b", sizes, [0] * 390 + [300] * 10), cap=1)
    assert bad.certificates[0].threshold is None  # 10 of 400 documents, 61% of the claims
    fine = certify(tuning, one_rule_world("c", sizes, [0] * 400), cap=1)
    assert fine.certificates[0].threshold is not None


def test_testing_stops_at_the_first_failure() -> None:
    """The middle band is bad, and the lowest is large enough to hide it."""
    source = Source("x", "1", "date", "en")

    def world(prefix: str, *, middle: bool, slips: int) -> list[Claim]:
        out = []
        for u in range(300):
            bands = [(0.99, True)] * 4 + [(0.9, middle)] * 4 + [(0.85, u >= slips)] * 50
            for stated, right in bands:
                estimate = Estimate(stated, stated, stated, known_type=True)
                out.append(Claim(Observation(f"{prefix}{u}", source, correct=right), estimate))
        return out

    tuning = world("a", middle=True, slips=3)  # so that testing starts at 0.99
    bad = certify(tuning, world("b", middle=False, slips=0), cap=1).certificates[0]
    assert bad.threshold == 0.99
    good = certify(tuning, world("c", middle=True, slips=0), cap=1).certificates[0]
    assert good.threshold == 0.8


def test_types_weigh_the_same_whatever_their_size() -> None:
    source = Source("x", "1", "date", "en")
    estimate = Estimate(0.95, 0.9, 0.99, known_type=True)

    def world(prefix: str, bad: int) -> list[Claim]:
        return [
            Claim(
                Observation(
                    f"{prefix}{t}-{i}", source, contract_type=f"{prefix}{t}", correct=t >= bad
                ),
                estimate,
            )
            for t in range(60)
            for i in range(1 if t < bad else 50)
        ]

    good = certify(world("a", 0), world("b", 0), unit="contract_type")
    assert good.certificates[0].threshold is not None
    assert good.certificates[0].cap == 1
    # A quarter of the types is all wrong, yet only 1 claim in 150.
    bad = certify(world("a", 0), world("b", 15), unit="contract_type")
    assert bad.certificates[0].threshold is None


def test_one_company_with_many_types_is_still_one_company() -> None:
    source = Source("x", "1", "date", "en")
    estimate = Estimate(0.95, 0.9, 0.99, known_type=True)
    first, second = (
        [
            Claim(Observation("acme", source, contract_type=f"{side}{t}", correct=True), estimate)
            for t in range(40)
        ]
        for side in "ab"
    )
    with pytest.raises(ValueError, match="share"):
        certify(first, second, unit="contract_type")


@pytest.mark.parametrize("cap", [0, -1, math.nan, math.inf])
def test_senseless_caps_are_refused(cap: float) -> None:
    with pytest.raises(ValueError, match="cap"):
        certify([], [], cap=cap)


def test_miss_limits_refuse_facts_the_model_was_fitted_on() -> None:
    with pytest.raises(ValueError, match="not fitted on"):
        limit_missed([Fact("u1", 0.9)], fitted_units={"u1"})
    with pytest.raises(ValueError, match="between 0 and 1"):
        Fact("u1", math.nan)


def test_an_audit_weighs_documents_as_the_promise_did() -> None:
    rng = random.Random(18)
    alarms = 0
    for _ in range(60):
        monitor = AuditMonitor(error=0.1, cap=8)
        for _ in range(300):  # short documents are bad, but most claims are in long ones
            size, rate = rng.choice(((1, 0.25), (10, 0.02)))
            monitor.add(size, size, sum(rng.random() < rate for _ in range(size)))
            if monitor.alarm:
                alarms += 1
                break
    assert alarms <= 6
