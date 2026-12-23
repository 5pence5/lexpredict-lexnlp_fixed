"""Made-up worlds in which the true error rates are known."""

import math
import random

from lexnext.calibration import Claim, Estimate, Observation, Source

RULES = Source("rules", "1", "date", "en")
MODEL = Source("model", "1", "date", "en")


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def observations(
    rng: random.Random,
    *,
    units: int = 100,
    types: int = 10,
    type_sd: float = 0.0,
    first_type: int = 0,
) -> list[Observation]:
    """Rules with fixed precision and a model whose scores are far too confident."""
    shift = {f"t{first_type + t}": rng.gauss(0, type_sd) for t in range(types)}
    names = list(shift)
    out = []
    for u in range(units):
        kind = names[u % types]
        unit = f"{first_type}-{u}"
        for i in range(6):
            place = (unit, 10 * i, 10 * i + 5)
            if i < 3:
                rule, odds = [("good", 2.5), ("fair", 0.5), ("poor", -1.5)][i]
                right = rng.random() < sigmoid(odds + shift[kind])
                out.append(Observation(unit, RULES, rule, None, 0, kind, right, place))
            else:
                truth = rng.gauss(0, 1.5)
                right = rng.random() < sigmoid(truth + shift[kind])
                score = sigmoid(2 * truth + 2)
                out.append(Observation(unit, MODEL, None, score, 0, kind, right, place))
    return out


def claims(
    rng: random.Random, prefix: str, units: int, *, honest: float, kind: str = "date"
) -> list[Claim]:
    """Units of very different size, whose mistakes come in clusters.

    ``honest`` shifts the truth below the stated confidence, on the log-odds scale.
    """
    out = []
    source = Source("x", "1", kind, "en")
    for u in range(units):
        unit = f"{prefix}{u}"
        mood = rng.gauss(0, 1.0)
        for _ in range(rng.choice((1, 2, 3, 5, 30))):
            odds = rng.gauss(2, 1.5)
            right = rng.random() < sigmoid(odds + mood - honest)
            stated = sigmoid(odds)
            item = Observation(unit, source, correct=right, contract_type=f"{prefix}{u % 10}")
            out.append(Claim(item, Estimate(stated, stated, stated, known_type=True)))
    return out
