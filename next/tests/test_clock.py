"""The timing helper itself, with a made-up clock."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest

from tests import clock


def one_step(n: int) -> float:
    """Each unit costs more from a certain length on, and then the same again."""
    return n * (1e-6 if n < 1000 else 1.65e-6)


def square(n: int) -> float:
    return n * 1e-6 + n * n * 1e-9


def check(monkeypatch: pytest.MonkeyPatch, cost: Callable[[int], float]) -> None:
    """Check ``cost`` where the first looks, at the time that passes, always seem too slow."""
    passed = processor = 0.0

    def run(n: int) -> None:
        nonlocal passed, processor
        passed += square(n)
        processor += cost(n)

    monkeypatch.setattr(clock, "_look", lambda: passed)
    monkeypatch.setattr(clock, "time", SimpleNamespace(process_time=lambda: processor))
    clock.check_growth(run, lambda n: n, 16_000, "made up")


def test_one_step_in_the_cost_is_no_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    check(monkeypatch, one_step)


def test_a_square_is_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AssertionError, match="grew"):
        check(monkeypatch, square)
