"""Get the points worth a reader's attention from the 3.0 core's contract review."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from reading import CORE

type Reviewer = Callable[[Any], dict[str, Any]]


def core_review() -> Reviewer | None:
    """Return a function that reviews an extraction result, or None when this core has none."""
    try:
        module = importlib.import_module(f"{CORE}.review")
    except ModuleNotFoundError:
        return None

    def run(found: Any) -> dict[str, Any]:
        result: dict[str, Any] = module.review(found).to_dict()
        for point in (*result["points"], *result["doubtful"]):
            point["group_title"] = module.GROUPS[point["group"]]
        return result

    return run


def with_review(engine: Callable[[Any], Any], review: Reviewer) -> Callable[[Any], Any]:
    """Add the review to an engine's result. The engine must return the core's own result."""

    def run(contract: Any) -> dict[str, Any]:
        found = engine(contract)
        try:
            points = review(found)
        except Exception as error:
            # The facts are still good. The message may quote the contract, so only the type is
            # passed on.
            points = {"failed": type(error).__name__}
        return {**found.to_dict(), "review": points}

    return run
