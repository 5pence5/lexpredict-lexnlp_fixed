# SPDX-License-Identifier: MIT
"""Write the same durations and notice limits in reviews, summaries and portfolios."""

from __future__ import annotations

from decimal import Decimal

from lexnext.core.model import Extraction
from lexnext.core.values import DurationValue


def _count(number: Decimal) -> str:
    count = f"{number:f}"
    return count.rstrip("0").rstrip(".") if "." in count else count


def duration_text(value: DurationValue, *, clear: bool = False) -> str:
    """Show the exact count, independent of the caller's decimal context."""
    count = _count(value.count)
    unit = value.unit if value.count == 1 else f"{value.unit}s"
    return f"{count} {'clear ' if clear else ''}{'business ' if value.business else ''}{unit}"


def renewal_limit_text(fact: Extraction[object]) -> str:
    """Say how often the agreement can renew when it gives a limit."""
    limit = fact.attribute("max_renewals")
    if not isinstance(limit, int):
        return ""
    return "once" if limit == 1 else f"up to {limit} times"


def notice_text(fact: Extraction[object]) -> str:
    """Describe the bounds as lead times, so a longer period means earlier notice."""
    value = fact.value
    if not isinstance(value, DurationValue):
        return str(value)
    clear = bool(fact.attribute("clear_days"))
    least = duration_text(value, clear=clear)
    more = fact.attribute("more_than")
    high = fact.attribute("maximum_count")
    if not isinstance(high, str):
        return f"more than {least}" if more else least
    maximum = DurationValue(Decimal(high), value.unit, value.business)
    most = duration_text(maximum, clear=clear)
    less = fact.attribute("less_than")
    if not more and not less:
        return least if least == most else f"{_count(value.count)} to {most}"
    lower = "more than" if more else "at least"
    upper = "less than" if less else "at most"
    return f"{lower} {least} and {upper} {most}"
