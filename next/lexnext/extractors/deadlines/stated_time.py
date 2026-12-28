"""A time of day written next to a calendar date.

Keep explicit numeric UTC offsets. A named local zone, "close of business"
or "midnight" needs more information than the clock alone gives.
"""

from __future__ import annotations

import re
from datetime import UTC, time, timedelta, timezone
from typing import Final

# Be more inclusive here than when resolving the instant. An unrecognised
# time zone must stay in the evidence and prevent a date-only answer.
_HOUR: Final = (
    r"(?:\d{1,2}[:.]\d\d(?::\d\d)?(?:\s*[ap]\.?\s?m\.?)?|\d{1,2}\s*[ap]\.?\s?m\.?"
    r"|(?:12\s+)?(?:noon|midnight)|(?:the\s+)?(?:close|end)\s+of\s+business)"
)
CLOCK_ON: Final = (
    rf"(?P<clock>{_HOUR}(?:\s+(?!on\b)[A-Za-z()0-9:+./_-]+){{0,4}}?)"
    r"\s*,?\s+(?:on|of)\s+"
)
CLOCK_AFTER: Final = re.compile(rf"\s*,?\s+(?:at\s+|(?={_HOUR}))", re.IGNORECASE)
_ZONE_MINUTES: Final = re.compile(r"(?<=[+-]\d\d):\d\d\b")
_ZONE_NOTE: Final = re.compile(
    r"\s*(?:(?:,\s*)?\([^()]{1,40}\)|,\s*(?:[A-Z]{2,5}\b|(?:[A-Za-z]+\s+){1,3}[Tt]ime\b))"
)
_READING: Final = re.compile(
    r"(?:(?P<noon>(?:12\s+)?noon)|(?P<hour>\d{1,2})(?:[:.](?P<minute>\d\d)(?::(?P<second>\d\d))?)?"
    r"(?:\s*(?P<half>[ap])\.?\s?m\.?)?)"
    r"(?:\s*(?P<zone>UTC|GMT)(?:\s*(?P<sign>[+-])(?P<zh>\d\d):?(?P<zm>\d\d))?)?",
    re.IGNORECASE,
)


def clock_end(text: str, stop: int) -> int:
    """Include a split UTC offset or a parenthesised zone at the end of the event."""
    if minutes := _ZONE_MINUTES.match(text, stop):
        stop = minutes.end()
    if note := _ZONE_NOTE.match(text, stop):
        stop = note.end()
    return stop


def read_clock(words: str) -> time | None:
    """Read a wall clock, including the offset only when it is explicit."""
    match = _READING.fullmatch(words.strip().rstrip("."))
    if not match:
        return None
    zone = UTC if match["zone"] else None
    if match["sign"]:
        hours, minutes = int(match["zh"]), int(match["zm"])
        if hours > 23 or minutes > 59:
            return None
        offset = timedelta(hours=hours, minutes=minutes)
        zone = timezone(-offset if match["sign"] == "-" else offset)
    if match["noon"]:
        return time(12, tzinfo=zone)
    hour = int(match["hour"])
    if half := match["half"]:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if half.lower() == "p" else 0)
    elif match["minute"] is None:
        return None  # "at 5" does not say which half of the day
    try:
        return time(hour, int(match["minute"] or 0), int(match["second"] or 0), tzinfo=zone)
    except ValueError:
        return None
