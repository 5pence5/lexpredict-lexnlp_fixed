# SPDX-License-Identifier: MIT
"""Works out which days are still to come, and writes them as a calendar file.

The file follows RFC 5545, so Outlook, Google Calendar and Apple Calendar can open it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

from lexnext.extractors.deadlines.compute import add_months

from .cells import KeyDate, Row, Source

_LINE_BYTES: Final = 75
_LONGEST_TITLE: Final = 120


@dataclass(frozen=True, slots=True)
class Event:
    """One day of one contract."""

    day: date
    file: str
    contract: str
    """Who the contract is with, or its file name."""
    what: str
    certain: bool
    why: tuple[str, ...]
    source: Source | None
    uid: str
    """Stays the same from run to run, so that a calendar replaces the event."""


def events(rows: Iterable[Row], today: date) -> list[Event]:
    """Return every known day, earliest first.

    A contract that renews itself is moved on to its next end on or after ``today``.
    Contracts that are in the folder twice count once.
    """
    found = []
    for row in rows:
        if row.same_as is not None:
            continue
        for item in row.dates:
            day, why = _moved_on(item, today)
            found.append(
                Event(
                    day,
                    row.file,
                    row.cell("title").shown or row.cell("parties").shown or row.file,
                    item.what,
                    item.certain and not why,
                    (*item.why, *why),
                    item.source,
                    _uid(row.file, item),
                )
            )
    return sorted(found, key=lambda e: (e.day, e.file, e.what))


def _moved_on(item: KeyDate, today: date) -> tuple[date, tuple[str, ...]]:
    day = date.fromisoformat(item.day)
    if item.repeats is None or day >= today:
        return day, ()
    if item.repeats <= 0:
        raise ValueError("a renewal interval must be positive")
    first = day
    end = date.fromisoformat(item.ends) if item.ends else day
    notice = item.notice_months
    try:
        # Count months backwards from each renewed end, then any remaining days.
        # Undo those days on both sides before skipping months. A 29-day notice
        # before March 1 and April 1 can fall on January 31 and March 3.
        anchor = first if notice is None else add_months(end, -notice)
        days = anchor - first
        # Clamp the estimate so even a review in year 9999 can find a past cap.
        target = min(today, date.max - days) + days
        elapsed = (target.year - anchor.year) * 12 + target.month - anchor.month
        times = max(0, (elapsed - 1) // item.repeats)
        if item.max_repeats is not None:
            times = min(times, item.max_repeats - 1)
        while day < today:
            times += 1
            months = times * item.repeats
            renewed = add_months(end, months)
            if notice is None:
                # Older rows give only the dates. Keep the earlier estimate.
                day = min(add_months(first, months), renewed - (end - first))
            else:
                day = add_months(renewed, -notice) - days
            if times == item.max_repeats:
                break  # keep the last past event for the workbook
    except (ValueError, OverflowError):  # after the last year that a date can have
        return first, ("it repeats, but the next day could not be worked out",)
    counted = "once" if times == 1 else f"{times} times"
    return day, (f"moved on from {first.isoformat()}, as if it was renewed {counted}",)


def _uid(file: str, item: KeyDate) -> str:
    place = item.source.start if item.source else 0
    text = "\0".join((file, item.what, item.day, str(place)))
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:32]


_HEADER: Final = b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//contract portfolio//EN\r\nX-LEXNEXT:"


def calendar_file(
    found: Iterable[Event],
    today: date,
    *,
    remind: Sequence[int] = (30, 7),
    made: datetime | None = None,
) -> bytes:
    """Return the days from ``today`` on as an iCalendar file.

    Args:
        found: What :func:`events` returned.
        today: Earlier days are left out.
        remind: How many days before each event to give a reminder.
        made: The time to write into the file. ``None`` means now.
    """
    if any(days < 0 for days in remind):
        raise ValueError("reminders must come before the event")
    when = (made or datetime.now(UTC)).astimezone(UTC)
    stamp = f"{_ymd(when.date())}T{when:%H%M%S}Z"
    reminders = sorted(set(remind), reverse=True)
    lines = [
        "CALSCALE:GREGORIAN",
        "X-WR-CALNAME:Contract dates",
    ]
    for event in found:
        if event.day >= today:
            lines += _event(event, stamp, today, reminders)
    lines.append("END:VCALENDAR")
    body = "".join(f"{folded}\r\n" for line in lines for folded in _fold(line)).encode()
    return _HEADER + hashlib.sha256(body).hexdigest().encode() + b"\r\n" + body


def untouched_calendar(path: Path) -> bool:
    """Return whether the header and everything after it are as we wrote them."""
    try:
        with path.open("rb") as source:
            if source.read(len(_HEADER)) != _HEADER:
                return False
            mark = source.readline(_LINE_BYTES)
            return mark == hashlib.file_digest(source, "sha256").hexdigest().encode() + b"\r\n"
    except OSError:
        return False


def _ymd(day: date) -> str:
    """Write all four year digits even where strftime drops leading zeroes."""
    return day.isoformat().replace("-", "")


def _event(event: Event, stamp: str, today: date, remind: Sequence[int]) -> Iterator[str]:
    title = f"{'' if event.certain else 'CHECK: '}{event.what} - {event.contract}"
    if len(title) > _LONGEST_TITLE:
        title = title[: _LONGEST_TITLE - 1].rstrip() + "\u2026"
    notes = [f"File: {event.file}"]
    if event.why:
        notes.append(f"Check first: {'; '.join(event.why)}")
    if event.source:
        where = f"Clause {event.source.clause}: " if event.source.clause else ""
        notes.append(f'{where}"{event.source.quote}"')
    notes.append("Worked out by a program. It is not legal advice.")
    yield "BEGIN:VEVENT"
    yield f"UID:{event.uid}@contract-portfolio"
    yield f"DTSTAMP:{stamp}"
    yield f"DTSTART;VALUE=DATE:{_ymd(event.day)}"
    if event.day < date.max:
        yield f"DTEND;VALUE=DATE:{_ymd(event.day + timedelta(days=1))}"
    yield f"SUMMARY:{_escape(title)}"
    yield f"DESCRIPTION:{_escape(chr(10).join(notes))}"
    yield "TRANSP:TRANSPARENT"
    for days in remind:
        if days <= (event.day - today).days:
            yield "BEGIN:VALARM"
            yield "ACTION:DISPLAY"
            yield f"TRIGGER:-P{days}D"
            yield f"DESCRIPTION:{_escape(title)}"
            yield "END:VALARM"
    yield "END:VEVENT"


_CONTROL: Final = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")


def _escape(text: str) -> str:
    """Write text so that no part of it can be taken for another line of the calendar."""
    text = _CONTROL.sub(" ", text.replace("\r\n", "\n"))
    for mark in ("\\", ";", ","):
        text = text.replace(mark, f"\\{mark}")
    return text.replace("\n", "\\n")


def _fold(line: str) -> Iterator[str]:
    """Cut a line at 75 bytes, never inside a character. The rest starts with a space."""
    piece, size = "", 0
    for char in line:
        width = len(char.encode())
        if size + width > _LINE_BYTES:
            yield piece
            piece, size = " ", 1
        piece += char
        size += width
    yield piece


__all__ = ["Event", "calendar_file", "events"]
