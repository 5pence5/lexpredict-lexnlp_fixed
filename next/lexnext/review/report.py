"""Turns a review into text for a person."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from .model import GROUPS, Point, Quote, Review

_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~])")
_NOTE = (
    "This list points at words worth reading. It is no legal advice, "
    "and a short list does not mean that the contract is fine."
)


def to_markdown(review: Review, name: str = "") -> str:
    """Write a review as Markdown, with every quote. Doubtful points come last."""
    lines = [f"# Worth a look{': ' + _plain(name) if name else ''}", ""]
    if not review.points:
        lines += ["Nothing was found that is fairly sure.", ""]
    for group, title in GROUPS.items():
        if chosen := [p for p in review.points if p.group == group]:
            lines += [f"## {title}", "", *_points(chosen)]
    if review.doubtful:
        lines += ["## May be nothing", "", *_points(review.doubtful)]
    if review.not_checked:
        lines += ["## Not checked", "", *(f"- {_plain(n)}" for n in review.not_checked), ""]
    return "\n".join([*lines, f"_{_NOTE}_", ""])


def _points(points: Iterable[Point]) -> Iterator[str]:
    for point in points:
        yield f"**{_plain(point.title)}** {_plain(point.why)}"
        yield ""
        for quote in point.quotes:
            yield f"> {_quote(quote)}"
            yield ""


def _quote(quote: Quote) -> str:
    where = f" ({_plain(quote.clause)})" if quote.clause else ""
    return f"“{_plain(quote.text)}”{where}"


def _plain(text: str) -> str:
    """Return one line in which nothing works as Markdown or HTML."""
    return _SPECIAL.sub(r"\\\1", " ".join(text.split()))
