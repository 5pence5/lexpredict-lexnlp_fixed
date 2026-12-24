"""Turns a review into text for a person."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from lexnext.markdown import plain

from .model import GROUPS, Point, Quote, Review

_NOTE = (
    "This list points at words worth reading. It is no legal advice, "
    "and a short list does not mean that the contract is fine."
)


def to_markdown(review: Review, name: str = "") -> str:
    """Write a review as Markdown, with every quote. Doubtful points come last."""
    lines = [f"# Worth a look{': ' + plain(name) if name else ''}", ""]
    if not review.points:
        lines += ["Nothing was found that is fairly sure.", ""]
    for group, title in GROUPS.items():
        if chosen := [p for p in review.points if p.group == group]:
            lines += [f"## {title}", "", *_points(chosen)]
    if review.doubtful:
        lines += ["## May be nothing", "", *_points(review.doubtful)]
    if review.not_checked:
        lines += ["## Not checked", "", *(f"- {plain(n)}" for n in review.not_checked), ""]
    return "\n".join([*lines, f"_{_NOTE}_", ""])


def _points(points: Iterable[Point]) -> Iterator[str]:
    for point in points:
        yield f"**{plain(point.title)}** {plain(point.why)}"
        yield ""
        for quote in point.quotes:
            yield f"> {_quote(quote)}"
            yield ""


def _quote(quote: Quote) -> str:
    where = f" ({plain(quote.clause)})" if quote.clause else ""
    return f"“{plain(quote.text)}”{where}"
