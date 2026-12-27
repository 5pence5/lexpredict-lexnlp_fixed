# SPDX-License-Identifier: MIT
"""Store a complete query in the same plain data format as the graph command."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, fields
from datetime import date
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

from .facts import Unit
from .model import Span
from .timing import Length

if TYPE_CHECKING:
    from .query import Query


class _Condition(NamedTuple):
    """Inputs needed to replay a conditional question, including after asdict()."""

    question: str
    trigger_only: frozenset[str]
    asked_by: str | None


class _Receipt(NamedTuple):
    """Only the sender and search choices are needed, never the original question."""

    sender: str | None
    search_sender: bool
    problem: Literal["sender", "time"] | None = None


class _Transfer(NamedTuple):
    """An outgoing transfer keeps the recipient separate from the bearer."""

    direction: Literal["to"]
    recipient: str


class _Refusal(NamedTuple):
    """A reason for declining before search, and whether to suggest nearby quotes."""

    reason: str
    suggest: bool = False


def plain_fields(query: Query) -> dict[str, Any]:
    """Keep arrays in the same order as the command's original named tuples."""
    result = asdict(query)
    result["topic"] = sorted(query.topic)
    result["kinds"] = sorted(query.kinds)
    result["passages"] = list(result["passages"])
    if query.due_by is not None:
        result["due_by"] = query.due_by.isoformat()
    if c := query.condition:
        result["condition"] = [c.question, sorted(c.trigger_only), c.asked_by]
    for name in ("receipt", "refusal"):
        if result[name] is not None:
            result[name] = list(result[name])
    return result


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys, including in passages and time limits."""
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Repeated key in saved query")
    return values


def _words(value: Any) -> frozenset[str]:
    if not isinstance(value, list | tuple | frozenset | set) or not all(
        isinstance(x, str) for x in value
    ):
        raise ValueError("Expected a list of words in saved query")
    return frozenset(value)


def _number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and isfinite(value))


def _length(value: Any) -> Length:
    if (
        not isinstance(value, Mapping)
        or value.keys() != {"value", "unit"}
        or not _number(value["value"])
        or value["value"] < 0
        or value["unit"] not in get_args(Unit.__value__)
    ):
        raise ValueError("Invalid length in saved query")
    return Length(**value)


def _span(value: Any) -> Span:
    if (
        not isinstance(value, Mapping)
        or value.keys() != {"doc", "start", "end"}
        or not isinstance(value["doc"], str)
        or type(value["start"]) is not int
        or type(value["end"]) is not int
    ):
        raise ValueError("Invalid passage in saved query")
    return Span(**value)


def _context(name: str, value: Any) -> _Condition | _Receipt | _Transfer | _Refusal:
    match (name, value):
        case "condition", [str(question), words, str() | None]:
            return _Condition(question, _words(words), value[2])
        case "receipt", [str() | None, bool(search), "sender" | "time" | None]:
            return _Receipt(value[0], search, value[2])
        case "receipt", ["to", str(recipient)] if recipient.strip():
            return _Transfer("to", recipient)
        case "refusal", [str(reason), bool(suggest)] if reason:
            return _Refusal(reason, suggest)
    raise ValueError(f"Invalid {name} in saved query")


def checked_fields(cls: type[Query], data: Mapping[str, Any]) -> dict[str, Any]:
    """Check every field. A missing restriction must never become a broader search."""
    if not isinstance(data, Mapping) or data.keys() != {f.name for f in fields(cls)}:
        raise ValueError("Expected every field of a saved query, with no extra fields")
    result = dict(data)
    for item in fields(cls):
        name = item.name
        value = data[name]
        if name in {"kinds", "topic"}:
            result[name] = _words(value)
        elif name == "minimum_topic":
            if not _number(value) or not 0 <= value <= 1:
                raise ValueError("Invalid minimum_topic in saved query")
        elif name == "passages":
            if not isinstance(value, list | tuple):
                raise ValueError("Expected an array of passages in saved query")
            result[name] = tuple(_span(s) for s in value)
        elif isinstance(item.default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"Expected a boolean for {name} in saved query")
        elif value is None:
            continue
        elif name == "recipient_fallback" and value not in ("two_party", "named"):
            raise ValueError("Invalid recipient_fallback in saved query")
        elif name in {"within", "ahead"}:
            result[name] = _length(value)
        elif name == "due_by":
            if isinstance(value, str):
                try:
                    value = date.fromisoformat(value)
                except ValueError:
                    raise ValueError("Invalid due_by in saved query") from None
            if type(value) is not date:
                raise ValueError("Invalid due_by in saved query")
            result[name] = value
        elif name in {"receipt", "condition", "refusal"}:
            result[name] = _context(name, value)
        elif not isinstance(value, str):
            raise ValueError(f"Expected text for {name} in saved query")
    return result
