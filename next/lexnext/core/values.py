"""Typed values, and how they turn into JSON and back.

Numbers are exact: constructors take ``Decimal`` or ``int`` and reject
``float``, NaN and infinities.
"""

from __future__ import annotations

import calendar
import re
import types
import typing
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from functools import cache, partial
from typing import Any, Final, Literal, cast

type Json = str | int | float | bool | list["Json"] | dict[str, "Json"] | None
type StrPairs = tuple[tuple[str, str], ...]

DURATION_UNITS: Final = (
    "second",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "quarter",
    "year",
)
_CURRENCY: Final = re.compile(r"[A-Z]{3}")
_TAG: Final = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")


def exact(value: Decimal | int) -> Decimal:
    """Return a finite ``Decimal``, or raise for anything inexact."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise TypeError("numbers must be Decimal or int, never float")
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError("numbers must be finite")
    return result


def _pairs(items: Mapping[str, str] | StrPairs) -> StrPairs:
    pairs = tuple((k, v) for k, v in (items.items() if isinstance(items, Mapping) else items))
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in pairs):
        raise TypeError("names and values must be str")
    return pairs


def _check_str(*values: object) -> None:
    if not all(value is None or isinstance(value, str) for value in values):
        raise TypeError("expected str")


@dataclass(frozen=True, slots=True)
class NumberValue:
    """A plain number."""

    amount: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", exact(self.amount))


@dataclass(frozen=True, slots=True)
class MoneyValue:
    """An amount of money."""

    amount: Decimal
    currency: str | None = None
    """ISO 4217 code, or ``None`` when the text does not settle it."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", exact(self.amount))
        if self.currency is not None and not _CURRENCY.fullmatch(self.currency):
            raise ValueError("currency must be a three-letter ISO 4217 code")


@dataclass(frozen=True, slots=True)
class PercentValue:
    """A percentage. 5.5% stores 5.5."""

    percent: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "percent", exact(self.percent))

    @property
    def fraction(self) -> Decimal:
        """The percentage as a fraction of one, so 5.5% gives 0.055."""
        sign, digits, exponent = self.percent.as_tuple()
        # Shifting the exponent keeps every digit. Arithmetic would round to 28.
        return Decimal((sign, digits, cast("int", exponent) - 2))


@dataclass(frozen=True, slots=True)
class DateValue:
    """A calendar date, or the parts of it that the text gives."""

    year: int | None = None
    month: int | None = None
    day: int | None = None

    def __post_init__(self) -> None:
        for part in (self.year, self.month, self.day):
            if part is not None and (isinstance(part, bool) or not isinstance(part, int)):
                raise TypeError("date parts must be int or None")
        if self.year is None and self.month is None and self.day is None:
            raise ValueError("a date needs at least one part")
        if self.year is not None and not 1 <= self.year <= 9999:
            raise ValueError("year is out of range")
        if self.month is not None and not 1 <= self.month <= 12:
            raise ValueError("month is out of range")
        if self.day is not None:
            # An unknown year may be a leap year; an unknown month may have 31 days.
            longest = (
                31
                if self.month is None
                else calendar.monthrange(2000 if self.year is None else self.year, self.month)[1]
            )
            if not 1 <= self.day <= longest:
                raise ValueError("day is out of range for the month")


@dataclass(frozen=True, slots=True)
class DurationValue:
    """A length of time in the unit the text uses. Never converted."""

    count: Decimal
    unit: str
    business: bool = False
    """Whether it counts business or working days."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "count", exact(self.count))
        if self.unit not in DURATION_UNITS:
            raise ValueError("unknown duration unit")


@dataclass(frozen=True, slots=True)
class TextValue:
    """A name or term in a normal form."""

    normalized: str

    def __post_init__(self) -> None:
        if not isinstance(self.normalized, str):
            raise TypeError("normalized must be str")


@dataclass(frozen=True, slots=True)
class ReferenceValue:
    """A reference to a case, law, treaty or rule.

    What it refers to is the kind of the extraction, such as ``citation.case``.
    Two mentions of the same place have an equal ``id``. Two mentions of the
    same law or case have an equal ``work_id``.
    """

    jurisdiction: str
    """Lower case, such as ``eu``, ``gb-sct``, ``us-ca`` or ``int``."""
    form: Literal["full", "short", "named", "supra", "id", "relative"] = "full"
    status: Literal["resolved", "ambiguous", "unresolved"] = "resolved"
    id: str | None = None
    work_id: str | None = None
    pinpoint: StrPairs = ()
    """Pairs of unit and value, outermost first."""
    candidates: tuple[str, ...] = ()
    title: str | None = None
    court: str | None = None
    date: str | None = None
    url: str | None = None
    fields: StrPairs = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(sorted(_pairs(self.fields))))
        object.__setattr__(self, "pinpoint", _pairs(self.pinpoint))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        _check_str(self.id, self.work_id, self.title, self.court, self.date, self.url)
        _check_str(*self.candidates)
        if not isinstance(self.jurisdiction, str):
            raise TypeError("jurisdiction must be str")
        if self.form not in ("full", "short", "named", "supra", "id", "relative"):
            raise ValueError("unknown form of reference")
        if self.status not in ("resolved", "ambiguous", "unresolved"):
            raise ValueError("unknown status of reference")


@dataclass(frozen=True, slots=True)
class IdentifierValue:
    """A registered number, such as a company, VAT or bank account number."""

    scheme: str
    """Such as ``gb.vat``, ``de.hrb`` or ``iban``."""
    value: str
    """The number in its normal form."""
    valid: bool | None = None
    """Result of the check digit, or ``None`` when the scheme has none."""
    jurisdiction: str | None = None
    fields: StrPairs = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(sorted(_pairs(self.fields))))
        _check_str(self.jurisdiction)
        if not isinstance(self.scheme, str) or not isinstance(self.value, str):
            raise TypeError("scheme and value must be str")
        if self.valid not in (True, False, None):
            raise ValueError("valid must be True, False or None")


type RangeEnd = NumberValue | MoneyValue | PercentValue | DateValue | DurationValue


@dataclass(frozen=True, slots=True)
class RangeValue:
    """A range. Either end may be open, but not both."""

    low: RangeEnd | None
    high: RangeEnd | None
    low_inclusive: bool = True
    high_inclusive: bool = True

    def __post_init__(self) -> None:
        if self.low is None and self.high is None:
            raise ValueError("a range needs at least one end")
        for end in (self.low, self.high):
            if end is not None and not isinstance(
                end, (NumberValue, MoneyValue, PercentValue, DateValue, DurationValue)
            ):
                raise TypeError("a range end must be a number, money, percent, date or duration")
        if self.low is not None and self.high is not None and type(self.low) is not type(self.high):
            raise ValueError("both ends of a range must have the same type")


@dataclass(frozen=True, slots=True)
class ValueType:
    """How one class of values is written as JSON and read back."""

    tag: str
    cls: type[Any]
    to_json: Callable[[Any], dict[str, Json]]
    from_json: Callable[[dict[str, Json]], Any]
    shift: Callable[[Any, int], Any] | None = None
    """Add a source offset if the value itself holds positions, such as a payment schedule."""


def value_type(tag: str, cls: type[Any]) -> ValueType:
    """Describe a frozen dataclass as a value type, using its type hints.

    Supports ``str``, ``int``, ``bool``, ``Decimal``, enums, ``Literal``,
    optional fields, tuples, core values and nested frozen dataclasses. A union
    may hold several core values, but otherwise only types that look different
    in JSON. Anything else raises ``TypeError`` here, not when results are read.
    """
    try:
        _check_class(cls, ())
    except NameError as error:
        raise TypeError(
            f"the type hints of {cls.__name__} cannot be resolved; define value classes "
            "at the top level of a module"
        ) from error
    return _core_type(tag, cls)


def _core_type(tag: str, cls: type[Any]) -> ValueType:
    # Partials of module functions, so that value types can be sent to other processes.
    return ValueType(tag, cls, _write_fields, partial(_read_fields, cls))


def _check_class(cls: type[Any], outer: tuple[type[Any], ...]) -> None:
    params = getattr(cls, "__dataclass_params__", None)
    if params is None or not params.frozen or params.eq is False:
        raise TypeError("a value class must be a frozen dataclass with equality")
    if cls in outer:
        return
    hints = _hints(cls)  # type: ignore[arg-type]  # classes are hashable
    for item in fields(cls):
        where = f"{cls.__name__}.{item.name}"
        if item.name == "type":
            raise TypeError(f"{where}: 'type' is the JSON name of the value tag; use another name")
        if not item.init:
            raise TypeError(f"{where}: every field must be an argument of the constructor")
        _json_shape(hints[item.name], where, (*outer, cls))


def _json_shape(hint: Any, where: str, outer: tuple[type[Any], ...]) -> str:
    """Return what a type looks like in JSON, or raise when it is not supported."""
    if isinstance(hint, typing.TypeAliasType):
        return _json_shape(hint.__value__, where, outer)
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        shapes = [_json_shape(arg, where, outer) for arg in _flatten(args)]
        plain = [shape for shape in shapes if shape != "core value"]
        if len(plain) != len(set(plain)):
            raise TypeError(f"{where}: two types of the union look the same in JSON")
        return "union"
    if origin is Literal:
        kinds = {type(arg) for arg in args}
        if kinds in ({str}, {int}):
            return "string" if kinds == {str} else "integer"
    elif origin is tuple and args:
        for arg in args:
            if arg is not Ellipsis:
                _json_shape(arg, where, outer)
        return "list"
    elif hint in _SIMPLE_SHAPES:
        return _SIMPLE_SHAPES[hint]
    elif isinstance(hint, type) and issubclass(hint, Enum):
        kinds = {type(member.value) for member in hint}
        if kinds in ({str}, {int}):
            return "string" if kinds == {str} else "integer"
    elif hint in _CORE_BY_CLASS:
        return "core value"
    elif isinstance(hint, type) and is_dataclass(hint):
        _check_class(hint, outer)
        return "object"
    raise TypeError(f"{where}: this type is not supported in a value class")


def _flatten(args: tuple[Any, ...]) -> list[Any]:
    """Unfold unions that are hidden behind type aliases."""
    flat: list[Any] = []
    for arg in args:
        inner = arg.__value__ if isinstance(arg, typing.TypeAliasType) else arg
        if typing.get_origin(inner) in (typing.Union, types.UnionType):
            flat += _flatten(typing.get_args(inner))
        else:
            flat.append(inner)
    return flat


_SIMPLE_SHAPES: Final[dict[Any, str]] = {
    str: "string",
    Decimal: "string",
    int: "integer",
    bool: "boolean",
    type(None): "null",
}


@cache
def _hints(cls: Hashable) -> dict[str, Any]:
    return typing.get_type_hints(cls)


@cache
def _names(cls: Hashable) -> tuple[str, ...]:
    return tuple(f.name for f in fields(cast("Any", cls)))


def _write_fields(value: Any) -> dict[str, Json]:
    return {name: _encode(getattr(value, name)) for name in _names(type(value))}  # type: ignore[arg-type]


def _read_fields(cls: type[Any], data: dict[str, Json]) -> Any:
    # Fields may be added within one schema version, so unknown ones are ignored.
    hints = _hints(cls)  # type: ignore[arg-type]  # classes are hashable
    return cls(
        **{f.name: _decode(data[f.name], hints[f.name]) for f in fields(cls) if f.name in data}
    )


def _encode(value: Any) -> Json:
    if isinstance(value, Enum):
        return _encode(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    core = _CORE_BY_CLASS.get(type(value))
    if core is not None:
        return {"type": core.tag, **core.to_json(value)}
    if is_dataclass(value):
        return _write_fields(value)
    raise TypeError(f"values of type {type(value).__name__} cannot be written as JSON")


def _decode(data: Json, hint: Any) -> Any:
    if isinstance(hint, typing.TypeAliasType):
        return _decode(data, hint.__value__)
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        return _decode_union(data, typing.get_args(hint))
    if origin is Literal:
        if data not in typing.get_args(hint):
            raise ValueError("value is not one of the allowed choices")
        return data
    if origin is tuple:
        if not isinstance(data, list):
            raise ValueError("expected a list")
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(item, args[0]) for item in data)
        return tuple(_decode(item, arg) for item, arg in zip(data, args, strict=True))
    if hint is Decimal:
        if not isinstance(data, str):
            raise ValueError("decimals must be strings")
        try:
            return Decimal(data)
        except InvalidOperation:
            raise ValueError("not a decimal number") from None
    if hint is type(None):
        if data is not None:
            raise ValueError("expected null")
        return None
    if hint in (str, int, bool):
        if type(data) is not hint:
            raise ValueError(f"expected {hint.__name__}")
        return data
    if isinstance(hint, type) and issubclass(hint, Enum):
        return hint(data)
    if is_dataclass(hint) and isinstance(data, dict):
        core = _CORE_BY_CLASS.get(cast("type[Any]", hint))
        if core is not None:
            if data.get("type") != core.tag:
                raise ValueError("unexpected value type")
            return core.from_json(data)
        return _read_fields(cast("type[Any]", hint), data)
    raise TypeError("unsupported type hint in a value class")


def _decode_union(data: Json, args: tuple[Any, ...]) -> Any:
    if data is None and type(None) in args:
        return None
    if isinstance(data, dict) and isinstance(data.get("type"), str):
        core = _CORE_BY_TAG.get(cast("str", data["type"]))
        if core is not None:
            return core.from_json(data)
    for arg in args:
        if arg is type(None):
            continue
        try:
            return _decode(data, arg)
        except (ValueError, TypeError):
            continue
    raise ValueError("value matches none of the allowed types")


CORE_VALUE_TYPES: Final = (
    _core_type("number", NumberValue),
    _core_type("money", MoneyValue),
    _core_type("percent", PercentValue),
    _core_type("date", DateValue),
    _core_type("duration", DurationValue),
    _core_type("text", TextValue),
    _core_type("reference", ReferenceValue),
    _core_type("identifier", IdentifierValue),
    _core_type("range", RangeValue),
)
_CORE_BY_CLASS: Final[dict[type[Any], ValueType]] = {v.cls: v for v in CORE_VALUE_TYPES}
_CORE_BY_TAG: Final[dict[str, ValueType]] = {v.tag: v for v in CORE_VALUE_TYPES}


@dataclass(frozen=True, slots=True)
class ValueCodec:
    """Writes and reads every value type that a registry knows."""

    by_class: dict[type[Any], ValueType] = field(default_factory=lambda: dict(_CORE_BY_CLASS))
    by_tag: dict[str, ValueType] = field(default_factory=lambda: dict(_CORE_BY_TAG))

    def knows(self, value: object) -> bool:
        """Return whether the value's class is registered."""
        return type(value) in self.by_class

    def encode(self, value: object | None) -> Json:
        """Return the JSON form, with its tag under ``type``."""
        if value is None:
            return None
        kind = self.by_class.get(type(value))
        if kind is None:
            raise TypeError(f"value type {type(value).__name__} is not registered")
        data = kind.to_json(value)
        if "type" in data:
            raise TypeError(f"the JSON of value type {kind.tag!r} must not contain 'type'")
        return {"type": kind.tag, **data}

    def decode(self, data: Json) -> object | None:
        """Rebuild a value from its JSON form."""
        if data is None:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("type"), str):
            raise ValueError("a JSON value needs a 'type'")
        kind = self.by_tag.get(cast("str", data["type"]))
        if kind is None:
            raise ValueError("the JSON has a value type that is not registered")
        return cast("object", kind.from_json({k: v for k, v in data.items() if k != "type"}))


def is_custom_tag(tag: str) -> bool:
    """Return whether a plug-in may use this tag. It must contain a dot."""
    return "." in tag and _TAG.fullmatch(tag) is not None
