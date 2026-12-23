"""Fields a caller defines, and the check that each value is really in its quote."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Final, Literal

from lexnext.ai.stated import (
    readings_date,
    readings_duration,
    readings_money,
    readings_number,
    readings_percent,
)
from lexnext.core.model import is_kind
from lexnext.core.values import (
    DURATION_UNITS,
    DateValue,
    DurationValue,
    MoneyValue,
    NumberValue,
    PercentValue,
)

type FieldType = Literal[
    "text", "number", "money", "percent", "date", "duration", "yes_no", "choice"
]
type FieldValue = str | bool | NumberValue | MoneyValue | PercentValue | DateValue | DurationValue

_TYPES: Final = ("text", "number", "money", "percent", "date", "duration", "yes_no", "choice")
_NAME: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")


@dataclass(frozen=True, slots=True)
class Field:
    """One thing to find in a document.

    ``number``, ``money``, ``percent``, ``date`` and ``duration`` values are
    accepted only when the quote itself states them, checked by code. ``text``
    values are copied from the quote. ``yes_no`` and ``choice`` need judgement,
    so only the quote behind them can be checked by code.
    """

    name: str
    """Such as ``liability_cap``."""
    description: str
    """What to look for, in plain words. This is the instruction the model gets."""
    type: FieldType = "text"
    choices: tuple[str, ...] = ()
    many: bool = False
    """Whether several different values may be right, such as a list of parties."""
    kind: str | None = None
    """The kind it gets as a core extraction. ``answer.<name>`` when not given."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "choices", tuple(self.choices))
        if not _NAME.fullmatch(self.name):
            raise ValueError("a field name is lower case letters, digits and underscores")
        if not self.description.strip():
            raise ValueError("a field needs a description")
        if self.type not in _TYPES:
            raise ValueError(f"a field type is one of {', '.join(_TYPES)}")
        if (self.type == "choice") != bool(self.choices):
            raise ValueError("choices belong to fields of type 'choice', which need them")
        if len(set(self.choices)) != len(self.choices) or not all(c.strip() for c in self.choices):
            raise ValueError("choices must differ and not be blank")
        if self.kind is not None and not is_kind(self.kind):
            raise ValueError("a kind is a lower case dotted name")

    @property
    def result_kind(self) -> str:
        """The kind of the core extraction."""
        return self.kind or f"answer.{self.name}"


_HINTS: Final[Mapping[str, str]] = {
    "text": "copy the words exactly from the quote",
    "number": 'digits only, such as "1500000" or "2.5"',
    "money": 'amount as digits, such as "1500000"; currency as a three-letter code, or null',
    "percent": 'digits only: five and a half percent is "5.5"',
    "date": 'as "YYYY-MM-DD", or "YYYY-MM" when no day is given',
    "duration": "count as digits, with the unit the text uses; do not convert units",
    "yes_no": "true or false",
}


def describe(field: Field, hide: Any = str) -> str:
    """Return the line about a field in the instructions."""
    hint = "one of the listed choices" if field.type == "choice" else _HINTS[field.type]
    several = "list every one" if field.many else "at most one"
    return f"- {field.name}: {hide(field.description)} ({several}; value: {hint})"


# A small model can get stuck and repeat one character for as long as it is allowed to.
# A pattern keeps it to figures. It may still give an empty text, which is then refused.
_FIGURE_TEXT: Final = {"type": "string", "pattern": r"^(-?[0-9][0-9,]{0,24}(\.[0-9]{1,12})?)?$"}
_DATE_TEXT: Final = {"type": "string", "pattern": r"^([0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?)?$"}


def value_schema(field: Field) -> dict[str, Any]:
    """Return the JSON Schema of one value."""
    match field.type:
        case "yes_no":
            return {"type": "boolean"}
        case "choice":
            return {"type": "string", "enum": list(field.choices)}
        case "money":
            return _object({"amount": _FIGURE_TEXT, "currency": {"type": ["string", "null"]}})
        case "duration":
            return _object(
                {
                    "count": _FIGURE_TEXT,
                    "unit": {"type": "string", "enum": list(DURATION_UNITS)},
                    "business_days": {"type": "boolean"},
                }
            )
        case "number" | "percent":
            return dict(_FIGURE_TEXT)
        case "date":
            return dict(_DATE_TEXT)
        case _:
            return {"type": "string"}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_PLAIN: Final = re.compile(r"-?\d{1,40}(?:\.\d{1,20})?")
_GROUPED: Final = re.compile(r"-?\d{1,3}(?:,\d{3}){1,13}(?:\.\d{1,20})?")
_DATE: Final = re.compile(r"(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")


def _decimal(raw: object) -> Decimal:
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        raise ValueError("not a number")
    text = str(raw).strip()
    if _GROUPED.fullmatch(text):
        text = text.replace(",", "")
    if not _PLAIN.fullmatch(text):
        raise ValueError("not a plain number")
    try:
        return Decimal(text)
    except InvalidOperation:
        raise ValueError("not a number") from None


def parse_value(field: Field, raw: object) -> FieldValue:
    """Turn the model's JSON into a value, or raise ``ValueError``."""
    match field.type:
        case "yes_no":
            if not isinstance(raw, bool):
                raise ValueError("not true or false")
            return raw
        case "choice":
            if raw not in field.choices:
                raise ValueError("not one of the choices")
            return str(raw)
        case "money":
            data = _mapping(raw)
            code = data.get("currency")
            if code is not None and not isinstance(code, str):
                raise ValueError("not a currency code")
            code = code.strip().upper() if code else None
            return MoneyValue(_decimal(data.get("amount")), code or None)
        case "duration":
            data = _mapping(raw)
            return DurationValue(
                _decimal(data.get("count")),
                str(data.get("unit")),
                data.get("business_days") is True,
            )
        case "number":
            return NumberValue(_decimal(raw))
        case "percent":
            text = raw.strip().removesuffix("%").strip() if isinstance(raw, str) else raw
            return PercentValue(_decimal(text))
        case "date":
            match = _DATE.fullmatch(raw.strip()) if isinstance(raw, str) else None
            if match is None:
                raise ValueError("not a date")
            return DateValue(*(int(part) if part else None for part in match.groups()))
        case _:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("no text")
            return raw.strip()


def _mapping(raw: object) -> Mapping[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("not an object")
    return raw


@dataclass(frozen=True, slots=True)
class Checked:
    """A value the quote states, with the other ways the same words can be read."""

    value: FieldValue
    alternatives: tuple[FieldValue, ...] = ()


def check_stated(value: FieldValue, quote: str, surroundings: str) -> Checked | None:
    """Return the value if the quote states it, else ``None``.

    ``surroundings`` is the quote with a little more of the source around it.
    The value must hold there too, which catches a quote that stops in the
    middle: "USD 5" taken from "USD 5 million".
    """

    def holds(candidate: object, read: Any) -> bool:
        return candidate in read(quote) and candidate in read(surroundings)

    match value:
        case NumberValue():
            return Checked(value) if holds(value.amount, readings_number) else None
        case PercentValue():
            return Checked(value) if holds(value, readings_percent) else None
        case DurationValue():
            return Checked(value) if holds(value, readings_duration) else None
        case DateValue():
            if not holds(value, readings_date):
                return None
            return Checked(value, _other_order(value, quote))
        case MoneyValue():
            if holds(value, readings_money):
                open_value = MoneyValue(value.amount, None)
                if value.currency is not None and open_value in readings_money(quote):
                    # A bare "$" does not say whose dollar it is, so neither do we.
                    return Checked(open_value, (value,))
                return Checked(value)
            return None
        case _:
            raise TypeError("only exact values can be checked against a quote")


def _other_order(value: DateValue, quote: str) -> tuple[DateValue, ...]:
    """Return the other reading of a date such as 01/03/2024."""
    if value.month is None or value.day is None or value.day > 12 or value.day == value.month:
        return ()
    other = DateValue(value.year, value.day, value.month)
    return (other,) if other in readings_date(quote) else ()


def check_fields(fields: Sequence[Field]) -> tuple[Field, ...]:
    """Check a list of fields as a whole."""
    result = tuple(fields)
    if not result:
        raise ValueError("give at least one field")
    if len({f.name for f in result}) != len(result):
        raise ValueError("field names must differ")
    return result
