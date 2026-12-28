# ruff: noqa: RUF001, RUF002 - contracts use curly quotes and long dashes, so the word lists do too
"""Formulas as data: build them, read them back from JSON, and work out what they come to.

``the greater of $1,000,000 and 10% of EBITDA`` becomes::

    Max((Const(USD 1000000), Mul((Const(10%), Var("EBITDA")))))

and ``evaluate(formula, {"EBITDA": money(25_000_000, "USD")})`` gives USD 2,500,000. Arithmetic is
exact and checks units:
adding dollars to euros raises instead of producing a number.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal, DecimalException, localcontext
from functools import reduce
from typing import Any

__all__ = [
    "Add",
    "Avg",
    "Bracket",
    "Const",
    "CurrencyMismatchError",
    "Div",
    "Expr",
    "FormulaError",
    "Max",
    "Min",
    "MissingInputError",
    "Mul",
    "Quantity",
    "Sub",
    "Tiered",
    "UnitMismatchError",
    "Var",
    "evaluate",
    "from_dict",
    "money",
    "percent",
    "to_dict",
    "to_text",
    "variables",
]

CONTEXT = Context(prec=60)
_EIGHTH = Decimal("1e-8")
_MOST_DIGITS = 50
_PER_YEAR = {
    "year": Decimal(1),
    "half-year": Decimal(2),
    "quarter": Decimal(4),
    "month": Decimal(12),
    "week": Decimal(52),
    "day": Decimal(365),
}
_RATE_FORMS = frozenset({"percent", "bps"})


class FormulaError(ValueError):
    """A formula could not be worked out."""


class UnitMismatchError(FormulaError):
    """The parts of a formula are measured in things that cannot be combined."""


class CurrencyMismatchError(UnitMismatchError):
    """Two currencies met and no exchange rate was supplied."""


class MissingInputError(FormulaError):
    """Inputs the formula needs were not supplied. ``names`` lists them."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        super().__init__(f"{len(names)} input(s) missing: see the names attribute")


@dataclass(frozen=True, slots=True)
class Quantity:
    """An exact number with its unit.

    ``value`` is always the plain multiplier: 5% and 500 basis points both hold ``0.05``. ``form``
    remembers how it was
    written. ``per`` is the unit in the denominator ("year", "share"); ``counts`` is what a plain
    number counts.
    """

    value: Decimal
    currency: str | None = None
    per: str | None = None
    form: str = "number"  # money | percent | bps | multiple | ratio | number
    counts: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.value, Decimal):
            raise TypeError("Quantity.value must be a Decimal")
        if not self.value.is_finite():
            raise ValueError("Quantity.value must be finite")

    @property
    def percent(self) -> Decimal:
        """Return the value in percent: 5 for 5%."""
        return self.value.scaleb(2, CONTEXT)

    def __str__(self) -> str:
        if self.form in _RATE_FORMS:
            shown = f"{_plain(_rounded(self.percent))}%"
        elif self.form == "ratio":
            shown = f"{_plain(self.value)} to 1"
        elif self.form == "multiple":
            shown = f"{_plain(self.value)}x"
        else:
            shown = _amount(self.value)
        shown = f"{self.currency} {shown}" if self.currency else shown
        return f"{shown} per {self.per}" if self.per else shown


def _amount(value: Decimal) -> str:
    """Write money as people do: whole, or with at least two decimals."""
    whole, _, tail = f"{value:,f}".partition(".")
    if len(tail) != 2:
        tail = tail.rstrip("0")
        tail = tail.ljust(2, "0") if tail else ""
    return f"{whole}.{tail}" if tail else whole


def _rounded(value: Decimal) -> Decimal:
    """Drop digits past the eighth decimal, unless the number is too long to have any."""
    return value if value.adjusted() > _MOST_DIGITS else value.quantize(_EIGHTH, context=CONTEXT)


def _plain(value: Decimal) -> str:
    text = f"{value:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _decimal(value: Decimal | int | str) -> Decimal:
    if isinstance(value, bool | float):
        raise TypeError("use Decimal, int or str: floats are not exact")
    return Decimal(value)


def money(amount: Decimal | int | str, currency: str, per: str | None = None) -> Quantity:
    """Return shorthand for a money input."""
    return Quantity(_decimal(amount), currency, per, "money")


def percent(value: Decimal | int | str, per: str | None = None) -> Quantity:
    """Return shorthand for a percentage input: ``percent("5.3")`` is 5.3%."""
    return Quantity(_decimal(value).scaleb(-2, CONTEXT), None, per, "percent")


@dataclass(frozen=True, slots=True)
class Const:
    """A number stated in the text."""

    quantity: Quantity


@dataclass(frozen=True, slots=True)
class Var:
    """Something the text names but does not give a number for.

    ``name`` is the short name used to look the input up and ``text`` the full wording, with
    ``start``/``end`` pointing at it.

    ``hint`` is one of:

    - "rate": a yearly reference or legal rate, such as LIBOR. Supply it with :func:`percent`.
    - "percentage": another percentage, such as the rise in an index. Same rule.
    - "blank": a redacted or unfilled figure. ``unit`` then holds "%" or the currency.
    - "anaphor": wording such as "such amount" that points elsewhere.

    ``counts`` is set when the input counts things, such as days. ``period`` is set for names such
    as "monthly Charges", which mean the amount for one month.
    """

    name: str
    text: str = ""
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)
    hint: str | None = None
    counts: str | None = None
    unit: str | None = None
    period: str | None = None


@dataclass(frozen=True, slots=True)
class Add:
    """A sum."""

    items: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class Sub:
    """``left`` less ``right``."""

    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class Mul:
    """A product."""

    items: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class Div:
    """``left`` divided by ``right``."""

    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class Max:
    """The greatest of its items."""

    items: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class Min:
    """The least of its items."""

    items: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class Avg:
    """The mean of its items."""

    items: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class Bracket:
    """``rate`` applies to the base from ``above`` to ``up_to``. ``None`` means no upper limit."""

    rate: Expr
    above: Quantity
    up_to: Quantity | None


@dataclass(frozen=True, slots=True)
class Tiered:
    """Different rates for different slices of a base.

    With ``marginal`` each rate applies only to its own slice. Otherwise the slice the base lands
    in sets the rate for
    the whole base.
    """

    base: Expr
    brackets: tuple[Bracket, ...]
    marginal: bool = True


type Expr = Const | Var | Add | Sub | Mul | Div | Max | Min | Avg | Tiered
type Input = Quantity | Decimal | int | str
type Fx = Callable[[Quantity, str], Decimal]

_LISTS: dict[str, type[Add | Mul | Max | Min | Avg]] = {
    "add": Add,
    "mul": Mul,
    "max": Max,
    "min": Min,
    "avg": Avg,
}
_PAIRS: dict[str, type[Sub | Div]] = {"sub": Sub, "div": Div}


def children(expr: Expr) -> tuple[Expr, ...]:
    """Return the direct parts of a formula."""
    match expr:
        case Add(items) | Mul(items) | Max(items) | Min(items) | Avg(items):
            return items
        case Sub(left, right) | Div(left, right):
            return (left, right)
        case Tiered(base, brackets):
            return (base, *(b.rate for b in brackets))
        case _:
            return ()


def walk(expr: Expr) -> Iterator[Expr]:
    """Return every node, outermost first."""
    yield expr
    for child in children(expr):
        yield from walk(child)


def swap(expr: Expr, old: Expr, new: Expr) -> Expr:
    """Return the formula with every ``old`` part replaced by ``new``."""
    return _rewrite(expr, lambda part: new if part == old else None)


def shifted(expr: Expr, by: int) -> Expr:
    """Add a source offset to each variable, even where a name occurs twice."""

    def move(part: Expr) -> Expr | None:
        if isinstance(part, Var) and part.start < part.end:
            return replace(part, start=part.start + by, end=part.end + by)
        return None

    return _rewrite(expr, move)


def _rewrite(expr: Expr, change: Callable[[Expr], Expr | None]) -> Expr:
    if (replacement := change(expr)) is not None:
        return replacement
    match expr:
        case Add(items) | Mul(items) | Max(items) | Min(items) | Avg(items):
            return type(expr)(tuple(_rewrite(i, change) for i in items))
        case Sub(left, right) | Div(left, right):
            return type(expr)(_rewrite(left, change), _rewrite(right, change))
        case Tiered(base, brackets):
            rates = tuple(replace(b, rate=_rewrite(b.rate, change)) for b in brackets)
            return replace(expr, base=_rewrite(base, change), brackets=rates)
        case _:
            return expr


def variables(expr: Expr) -> tuple[Var, ...]:
    """Return the inputs a formula needs, in reading order and without repeats."""
    return tuple(dict.fromkeys(node for node in walk(expr) if isinstance(node, Var)))


# ------------------------------------------------------------------------------------------------
# --------- evaluation

_ARTICLES = re.compile(r"^(?:the|a|an|any|all|such|its|their|your|our|his|her)\s+", re.IGNORECASE)


def normal_name(name: str) -> str:
    """Return the form names are compared in: no case, no leading article, no punctuation."""
    return " ".join(re.findall(r"\w+", _ARTICLES.sub("", name.strip()).casefold()))


def _by_name[T](table: Mapping[str, T]) -> dict[str, T]:
    out: dict[str, T] = {}
    for name, value in table.items():
        key = normal_name(name)
        if not key:
            raise ValueError("an input name needs at least one letter or digit")
        if key in out and out[key] != value:
            raise ValueError("two inputs have the same name once case and articles are ignored")
        out[key] = value
    return out


def evaluate(
    expr: Expr,
    inputs: Mapping[str, Input] | None = None,
    *,
    fx: Fx | None = None,
    definitions: Mapping[str, Expr] | None = None,
) -> Quantity:
    """Work out a formula.

    ``inputs`` maps names to values. A plain number takes on whatever unit of money the formula
    needs. Rates are the exception: 5 could mean 5% or 500%, so they must be given with
    :func:`percent`. ``definitions`` holds amounts the document itself defines, and is used for
    names missing from ``inputs``. ``fx(quantity, currency)`` returns how many units of
    ``currency`` one unit of the quantity's currency buys.

    Rates quoted over different periods are compared by simple scaling (1.5% per month is 18% per
    year), without compounding. A reference rate given without a period is taken as yearly.
    """
    known = _by_name({k: _as_quantity(v) for k, v in (inputs or {}).items()})
    defined = _by_name(definitions or {})
    missing = _missing(expr, known, defined, (), set())
    if missing:
        raise MissingInputError(tuple(dict.fromkeys(missing)))
    try:
        with localcontext(CONTEXT):
            return _Evaluator(known, defined, fx).run(expr)
    except DecimalException as error:
        raise FormulaError("the numbers are too large or too small to work with") from error


def _as_quantity(value: Input) -> Quantity:
    return value if isinstance(value, Quantity) else Quantity(_decimal(value))


def _lookup[T](var: Var, table: Mapping[str, T]) -> T | None:
    for key in (normal_name(var.name), normal_name(var.text)):
        if key and key in table:
            return table[key]
    return None


def _missing(
    expr: Expr,
    known: Mapping[str, Quantity],
    defined: Mapping[str, Expr],
    active: tuple[str, ...],
    checked: set[str],
) -> list[str]:
    out: list[str] = []
    for var in variables(expr):
        key = normal_name(var.name)
        if _lookup(var, known) is not None or (key in checked and key not in active):
            continue
        inner = _lookup(var, defined)
        if inner is None:
            out.append(var.name)
        elif key in active:
            raise FormulaError("a definition refers back to itself")
        else:
            out.extend(_missing(inner, known, defined, (*active, key), checked))
            checked.add(key)
    return out


class _Evaluator:
    def __init__(
        self, known: Mapping[str, Quantity], defined: Mapping[str, Expr], fx: Fx | None
    ) -> None:
        self.known, self.defined, self.fx = known, defined, fx
        self.worked_out: dict[str, Quantity] = {}

    def run(self, expr: Expr) -> Quantity:
        match expr:
            case Const(quantity):
                return quantity
            case Var():
                return self._var(expr)
            case Add(items):
                return self._total([self.run(i) for i in items])
            case Sub(left, right):
                return self.add(self.run(left), _scale(self.run(right), Decimal(-1)))
            case Mul(items):
                return reduce(_multiply, map(self.run, items))
            case Div(left, right):
                return self._divide(self.run(left), self.run(right))
            case Max(items):
                return reduce(lambda a, b: self._pick(a, b, largest=True), map(self.run, items))
            case Min(items):
                return reduce(lambda a, b: self._pick(a, b, largest=False), map(self.run, items))
            case Avg(items):
                total = reduce(self.add, map(self.run, items))
                return replace(total, value=total.value / len(items))
            case Tiered():
                return self._tiered(expr)

    def _var(self, var: Var) -> Quantity:
        found = _lookup(var, self.known)
        if found is None:
            inner = _lookup(var, self.defined)
            if inner is None:
                raise MissingInputError((var.name,))
            key = normal_name(var.name)
            if key not in self.worked_out:
                self.worked_out[key] = self.run(inner)
            found = self.worked_out[key]
        if var.hint in {"rate", "percentage"} or var.unit == "%":
            if found.currency or found.form not in {*_RATE_FORMS, "money"}:
                raise UnitMismatchError("give rates with percent(), so that 5 cannot mean 500%")
            if var.hint == "rate" and not found.per:
                found = replace(found, per="year")
        elif var.unit and found.form == "number":
            found = replace(found, currency=var.unit, form="money")
        if var.period and found.per:
            found = _over(found, var.period, None)
        if var.counts and not found.currency:
            if found.counts and found.counts != var.counts:
                found = _over(replace(found, per=var.counts), found.counts, None)
            found = replace(found, counts=var.counts)
        return found

    def _total(self, items: list[Quantity]) -> Quantity:
        """Add up. In "cost plus 10% plus 5%" both percentages are of the cost."""
        total, pending = items[0], Decimal(0)
        for item in items[1:]:
            if item.form in _RATE_FORMS and total.form not in _RATE_FORMS:
                pending += item.value
                continue
            total = self.add(_scale(total, 1 + pending), item)
            pending = Decimal(0)
        return _scale(total, 1 + pending) if pending else total

    def align(self, a: Quantity, b: Quantity) -> tuple[Quantity, Quantity]:
        """Bring two quantities to one unit, or refuse."""
        if a.currency != b.currency:
            if a.currency and b.currency:
                if self.fx is None:
                    raise CurrencyMismatchError(
                        f"{a.currency} and {b.currency} need an exchange rate"
                    )
                b = replace(b, value=b.value * self.fx(b, a.currency), currency=a.currency)
            elif a.currency and (b.form == "number" or not b.value):
                b = replace(b, currency=a.currency, form="money")
            elif b.currency and (a.form == "number" or not a.value):
                a = replace(a, currency=b.currency, form="money")
            else:
                raise UnitMismatchError(
                    "an amount of money cannot be compared with a bare percentage or multiple"
                )
        if a.per != b.per:
            if a.per and b.per:
                if a.per not in _PER_YEAR or b.per not in _PER_YEAR:
                    raise UnitMismatchError(f"per {a.per} and per {b.per} cannot be combined")
                b = replace(b, value=b.value * _PER_YEAR[b.per] / _PER_YEAR[a.per], per=a.per)
            elif (a.form == b.form == "money") and a.value and b.value:
                raise UnitMismatchError(
                    f"an amount per {a.per or b.per} cannot be compared with a single amount"
                )
            elif a.per:
                b = replace(b, per=a.per)
            else:
                a = replace(a, per=b.per)
        return a, b

    def add(self, a: Quantity, b: Quantity) -> Quantity:
        # "cost plus 10%" is 110% of cost, while "LIBOR plus 2%" adds two points.
        if b.form in _RATE_FORMS and a.form not in _RATE_FORMS:
            return _scale(a, 1 + b.value)
        a, b = self.align(a, b)
        return replace(a, value=a.value + b.value)

    def _pick(self, a: Quantity, b: Quantity, *, largest: bool) -> Quantity:
        a, b = self.align(a, b)
        return a if (a.value >= b.value) == largest else b

    def _divide(self, a: Quantity, b: Quantity) -> Quantity:
        if not b.value:
            raise FormulaError("division by zero")
        if a.currency and b.currency:
            a, b = self.align(a, b)
            return Quantity(a.value / b.value)
        if b.currency:
            raise UnitMismatchError("cannot divide a plain number by money")
        return replace(a, value=a.value / b.value)

    def _tiered(self, expr: Tiered) -> Quantity:
        base = self.run(expr.base)
        last = expr.brackets[-1].up_to if expr.brackets else None
        if base.value < 0 or (last is not None and self.align(base, last)[0].value > last.value):
            raise FormulaError("the tiers do not say what happens for this value")
        total: Quantity | None = None
        for bracket in expr.brackets:
            base_, above = self.align(base, bracket.above)
            top = base_
            if bracket.up_to is not None:
                base_, limit = self.align(base_, bracket.up_to)
                top = limit if limit.value < base_.value else base_
                inside = above.value < base_.value <= limit.value
            else:
                inside = above.value < base_.value
            if expr.marginal:
                part = replace(base_, value=max(top.value - above.value, Decimal(0)))
            else:
                part = replace(base_, value=base_.value if inside else Decimal(0))
            amount = _multiply(self.run(bracket.rate), part)
            total = amount if total is None else self.add(total, amount)
        if total is None:
            raise FormulaError("a tiered rate needs at least one bracket")
        return total


def _over(q: Quantity, period: str, per: str | None) -> Quantity:
    """Turn a rate per one period into a rate per another, by simple scaling."""
    if q.per == period:
        return replace(q, per=per)
    if q.per not in _PER_YEAR or period not in _PER_YEAR:
        raise UnitMismatchError(f"per {q.per} cannot be turned into per {period}")
    return replace(q, value=q.value * _PER_YEAR[q.per] / _PER_YEAR[period], per=per)


def _scale(q: Quantity, factor: Decimal) -> Quantity:
    return replace(q, value=q.value * factor)


def _multiply(a: Quantity, b: Quantity) -> Quantity:
    if a.currency and b.currency:
        raise UnitMismatchError("cannot multiply money by money")
    per: str | None
    for rate, count in ((a, b), (b, a)):
        if rate.per and count.counts and rate.per != count.counts:
            if rate.per in _PER_YEAR and count.counts in _PER_YEAR:
                return _multiply(_over(rate, count.counts, count.counts), count)
            if rate.per not in _PER_YEAR and count.counts not in _PER_YEAR:
                raise UnitMismatchError(f"per {rate.per} does not go with a number of others")
    counts = a.counts or b.counts
    if a.per and a.per == b.counts:
        per, counts = b.per, a.counts
    elif b.per and b.per == a.counts:
        per, counts = a.per, b.counts
    elif a.per and b.per:
        raise UnitMismatchError(f"per {a.per} and per {b.per} cannot be multiplied")
    else:
        per = a.per or b.per
    return Quantity(a.value * b.value, a.currency or b.currency, per, _product_form(a, b), counts)


def _product_form(a: Quantity, b: Quantity) -> str:
    """Three times 2% is still a rate, but 2% of a plain number is a plain number."""
    if a.currency or b.currency:
        return "money"
    for rate, other in ((a, b), (b, a)):
        if rate.form in _RATE_FORMS and (other.form == "multiple" or other.counts):
            return rate.form
    return b.form if a.form in _RATE_FORMS or a.form == "multiple" else a.form


# ------------------------------------------------------------------------------------------------
# ------ JSON and text


def quantity_to_dict(q: Quantity) -> dict[str, Any]:
    """Plain JSON form. Decimals are strings that keep their digits."""
    data: dict[str, Any] = {"value": str(q.value), "form": q.form}
    data.update({k: v for k in ("currency", "per", "counts") if (v := getattr(q, k)) is not None})
    return data


def quantity_from_dict(data: Mapping[str, Any]) -> Quantity:
    """Return inverse of :func:`quantity_to_dict`."""
    return Quantity(
        Decimal(data["value"]),
        data.get("currency"),
        data.get("per"),
        data.get("form", "number"),
        data.get("counts"),
    )


def to_dict(expr: Expr) -> dict[str, Any]:
    """Return a JSON-ready copy of a formula."""
    match expr:
        case Const(quantity):
            return {"op": "const", **quantity_to_dict(quantity)}
        case Var():
            data: dict[str, Any] = {"op": "var", "name": expr.name, "text": expr.text}
            data.update({"start": expr.start, "end": expr.end})
            data.update(
                {
                    k: v
                    for k in ("hint", "counts", "unit", "period")
                    if (v := getattr(expr, k)) is not None
                }
            )
            return data
        case Tiered(base, brackets, marginal):
            rows = [
                {
                    "rate": to_dict(b.rate),
                    "above": quantity_to_dict(b.above),
                    "up_to": quantity_to_dict(b.up_to) if b.up_to else None,
                }
                for b in brackets
            ]
            return {"op": "tiered", "base": to_dict(base), "marginal": marginal, "brackets": rows}
        case _:
            return {
                "op": type(expr).__name__.lower(),
                "items": [to_dict(c) for c in children(expr)],
            }


def from_dict(data: Mapping[str, Any]) -> Expr:
    """Return inverse of :func:`to_dict`."""
    op = data["op"]
    if op == "const":
        return Const(quantity_from_dict(data))
    if op == "var":
        return Var(
            data["name"],
            data.get("text", ""),
            data.get("start", 0),
            data.get("end", 0),
            data.get("hint"),
            data.get("counts"),
            data.get("unit"),
            data.get("period"),
        )
    if op == "tiered":
        brackets = tuple(
            Bracket(
                from_dict(b["rate"]),
                quantity_from_dict(b["above"]),
                quantity_from_dict(b["up_to"]) if b["up_to"] else None,
            )
            for b in data["brackets"]
        )
        return Tiered(from_dict(data["base"]), brackets, data["marginal"])
    items = tuple(from_dict(i) for i in data["items"])
    if op in _PAIRS:
        left, right = items
        return _PAIRS[op](left, right)
    if op in _LISTS:
        return _LISTS[op](items)
    raise ValueError("unknown formula operation")


def to_text(expr: Expr) -> str:
    """Return a compact reading of a formula: ``max(USD 1,000,000, 10% × [EBITDA])``."""
    match expr:
        case Const(quantity):
            return str(quantity)
        case Var(name):
            return f"[{name}]"
        case Add(items):
            return " + ".join(map(to_text, items))
        case Sub(left, right):
            return f"{to_text(left)} − {_wrapped(right)}"
        case Mul(items):
            return " × ".join(map(_wrapped, items))
        case Div(left, right):
            under = f"({to_text(right)})" if isinstance(right, Mul) else _wrapped(right)
            return f"{_wrapped(left)} ÷ {under}"
        case Max(items) | Min(items) | Avg(items):
            return f"{type(expr).__name__.lower()}({', '.join(map(to_text, items))})"
        case Tiered(base, brackets, marginal):
            rows = [
                f"{to_text(b.rate)} above {b.above}" + (f" up to {b.up_to}" if b.up_to else "")
                for b in brackets
            ]
            how = "slice by slice" if marginal else "on the whole"
            return f"tiered({to_text(base)}, {how}: {'; '.join(rows)})"


def _wrapped(expr: Expr) -> str:
    return f"({to_text(expr)})" if isinstance(expr, Add | Sub | Div) else to_text(expr)
