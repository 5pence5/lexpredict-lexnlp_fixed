"""Connects the money reader to the core."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from lexnext import (
    Candidate,
    Context,
    Extractor,
    ExtractorSpec,
    Link,
    MoneyValue,
    NumberValue,
    Part,
    PercentValue,
    Registry,
    TextView,
    ValueType,
)

from .analysis import FoundTerm, MoneyAnalysis, MoneyTerm, amounts, analyse
from .dollars import dollar_for
from .encoder import NamedReader, PurposeEncoder
from .expr import (
    Quantity,
    from_dict,
    normal_name,
    quantity_from_dict,
    quantity_to_dict,
    shifted,
    to_dict,
)
from .read import Mention
from .schedule import Payment, PaymentSchedule
from .words import word_set

__all__ = ["MoneyExtractor", "register", "register_with_model"]

_SIMPLE_KINDS = {"money": "money", "percent": "percent", "bps": "percent", "ratio": "ratio"}
_QUANTITIES = frozenset({*_SIMPLE_KINDS.values(), "number.multiple"})
_NOT_MONEY = frozenset({"ownership", "performance", "other"})


class MoneyExtractor:
    """Amounts, percentages, multiples and ratios, and the terms and schedules built from them."""

    spec = ExtractorSpec(
        id="money.en",
        version="1.16.0",
        kinds=word_set(
            "money percent ratio number.multiple payment.term payment.cap payment.floor "
            "payment.schedule measure.term"
        ),
        locales=frozenset({"en"}),
        relations=frozenset({"payment.based_on"}),
    )

    def __init__(self, purposes: NamedReader | None = None) -> None:
        """``purposes`` is a model that says what amounts are for, in place of the built-in one."""
        self.purposes = purposes
        if purposes:
            # Another id, so that every result says which model named its purpose.
            version = f"{self.spec.version}+{purposes.version}"
            self.spec = replace(self.spec, id="money.model", version=version)

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield every quantity, then every term, then every schedule."""
        dollar, basis = dollar_for(context.locale, view.text)
        if context.wanted <= _QUANTITIES:
            yield from map(_quantity, amounts(view.text, dollar=dollar, dollar_basis=basis))
            return
        found = analyse(view.text, dollar=dollar, dollar_basis=basis, purposes=self.purposes)
        for mention in found.mentions:
            yield _quantity(mention)
        yield from _terms(found)
        for schedule in found.schedules:
            yield Candidate(
                kind="payment.schedule",
                start=schedule.start,
                end=schedule.end,
                value=schedule.schedule,
                rule_id="schedule",
                parts=tuple(Part("payment", p.start, p.end) for p in schedule.schedule.payments),
            )


def _quantity(mention: Mention) -> Candidate:
    attributes: dict[str, str | int | bool | None] = {}
    if mention.currency_basis:
        attributes["currency_basis"] = mention.currency_basis
    if mention.quantity is None:
        attributes["blank"] = True
        if mention.currency:
            attributes["currency"] = mention.currency
    issues = _with_doubt(mention.issues, (mention,))
    if issues:
        attributes["issues"] = " ".join(issues)
    if mention.range_end:
        attributes["range_end"] = mention.range_end
    parts: tuple[Part, ...] = ()
    if mention.per:
        attributes["per"] = mention.per
        parts = (Part("rate", mention.start, mention.rate_end),)
    # How often a currency is right depends on where it came from, so confidence is measured apart.
    basis = mention.currency_basis
    rule = basis if basis in {"assumed", "country", "law", "places", "table"} else mention.form
    return Candidate(
        kind=_SIMPLE_KINDS.get(mention.form, "number.multiple"),
        start=mention.start,
        end=mention.end,
        value=_core_value(mention.quantity) if mention.quantity else None,
        alternatives=tuple(_core_value(q) for q in mention.alternatives),
        rule_id="blank" if mention.quantity is None else rule,
        attributes=attributes,
        parts=parts,
    )


def _with_doubt(issues: tuple[str, ...], mentions: Iterable[Mention]) -> tuple[str, ...]:
    """Say when nothing in the document tells which currency an amount is in."""
    guessed = any(m.currency_basis == "assumed" for m in mentions)
    return (*issues, "currency_assumed") if guessed else issues


def _core_value(quantity: Quantity) -> MoneyValue | PercentValue | NumberValue:
    if quantity.form == "money":
        return MoneyValue(quantity.value, quantity.currency)
    if quantity.form in {"percent", "bps"}:
        return PercentValue(quantity.percent)
    return NumberValue(quantity.value)


def _kind(found: FoundTerm) -> str:
    term = found.term
    only_rates = all(m.form != "money" for m in found.mentions)
    if only_rates and term.purpose in _NOT_MONEY and not found.is_paid:
        return "measure.term"
    if found.is_trigger or found.is_note:
        return "payment.term"
    return {"at_most": "payment.cap", "at_least": "payment.floor"}.get(term.bound, "payment.term")


def _terms(found: MoneyAnalysis) -> Iterator[Candidate]:
    defined = {normal_name(name) for name in found.definitions}
    keyed: set[str] = set()
    for item in found.terms:
        term = item.term
        key = normal_name(term.defined_as) if term.defined_as else None
        if key is None or key not in defined or key in keyed:
            key = None
        else:
            keyed.add(key)
        parts = [Part("input", v.start, v.end) for v in term.inputs if v.end > v.start]
        for role, place in (
            ("bound", item.bound_words),
            ("purpose", item.purpose_words),
            ("name", item.name_words),
            ("liable", item.liable),
            ("scope", item.scope),
        ):
            if place:
                parts.append(Part(role, *place))
        names = {normal_name(v.name) for v in term.inputs} & defined - {key}
        yield Candidate(
            kind=_kind(item),
            start=item.start,
            end=item.end,
            value=replace(term, issues=_with_doubt(term.issues, item.mentions)),
            rule_id=type(term.formula).__name__.lower(),
            parts=tuple(parts),
            attributes={
                "bound": term.bound,
                "purpose": term.purpose,
                "is_trigger": item.is_trigger,
                "is_note": item.is_note,
                "purpose_probability_percent": round(100 * item.purpose_probability),
            },
            key=key,
            links=tuple(Link(kind="payment.based_on", key=name) for name in sorted(names)),
        )


# ------------------------------------------------------------------------------------------ JSON


def _term_to_json(term: MoneyTerm) -> dict[str, Any]:
    return {
        "reading": str(term),
        "formula": to_dict(term.formula),
        "bound": term.bound,
        "purpose": term.purpose,
        "defined_as": term.defined_as,
        "issues": list(term.issues),
    }


def _term_from_json(data: dict[str, Any]) -> MoneyTerm:
    return MoneyTerm(
        from_dict(data["formula"]),
        data["bound"],
        data["purpose"],
        data["defined_as"],
        tuple(data["issues"]),
    )


def _schedule_to_json(schedule: PaymentSchedule) -> dict[str, Any]:
    total = schedule.stated_total
    return {
        "payments": [
            {
                "amount": to_dict(p.amount) if p.amount else None,
                "count": p.count,
                "frequency": p.frequency,
                "due": p.due,
                "start": p.start,
                "end": p.end,
            }
            for p in schedule.payments
        ],
        "stated_total": quantity_to_dict(total) if total else None,
        "issues": list(schedule.issues),
    }


def _schedule_from_json(data: dict[str, Any]) -> PaymentSchedule:
    payments = tuple(
        Payment(
            from_dict(p["amount"]) if p["amount"] else None,
            p["count"],
            p["frequency"],
            p["due"],
            p["start"],
            p["end"],
        )
        for p in data["payments"]
    )
    total = quantity_from_dict(data["stated_total"]) if data["stated_total"] else None
    return PaymentSchedule(payments, total, tuple(data["issues"]))


def _shift_term(term: MoneyTerm, by: int) -> MoneyTerm:
    return replace(term, formula=shifted(term.formula, by))


def _shift_schedule(schedule: PaymentSchedule, by: int) -> PaymentSchedule:
    payments = tuple(
        replace(
            p,
            start=p.start + by,
            end=p.end + by,
            amount=shifted(p.amount, by) if p.amount is not None else None,
        )
        for p in schedule.payments
    )
    return replace(schedule, payments=payments)


def register(registry: Registry) -> None:
    """Add the extractor and its value types."""
    _register(registry, MoneyExtractor())


def register_with_model(registry: Registry, folder: str | Path | None = None) -> None:
    """Add the extractor with a purpose model from ``folder``. Use this instead of ``register``.

    Without ``folder`` it looks for ``money-purpose`` in the folder ``LEXNEXT_MODELS`` gives.
    Raises ``ModelUnavailableError`` if there is no model or a package it needs is missing.
    """
    _register(registry, MoneyExtractor(PurposeEncoder(folder)))


def _register(registry: Registry, extractor: Extractor) -> None:
    registry.add(extractor)
    registry.add_value_type(
        ValueType(
            "payment.term_value", MoneyTerm, _term_to_json, _term_from_json, shift=_shift_term
        )
    )
    registry.add_value_type(
        ValueType(
            "payment.schedule_value",
            PaymentSchedule,
            _schedule_to_json,
            _schedule_from_json,
            shift=_shift_schedule,
        )
    )
