# SPDX-License-Identifier: MIT
"""The set in the scoreboard's format: flat spans, one contract per line."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

TYPES = ["date", "duration", "money", "percent", "party", "definition"]


def _money(amount: dict[str, Any]) -> str | None:
    if amount["kind"] == "percent" or (amount.get("value") and not amount.get("currency")):
        return "percent"
    return "money" if amount.get("currency") else None


def flat(data: dict[str, Any], text: str) -> dict[str, Any]:
    spans: list[dict[str, Any]] = []

    def add(kind: str, at: dict[str, Any], value: str | None, *, scored: bool = True) -> None:
        spans.append(
            {
                **at,
                "type": kind,
                **({"value": value} if value else {}),
                **({} if scored else {"ignore": True}),
            }
        )

    for time in data["times"]:
        value = time.get("value")
        if time["kind"] == "duration" and value is not None:
            value = f"{value} {time['unit']}"
        add(time["kind"], time["at"], value, scored=value is not None)
    for amount in data["amounts"]:
        kind, value = _money(amount), amount.get("value")
        if kind is None:  # a formula or a blank, with nothing to say what it is
            add("money", amount["at"], None, scored=False)
            continue
        plain = format(Decimal(value).normalize(), "f") if value else None
        add(
            kind,
            amount["at"],
            f"{amount['currency']} {plain}" if plain and kind == "money" else plain,
            scored=plain is not None,
        )
    for party in data["parties"]:
        for mention in party["mentions"]:
            add("party", mention, party["name"])
    for definition in data["definitions"]:
        add("definition", definition["term"], None)
    return {
        "id": data["id"],
        "language": data["language"],
        "split": data["split"],
        "group": data["group"],
        "jurisdiction": data["jurisdiction"],
        "source": data["page"],
        "licence": data["licence"],
        "labelled_by": data["labelled_by"],
        "sha256": data["sha256"],
        "types": TYPES,
        "text": text,
        "spans": sorted(spans, key=lambda s: (s["start"], s["end"], s["type"])),
    }
