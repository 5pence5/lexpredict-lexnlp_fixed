# SPDX-License-Identifier: MIT
"""The set in the scoreboard's format: flat spans, one contract per line."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from .records import PLAIN_AMOUNT

TYPES = ["date", "duration", "money", "percent", "party", "definition"]


# Broad kinds, so results can be reported by kind even though most exact types occur once.
KINDS = {
    "lease": {
        "lease",
        "lease amendment",
        "grazing licence",
        "tenancy",
        "mooring licence",
        "tenancy conditions",
        "land access licence",
        "facility use",
        "venue hire",
    },
    "loan and security": {
        "loan",
        "loan and mortgage",
        "security",
        "guarantee",
        "promissory note",
        "bond",
        "debt rescheduling",
        "mortgage conditions",
        "indemnity",
    },
    "employment": {
        "employment",
        "executive services",
        "collective agreement",
        "service commitment",
        "secondment agreement",
        "volunteer agreement",
    },
    "software and content": {
        "software licence",
        "software support",
        "website maintenance",
        "hosting",
        "infrastructure services",
        "content licence",
        "licence",
        "software development",
        "data licence",
        "copyright licence terms",
    },
    "services": {
        "services",
        "clinical services",
        "consultancy",
        "consulting",
        "outsourcing",
        "training services",
        "transportation",
        "agency",
        "affiliate",
        "legal services",
        "mediation",
        "maintenance",
        "advertising services",
        "government services",
        "agency arrangement",
        "insurance services",
        "booking terms",
        "membership",
    },
    "supply": {"supply", "supply of goods", "manufacturing", "distribution", "supply terms", "sale of materials"},
    "settlement and regulatory": {
        "settlement",
        "remedial agreement",
        "regulatory agreement",
        "permit",
        "regulatory undertaking",
        "export control undertaking",
        "street works licence",
        "exploration licence",
    },
    "funding": {"funding agreement", "grant", "planning obligation", "fund agreement", "funding memorandum"},
    "cooperation": {
        "data sharing",
        "information sharing",
        "partnership",
        "cost sharing",
        "joint venture",
        "cooperation agreement",
        "intergovernmental agreement",
        "shareholder cooperation",
        "memorandum of understanding",
        "strategic alliance",
        "data access agreement",
    },
    "investment": {"investment", "share sale"},
    "marketing and sponsorship": {"sponsorship", "marketing", "endorsement", "promotion"},
    "contract parts": {
        "payment schedule",
        "service levels",
        "contract terms",
        "contract variation form",
        "service level",
        "amendment",
    },
    "construction": {"construction", "collateral warranty"},
    "intellectual property": {
        "intellectual property",
        "IP assignment",
        "research collaboration",
        "publishing",
        "confidentiality",
        "material transfer agreement",
    },
}


def broad_kind(exact: str) -> str:
    return next((broad for broad, types in KINDS.items() if exact in types), "other")


def _money(amount: dict[str, Any]) -> str | None:
    if amount["kind"] == "percent" or (amount.get("value") is not None and not amount.get("currency")):
        return "percent"
    return "money" if amount.get("currency") else None


def _plain(value: str | int | float) -> str:
    """Remove trailing fractional zeros without rounding to the active decimal context."""
    # Decimal(float) would also expose the binary approximation of a JSON number.
    raw = str(value)
    # Guard direct calls to flat() too. Fixed-point output expands an exponent in full.
    if not PLAIN_AMOUNT.fullmatch(raw):
        raise ValueError(f"amount value {value!r} is not a plain number")
    digits = format(Decimal(raw), "f")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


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
        plain = _plain(value) if value is not None else None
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
        "contract_kind": broad_kind(data["type"]),
        "contract_type": data["type"],
        "source": data["page"],
        "licence": data["licence"],
        "labelled_by": data["labelled_by"],
        "sha256": data["sha256"],
        "types": TYPES,
        "text": text,
        "spans": sorted(spans, key=lambda s: (s["start"], s["end"], s["type"])),
    }
