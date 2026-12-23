"""Company numbers and company types."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from lexnext import LazyResource

COMPANIES_HOUSE = "https://find-and-update.company-information.service.gov.uk/company/"


@dataclass(frozen=True, slots=True)
class CompanyType:
    """A legal form that UK law recognises."""

    id: str
    name: str
    jurisdictions: tuple[str, ...]
    legal_basis: str | None
    register: str | None


def _load(name: str) -> Any:
    return json.loads(files(__package__).joinpath("data", name).read_text("utf-8"))


_PREFIXES = LazyResource[dict[str, dict[str, Any]]](lambda: _load("company_prefixes.json"))


def _load_types() -> tuple[re.Pattern[str], dict[str, CompanyType]]:
    known: dict[str, CompanyType] = {}
    for row in _load("company_types.json"):
        kind = CompanyType(
            row["id"], row["name"], tuple(row["jurisdictions"]), row["legal_basis"], row["register"]
        )
        for ending in row["abbreviations"]:
            known.setdefault(_reduce(ending), kind)
    words = "|".join(re.escape(k) for k in sorted(known, key=len, reverse=True))
    return re.compile(rf"(?:^|\s)(?P<ending>{words})$"), known


def _reduce(name: str) -> str:
    return " ".join(re.sub(r"[.()]", "", name).lower().split())


_TYPES = LazyResource(_load_types)


def company_type(name: str) -> CompanyType | None:
    """Return the type that a company's name shows, such as ``plc`` or ``Cyfyngedig``."""
    pattern, known = _TYPES.get()
    match = pattern.search(_reduce(name))
    return known[match["ending"]] if match else None


def describe_company_number(number: str) -> dict[str, str]:
    """Return what the prefix of a full company number says about the entity."""
    prefix = number[:2] if number[:2].isalpha() else ("R0" if number.startswith("R0") else "")
    row = _PREFIXES.get().get(prefix)
    if row is None:
        return {}
    return {"entity": row["entity"], "jurisdiction": row["jurisdiction"]}
