# SPDX-License-Identifier: MIT
"""Optional links from parties to public company registers.

Nothing here runs unless you call it: extraction never uses the network. A
lookup sends the company's name, and nothing else from the contract, to the
register. Individuals are never looked up.

    from lexnext.extractors.parties import extract_parties
    from lexnext.extractors.parties.registers import Gleif, link_party

    for party in extract_parties(text).parties:
        link = link_party(party, [Gleif()])
        if link.match:
            print(party.name, link.match.record.id, link.match.reasons)
"""

from __future__ import annotations

import base64
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Final, Literal, Protocol

from .legal_forms import FORM_RE, strip_form
from .records import Party

type Fetch = Callable[[str, Mapping[str, str]], Any]
"""Gets a JSON document from an address, given request headers."""


@dataclass(frozen=True, slots=True)
class RegisterRecord:
    """One company as a register describes it."""

    register: str
    id: str
    name: str
    other_names: tuple[str, ...] = ()
    jurisdiction: str | None = None
    registration_number: str | None = None
    status: str | None = None
    address: str | None = None
    url: str | None = None


@dataclass(frozen=True, slots=True)
class RegisterMatch:
    """A register entry with the reasons for and against it."""

    record: RegisterRecord
    points: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RegisterLink:
    """The outcome of a lookup. ``match`` is set only when one entry clearly fits."""

    status: Literal["linked", "ambiguous", "not_found", "not_looked_up"]
    match: RegisterMatch | None = None
    candidates: tuple[RegisterMatch, ...] = ()


class Register(Protocol):
    """A public register that can be searched by company name."""

    name: str

    def search(self, party: Party) -> list[RegisterRecord]:
        """Return entries that could be the party."""


def fetch_json(url: str, headers: Mapping[str, str]) -> Any:
    """Get a JSON document over HTTPS."""
    if not url.startswith("https://"):
        raise ValueError("registers are only read over https")
    request = urllib.request.Request(url, headers=dict(headers))  # noqa: S310 - checked above
    with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
        return json.load(response)


class Gleif:
    """The global register of Legal Entity Identifiers. Free, no key, data under CC0."""

    name: Final = "gleif"

    def __init__(self, fetch: Fetch = fetch_json) -> None:
        self._fetch = fetch

    def search(self, party: Party) -> list[RegisterRecord]:
        """Search current, former and trading names."""
        if not party.name:
            return []
        query = urllib.parse.urlencode(
            {"filter[entity.names]": strip_form(party.name), "page[size]": 50}
        )
        data = self._fetch(
            f"https://api.gleif.org/api/v1/lei-records?{query}",
            {"Accept": "application/vnd.api+json"},
        )
        return [self._record(item) for item in data.get("data", [])]

    def _record(self, item: Mapping[str, Any]) -> RegisterRecord:
        entity = item["attributes"]["entity"]
        place = entity.get("legalAddress") or {}
        office = entity.get("headquartersAddress") or {}
        lines = [
            part
            for a in (office, place)
            for part in (*(a.get("addressLines") or ()), a.get("city"), a.get("postalCode"))
            if part
        ]
        return RegisterRecord(
            register=self.name,
            id=item["id"],
            name=entity["legalName"]["name"],
            other_names=tuple(n["name"] for n in entity.get("otherNames") or () if n.get("name")),
            jurisdiction=entity.get("jurisdiction"),
            registration_number=entity.get("registeredAs"),
            status=entity.get("status"),
            address=", ".join(lines) or None,
            url=f"https://search.gleif.org/#/record/{item['id']}",
        )


class CompaniesHouse:
    """The United Kingdom company register. Needs a free API key."""

    name: Final = "companies_house"

    def __init__(self, api_key: str, fetch: Fetch = fetch_json) -> None:
        self._headers = {
            "Authorization": "Basic " + base64.b64encode(f"{api_key}:".encode()).decode()
        }
        self._fetch = fetch

    def search(self, party: Party) -> list[RegisterRecord]:
        """Search by name. Parties formed outside the United Kingdom are skipped."""
        if not party.name or (party.jurisdiction_code or "GB")[:2] != "GB":
            return []
        query = urllib.parse.urlencode({"q": party.name, "items_per_page": 20})
        data = self._fetch(
            f"https://api.company-information.service.gov.uk/search/companies?{query}",
            self._headers,
        )
        return [
            RegisterRecord(
                register=self.name,
                id=item["company_number"],
                name=item["title"],
                jurisdiction="GB",
                registration_number=item["company_number"],
                status=item.get("company_status"),
                address=item.get("address_snippet"),
                url="https://find-and-update.company-information.service.gov.uk/company/"
                + item["company_number"],
            )
            for item in data.get("items") or ()
        ]


_FORM_FAMILY: Final = {
    "inc": "inc",
    "incorporated": "inc",
    "corp": "corporation",
    "corporation": "corporation",
    "llc": "llc",
    "limitedliabilitycompany": "llc",
    "lp": "lp",
    "limitedpartnership": "lp",
    "llp": "llp",
    "ltd": "limited",
    "limited": "limited",
    "plc": "plc",
    "publiclimitedcompany": "plc",
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^the\s+", "", name.lower()).replace("&", "and"))


def _family(name: str) -> str | None:
    last = None
    for match in FORM_RE.finditer(name):
        if match.end() == len(name):
            last = re.sub(r"[^a-z]", "", match[0].lower())
            break
    return _FORM_FAMILY.get(last or "", last)


def _number(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper()).lstrip("0")


def judge(party: Party, record: RegisterRecord) -> RegisterMatch | None:
    """Weigh one register entry against what the contract says about the party."""
    if not party.name:
        return None
    points = 0
    reasons = []
    number = party.registration_number
    if number and record.registration_number:
        if _number(number.text) == _number(record.registration_number):
            points += 6
            reasons.append("same registration number")
        else:
            points -= 3
            reasons.append("different registration number")
    names = [record.name, *record.other_names]
    core = _key(strip_form(party.name))
    if any(_key(n) == _key(party.name) for n in names):
        points += 4
        reasons.append("same name")
    elif any(_key(strip_form(n)) == core for n in names):
        ours, theirs = _family(party.name), _family(record.name)
        if ours and theirs and ours != theirs:
            points += 1
            reasons.append("same name, different company type")
        else:
            points += 4
            reasons.append("same name")
    elif max(SequenceMatcher(None, core, _key(strip_form(n))).ratio() for n in names) > 0.92:
        points += 1
        reasons.append("similar name")
    elif points < 6:
        return None
    ours, theirs = party.jurisdiction_code, record.jurisdiction
    if ours and theirs:
        if ours == theirs:
            points += 3
            reasons.append("same place of formation")
        elif ours.startswith(theirs) or theirs.startswith(ours):
            points += 1
            reasons.append("same country")
        else:
            points -= 4
            reasons.append("different place of formation")
    if party.address and record.address:
        shared = _address_marks(party.address.text) & _address_marks(record.address)
        if shared:
            points += 2
            reasons.append("address in common")
    return RegisterMatch(record, points, tuple(reasons))


def _address_marks(address: str) -> set[str]:
    """Return the parts of an address that are unlikely to agree by accident."""
    codes = re.findall(
        r"\b\d{5}\b|\b[A-Z]{1,2}\d[\dA-Z]?\s?\d[A-Z]{2}\b|\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b", address
    )
    streets = re.findall(r"\b(\d{1,6}[A-Z]?\s+(?:[NSEW]\.?\s+)?[A-Z0-9][\w']+)", address)
    return {re.sub(r"[\s.]", "", x).lower() for x in [*codes, *streets]}


def link_party(party: Party, registers: Iterable[Register], *, least: int = 6) -> RegisterLink:
    """Find a party in public registers.

    It links only when an entry has the same name (or registration number) and
    something else that agrees, and no other entry fits as well. A name alone is
    never enough: many companies in different places share one.
    """
    if party.kind != "company" or not party.name:
        return RegisterLink("not_looked_up")
    found = [m for r in registers for record in r.search(party) if (m := judge(party, record))]
    found.sort(key=lambda m: (-m.points, m.record.register, m.record.id))
    if not found:
        return RegisterLink("not_found")
    best = found[0]
    rivals = [
        m
        for m in found[1:]
        if m.record.register == best.record.register and m.points == best.points
    ]
    sure = {"same name", "same registration number"} & set(best.reasons)
    if best.points >= least and sure and not rivals:
        return RegisterLink("linked", best, tuple(found[:5]))
    return RegisterLink("ambiguous", None, tuple(found[:5]))
