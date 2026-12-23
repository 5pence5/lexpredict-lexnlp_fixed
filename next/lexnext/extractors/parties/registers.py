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


class Edgar:
    """Companies that file with the United States SEC, from a file you download.

    Get https://www.sec.gov/Archives/edgar/cik-lookup-data.txt (one ``NAME:0000123456:`` a
    line, former names included) and pass its lines. Lookups then need no network, so
    nothing about the contract leaves the machine.

        with open("cik-lookup-data.txt", encoding="latin-1") as lines:
            edgar = Edgar(lines)
    """

    name: Final = "edgar"

    def __init__(self, lines: Iterable[str]) -> None:
        self._by_core: dict[str, dict[str, list[str]]] = {}
        for line in lines:
            name, _, cik = line.strip().rstrip(":").rpartition(":")
            if name and cik.isdigit():
                core = _key(strip_form(_STATE_MARK.sub("", name)))
                self._by_core.setdefault(core, {}).setdefault(cik.lstrip("0"), []).append(name)

    def search(self, party: Party) -> list[RegisterRecord]:
        """Return the filers with the party's name, whatever their company type."""
        if not party.name:
            return []
        found = self._by_core.get(_key(strip_form(party.name)), {})
        return [self._record(cik, names) for cik, names in found.items()]

    def _record(self, cik: str, names: list[str]) -> RegisterRecord:
        state = next((m[1] for n in names if (m := _STATE_MARK.search(n))), None)
        return RegisterRecord(
            register=self.name,
            id=cik,
            name=_STATE_MARK.sub("", names[-1]),
            other_names=tuple(_STATE_MARK.sub("", n) for n in names[:-1]),
            jurisdiction=f"US-{state}" if state in _STATES else None,
            url=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}",
        )


# "CITIZENS HOLDING CO /MS/": EDGAR tells companies of one name apart by state.
_STATE_MARK: Final = re.compile(r"\s*[/\\]\s*([A-Z]{0,4})\s*/?\s*$")
_STATES: Final = frozenset(
    [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "DC",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "PR",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
    ]
)

_FORM_FAMILY: Final = {
    "co": "company",
    "company": "company",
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


def _agree(name: str, record: RegisterRecord) -> bool:
    """Tell whether the whole name agrees, company type included."""
    family = _family(name)
    return any(
        _key(n) == _key(name) or (family is not None and _family(n) == family)
        for n in (record.name, *record.other_names)
    )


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
        ours = _family(party.name)
        same_core = [n for n in names if _key(strip_form(n)) == core]
        types = {_family(n) for n in same_core}
        if ours and None not in types and ours not in types:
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
    if (
        best.record.register == "edgar"
        and best.reasons == ("same name",)
        and len([m for m in found if m.record.register == "edgar"]) == 1
        and len(_key(party.name)) >= 8
        and _agree(party.name, best.record)
    ):
        # The list has every filer, so a full name that only one of them has is telling.
        best = RegisterMatch(best.record, best.points + 2, (*best.reasons, "only filer so named"))
    rivals = [
        m
        for m in found[1:]
        if m.record.register == best.record.register and m.points == best.points
    ]
    sure = {"same name", "same registration number"} & set(best.reasons)
    if best.points >= least and sure and not rivals:
        return RegisterLink("linked", best, tuple(found[:5]))
    return RegisterLink("ambiguous", None, tuple(found[:5]))
