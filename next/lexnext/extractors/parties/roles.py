# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - long patterns, and dashes and quotes as contracts print them
"""Role words, and working out what each party does in the deal."""

from __future__ import annotations

import re

# Role word -> capacity. ``None`` means the word is a role but does not say what the party does.
ROLE_CAPACITY: dict[str, str | None] = {}
for _capacity, _words in {
    "licensor": "licensor,sublicensor",
    "licensee": "licensee,sublicensee",
    "supplier": "supplier,seller,vendor,verkäufer,vendedor,vendedora,vendeur",
    "customer": "customer,client,buyer,purchaser,recipient,käufer,comprador,compradora,acheteur,end user,subscriber,user",
    "distributor": "distributor,reseller,dealer,wholesaler,retailer,sub-distributor,subdistributor,var,remarketer",
    "manufacturer": "manufacturer,producer,fabricator",
    "service_provider": "provider,service provider,servicer,administrator,custodian,operator,host,adviser,advisor,investment adviser,manager,"
    "transporter,carrier,hosting provider,outsourcer,sub-adviser,subadviser,maintainer,contractor services provider,promotion company",
    "franchisor": "franchisor",
    "franchisee": "franchisee,area developer,franchise owner",
    "sponsor": "sponsor,advertiser",
    "endorser": "endorser,celebrity,talent,spokesperson,athlete,ambassador,artist",
    "agent": "agent,transfer agent,sales agent,placement agent,representative,remarketing agent,marketing agent,broker,sales representative,underwriter",
    "principal": "principal,manufacturer principal",
    "lender": "lender,creditor",
    "borrower": "borrower,debtor",
    "landlord": "landlord,lessor,vermieter,locador,locadora,locadores,arrendador,arrendadora,bailleur,bailleurs",
    "tenant": "tenant,lessee,mieter,locatário,locatária,arrendatario,arrendataria,locataire,preneur",
    "employer": "employer,arbeitgeber,empregador,empleador,employeur",
    "employee": "employee,executive,worker,arbeitnehmer,salarié,trabajador",
    "contractor": "contractor,independent contractor,subcontractor",
    "guarantor": "guarantor,surety",
    "investor": "investor,stockholder,shareholder,subscriber investor",
    "issuer": "issuer",
    "developer": "developer",
    "consultant": "consultant",
    "transferor": "transferor,assignor,grantor,contributor,donor,outgoing party",
    "transferee": "transferee,assignee,grantee,donee",
    "partner": "partner,venturer,joint venturer,member,co-venturer,participant,collaborator",
}.items():
    for _word in _words.split(","):
        ROLE_CAPACITY[_word] = _capacity
for _word in [
    "sender",
    "shipper",
    "consignee",
    "grower",
    "hirer",
    "insurer",
    "insured",
    "researcher",
    "surveyor",
    "company",
    "corporation",
    "parent",
    "subsidiary",
    "party a",
    "party b",
    "party c",
    "first party",
    "second party",
    "third party",
    "fund",
    "trust",
    "bank",
    "business affiliate",
    "affiliate",
    "owner",
    "university",
    "institution",
    "foundation",
    "author",
    "merchant",
    "publisher",
    "promoter",
    "team",
    "club",
    "city",
    "state",
    "county",
    "holder",
    "individual",
    "person",
    "firm",
    "general partner",
    "processor",
    "controller",
    "data processor",
    "data controller",
    "limited partner",
    "trustee",
    "trustees",
    "holding company",
    "partnership",
    "association",
    "manager member",
    "sellers",
    "buyers",
    "investors",
    "guarantors",
    "obligor",
    "the undersigned",
    "undersigned",
    "organization",
    "organisation",
    "network",
    "station",
    "studio",
    "league",
    "program manager",
    "lead",
    "property owner",
    "contributor company",
    "plan",
    "insurer",
    "insured",
    "reinsurer",
    "respondent",
    "authority",
    "agency",
    "ministers",
    "commission",
    "department",
    "retiring party",
    "continuing party",
    "operating company",
    "arranger",
    "vendor",
    "claimant",
    "obligee",
    "leaseholder",
    "freeholder",
    "council",
    "applicant",
    "registered provider",
    "bidder",
    "relator",
    "secured party",
    "defendant",
    "minister",
    "discloser",
    "disclosing party",
    "receiving party",
    "tenderer",
    "permit holder",
]:
    ROLE_CAPACITY.setdefault(_word, None)

_HEADS = frozenset(w for w in ROLE_CAPACITY if " " not in w)


def _singular(word: str) -> str:
    return (
        word[:-1]
        if word.endswith("s") and not word.endswith("ss") and word[:-1] in ROLE_CAPACITY
        else word
    )


def is_role(label: str) -> bool:
    """Tell whether a label is a role ("Exclusive Distributor") and not a name."""
    words = re.sub(r"\s+", " ", label).strip().lower()
    if words in ROLE_CAPACITY or _singular(words) in ROLE_CAPACITY:
        return True
    return " " in words and _singular(words.rsplit(" ", 1)[1]) in _HEADS


def only_role(name: str) -> bool:
    """Tell a bare role ("The Company", "Administrative Agent") from a name ("Harbor Bank")."""
    first = re.sub(r"(?i)^the\s+", "", name).split()
    return (
        is_role(name)
        and bool(first)
        and not re.search(r"(?i)\b(?:association|union|federation|institute)\s+of\b", name)
        and (
            len(first) == 1
            or is_role(first[0])
            or first[0].lower()
            in {
                "administrative",
                "secured",
                "collateral",
                "syndication",
                "documentation",
                "initial",
                "operating",
                "co-administrative",
            }
        )
    )


def role_capacity(label: str) -> str | None:
    """Return the capacity that a role word states, if it states one."""
    words = re.sub(r"\s+", " ", label).strip().lower()
    for key in (words, _singular(words), _singular(words.rsplit(" ", 1)[-1])):
        if key in ROLE_CAPACITY:
            return ROLE_CAPACITY[key]
    return None


# What a party does, as "<party> <verb>". Weight, capacity of the actor, capacity of the counterparty.
_ACTS: list[tuple[re.Pattern[str], float, str, str]] = [
    (re.compile(p), w, a, b)
    for p, w, a, b in [
        (
            r"(?:hereby\s+)?(?:grants?|agrees\s+to\s+grant|shall\s+grant)\b.{0,120}?\b(?:licen[cs]e|right\s+to\s+use)",
            3,
            "licensor",
            "licensee",
        ),
        (
            r"(?:shall|will|agrees\s+to|desires\s+to|wishes\s+to|hereby)\s+(?:sell|supply|deliver)\b",
            2,
            "supplier",
            "customer",
        ),
        (
            r"(?:shall|will|agrees\s+to|desires\s+to|wishes\s+to)\s+(?:purchase|buy|order)\b",
            2,
            "customer",
            "supplier",
        ),
        (
            r"(?:shall|will|agrees\s+to|desires\s+to|wishes\s+to|hereby\s+agrees\s+to)\s+(?:manufacture|produce|fabricate)\b",
            3,
            "manufacturer",
            "customer",
        ),
        (
            r"(?:shall|will|agrees\s+to|desires\s+to|wishes\s+to)\s+(?:distribute|resell|market\s+and\s+sell|promote,?\s+(?:market|sell))",
            2.5,
            "distributor",
            "supplier",
        ),
        (r"(?:hereby\s+)?(?:appoints?)\b.{0,80}?\bdistribut", 4, "supplier", "distributor"),
        (
            r"(?:shall|will|agrees\s+to|desires\s+to|wishes\s+to)\s+(?:provide|perform|render|host|maintain)\b.{0,60}?\b(?:services?|support|maintenance)",
            1.5,
            "service_provider",
            "customer",
        ),
        (
            r"(?:hereby\s+)?(?:engages?|retains?|hires?|desires\s+to\s+(?:engage|retain|obtain))\b",
            2,
            "customer",
            "service_provider",
        ),
        (
            r"(?:shall|will|agrees\s+to|desires\s+to|wishes\s+to|hereby)\s+(?:be\s+(?:a|an|the)\s+.{0,30}?)?sponsor\b",
            3,
            "sponsor",
            "sponsored_party",
        ),
        (
            r"(?:shall|will|agrees\s+to|hereby)\s+(?:endorse|make\s+.{0,30}?appearances?)\b",
            3,
            "endorser",
            "sponsor",
        ),
        (
            r"(?:hereby\s+)?(?:sells?,\s+)?(?:assigns?|transfers?\s+and\s+assigns?|conveys?)\b",
            1.5,
            "transferor",
            "transferee",
        ),
        (
            r"(?:is|are|was)\s+(?:in\s+the\s+business\s+of|engaged\s+in|a\s+(?:leading\s+)?(?:manufacturer|producer))[^.;]{0,120}?\bmanufactur",
            2,
            "manufacturer",
            "customer",
        ),
        (
            r"(?:shall|will|agrees\s+to)\s+pay\s+(?:to\s+)?[A-Z][^.;]{0,160}?\b(?:royalt|license\s+fee)",
            3,
            "licensee",
            "licensor",
        ),
        (
            r"(?:shall|will|agrees\s+to)\s+pay\s+(?:to\s+)?[A-Z][^.;]{0,160}?\bsponsorship",
            3,
            "sponsor",
            "sponsored_party",
        ),
        (r"(?:shall|will|agrees\s+to)\s+pay\b", 1, "customer", "supplier"),
        (
            r"(?:shall|will|agrees\s+to|hereby\s+agrees\s+to)\s+(?:display|place|provide|affix|feature)\b[^.;]{0,120}?\b(?:logo|signage|decal|tickets|banner|advertis)",
            2.5,
            "sponsored_party",
            "sponsor",
        ),
        (r"(?:shall|will|agrees\s+to)\s+(?:develop)\b", 1.5, "developer", "customer"),
        (r"(?:shall|will|agrees\s+to)\s+(?:lend|make\s+.{0,20}?loans?)\b", 3, "lender", "borrower"),
    ]
]
# Contract titles that limit what the parties can be.
_TITLES: list[tuple[re.Pattern[str], frozenset[str]]] = [
    (re.compile(p, re.I), frozenset(c.split()))
    for p, c in [
        (
            r"co-?brand|alliance|joint\s+venture|collaborat|cooperation|joint\s+filing|affiliate\s+agreement|content\s+integration|co-?operat",
            "partner",
        ),
        (r"sponsor", "sponsor sponsored_party"),
        (r"endorse", "endorser sponsor"),
        (r"franchis", "franchisor franchisee"),
        (r"distribut", "distributor supplier"),
        (r"resell", "distributor supplier"),
        (r"manufactur", "manufacturer customer"),
        (r"supply", "supplier customer manufacturer"),
        (r"licen[cs]", "licensor licensee"),
        (r"transport", "service_provider customer"),
        (r"consult", "consultant customer"),
        (r"servic|maintenance|hosting|outsourc|marketing|promotion", "service_provider customer"),
        (r"agency", "agent principal"),
        (r"develop", "developer customer"),
        (r"employ", "employer employee"),
        (r"lease", "landlord tenant"),
        (r"loan|credit|note", "lender borrower"),
    ]
]
_OPPOSITE = {
    "licensor": "licensee",
    "licensee": "licensor",
    "supplier": "customer",
    "customer": "supplier",
    "distributor": "supplier",
    "manufacturer": "customer",
    "service_provider": "customer",
    "franchisor": "franchisee",
    "franchisee": "franchisor",
    "sponsor": "sponsored_party",
    "endorser": "sponsor",
    "agent": "principal",
    "principal": "agent",
    "lender": "borrower",
    "borrower": "lender",
    "landlord": "tenant",
    "tenant": "landlord",
    "employer": "employee",
    "employee": "employer",
    "contractor": "customer",
    "developer": "customer",
    "consultant": "customer",
    "transferor": "transferee",
    "transferee": "transferor",
    "investor": "issuer",
    "issuer": "investor",
    "partner": "partner",
    "sponsored_party": "sponsor",
    "guarantor": "lender",
}


_PAYERS = frozenset(["sponsor", "licensee", "distributor", "franchisee", "tenant"])
_PAID = frozenset(
    ["sponsored_party", "licensor", "service_provider", "endorser", "franchisor", "consultant"]
)


def _fit(scores: dict[str, float], capacity: str) -> float:
    """Score a capacity, counting general buying and selling language at half weight."""
    general = "customer" if capacity in _PAYERS else "supplier" if capacity in _PAID else None
    return scores.get(capacity, 0) + (scores.get(general, 0) / 2 if general else 0)


def title_capacities(title: str) -> frozenset[str]:
    """Return the capacities that a contract title points to."""
    for pattern, capacities in _TITLES:
        if pattern.search(title):
            return capacities
    return frozenset()


def infer_capacities(
    text: str, title: str, mentions: list[tuple[int, int, str]], stated: dict[str, str | None]
) -> dict[str, tuple[str, str]]:
    """Work out capacities for parties whose role word does not give one.

    ``mentions`` are single-party mentions as ``(start, end, party_id)``. Returns
    ``party_id -> (capacity, source)``.
    """
    ids = list(stated)
    out = {i: (c, "role") for i, c in stated.items() if c}
    if len(out) == len(ids):
        return out
    wanted = title_capacities(title)
    if wanted == {"partner"}:
        return out | {i: ("partner", "title") for i in ids if i not in out}
    scores: dict[str, dict[str, float]] = {i: {} for i in ids}
    for _start, end, party in mentions:
        if party not in scores:
            continue
        tail = text[end : end + 260].lstrip(" ,")
        for pattern, weight, actor, other in _ACTS:
            if pattern.match(tail):
                scores[party][actor] = scores[party].get(actor, 0) + weight
                if len(ids) == 2:
                    peer = ids[1 - ids.index(party)]
                    scores[peer][other] = scores[peer].get(other, 0) + weight / 2
    if len(ids) == 2 and len(out) == 1:
        known = next(iter(out))
        peer = ids[1 - ids.index(known)]
        opposite = _OPPOSITE.get(out[known][0])
        if opposite:
            scores[peer][opposite] = scores[peer].get(opposite, 0) + 6
    if len(ids) == 2 and not out and len(wanted) >= 2:
        # The title names a pair ("Supply Agreement"): find out who is who.
        a, b = ids
        options = [
            (_fit(scores[a], x) + _fit(scores[b], y), x, y)
            for x in sorted(wanted)
            for y in sorted(wanted)
            if x != y and (_OPPOSITE.get(x) == y or _OPPOSITE.get(y) == x)
        ]
        options.sort(reverse=True)
        if options and options[0][0] >= 2 and (len(options) == 1 or options[0][0] > options[1][0]):
            return {a: (options[0][1], "text"), b: (options[0][2], "text")}
    for party in ids:
        if party in out or not scores[party]:
            continue
        ranked = {c: s * (2.5 if c in wanted else 1) for c, s in scores[party].items()}
        best = max(sorted(ranked), key=lambda c: ranked[c])
        margin = ranked[best] - max((v for c, v in ranked.items() if c != best), default=0)
        if ranked[best] >= 3 and (best in wanted or margin >= 1.5):
            out[party] = (best, "text")
    if len(ids) == 2 and len(out) == 1:
        known = next(iter(out))
        opposite = _OPPOSITE.get(out[known][0])
        if opposite:
            out[ids[1 - ids.index(known)]] = (opposite, "text")
    return out
