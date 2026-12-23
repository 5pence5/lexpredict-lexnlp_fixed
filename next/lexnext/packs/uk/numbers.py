# ruff: noqa: E501
"""Finds UK company, tax, bank, security, personal and property numbers.

A bare number means nothing, so most schemes need a caption such as "VAT No." close before the
number. A scheme is accepted without a caption only when its shape or check digits are distinctive.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from lexnext import Candidate, Context, ExtractorSpec, IdentifierValue, TextView

from . import identifiers as ids
from .companies import COMPANIES_HOUSE, describe_company_number

_FILL = (
    r"(?:\s{0,3}(?:[:.,;#()\[\]\-\u2013=]|(?i:is|are|of|as|the|with|under|and|number|numbers|numbered|no|nos|num|ref|"
    r"reference|code|being|shown|on|it|registration|reg|registered|quoting|quote|id)\b))"
)
_GAP = rf"{_FILL}{{0,7}}\s{{0,3}}"
_END = r"(?![0-9A-Za-z])"
_PLACE = (
    r"(?:England(?:\s{1,3}(?:and|&)\s{1,3}Wales)?|Wales|Scotland|Northern\s{1,3}Ireland|"
    r"the\s{1,3}United\s{1,3}Kingdom|the\s{1,3}UK|Great\s{1,3}Britain)"
)
_COMPANY = r"(?:[A-Z]{2}\s?[0-9]{3,6}[A-Z]?|R[0-9]{7}|[0-9]{4}\s[0-9]{4}|[0-9]{4,8})"
_CHARITY = r"(?:SC\s?0?[0-9]{5}|NIC?\s?[0-9]{6}|[0-9]{6,7}(?:-[0-9]{1,3})?)"
_DIGITS_9 = (
    r"[0-9]{3}\s?[0-9]{4}\s?[0-9]{2}(?:\s?[0-9]{3})?|[0-9]{3}\s?[0-9]{3}\s?[0-9]{3}(?:\s?[0-9]{3})?"
)

type Check = Callable[[str], ids.Result]


@dataclass(frozen=True, slots=True)
class _Rule:
    scheme: str
    kind: str
    pattern: re.Pattern[str]
    check: Check
    rule: str = "caption"
    score: float = 0.95
    need_valid: bool = False
    jurisdiction: str = "gb"
    many: re.Pattern[str] | None = None
    """How another number may follow, as in "charity numbers 1234567 and SC012345"."""


def _any_charity(raw: str) -> ids.Result:
    return (
        ids.charity_number_scotland(raw)
        or ids.charity_number_northern_ireland(raw)
        or ids.charity_number_england_wales(raw)
    )


def _specimen_nino(raw: str) -> ids.Result:
    """Accept the letters that are never issued, but call the number invalid."""
    found = ids.national_insurance_number(raw)
    if found:
        return found
    text = re.sub(r"[\s-]", "", raw).upper()
    return (text, False) if re.fullmatch(r"[A-Z]{2}[0-9]{6}[A-D]", text) else None


def _captioned(caption: str, value: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z])(?:{caption}){_GAP}(?<![0-9A-Za-z])(?P<value>{value}){_END}")


_RULES = (
    _Rule(
        "gb.company", "company",
        _captioned(
            r"(?i:compan(?:y|ies)|co\.?|LLP|partnership|society|CIO)\s{1,3}(?i:(?:registration|registered|regn?\.?|house)\s{1,3})?(?i:numbers?|nos?\b\.?|num\b)"
            r"|CRN|(?i:compan(?:y|ies)\s{1,3}(?:registration|reg\.))|(?i:registered\s{1,3}(?:company\s{1,3})?(?:numbers?|nos?\b\.?))",
            _COMPANY,
        ),
        ids.company_number,
        many=re.compile(
            rf"\s{{0,3}}(?:,|and\b|&)\s{{0,3}}(?:and\s{{1,3}})?(?P<value>[A-Z]{{2}}\s?[0-9]{{6}}|[0-9]{{7,8}}){_END}"
        ),
    ),
    _Rule(
        "gb.company", "company",
        re.compile(
            rf"\b(?i:registered|incorporated|established|formed|company|organised|partnership|register(?:ed)?)\b[^.;\n]{{0,60}}?\b(?:in|of)\s{{1,3}}{_PLACE}"
            rf"(?:\s{{0,3}}(?:,|\(|and|as|a|company|private|limited|under|whose|having|its|bearing)){{0,6}}{_GAP}(?<![0-9A-Za-z])(?P<value>{_COMPANY}){_END}"
        ),
        ids.company_number, "registered-in", 0.9,
    ),
    _Rule(
        "gb.company", "company",
        re.compile(
            rf"\b(?:English|Welsh|Scottish|Northern\s{{1,3}}Irish|British|UK)\s{{1,3}}(?:company|LLP|partnership){_GAP}(?<![0-9A-Za-z])(?P<value>{_COMPANY}){_END}"
        ),
        ids.company_number, "registered-in", 0.9,
    ),
    _Rule(
        "gb.charity", "company",
        _captioned(
            r"(?i:charit(?:y|ies|able)(?:\s{1,3}(?:commission|incorporated\s{1,3}organisation|registration|registered|reg\.?|company|no\b\.?|numbers?)){0,3})"
            rf"(?:\s{{0,3}},?\s{{0,3}}(?:registered\s{{1,3}})?(?:in|of|for)\s{{1,3}}{_PLACE})?|(?i:charity\s{{0,3}}\()",
            _CHARITY,
        ),
        _any_charity,
        many=re.compile(
            rf"(?:\s{{0,3}}(?:[(),&;]|and\b|(?:registered\s{{1,3}})?in\b|number\b|nos?\b\.?|{_PLACE})){{0,9}}\s{{0,3}}(?P<value>SC0[0-9]{{5}}|NIC[0-9]{{6}}|[0-9]{{6,7}}){_END}"
        ),
    ),
    _Rule("gb.vat", "tax", _captioned(r"V\.?A\.?T\.?|(?i:value\s{1,3}added\s{1,3}tax)", rf"(?:(?:GB|XI)\s?)?(?:{_DIGITS_9})|(?:GB\s?)?(?:GD|HA)\s?[0-9]{{3}}"), ids.vat_number),
    _Rule("gb.vat", "tax", re.compile(rf"(?<![0-9A-Za-z])(?P<value>(?:GB|XI)\s?(?:{_DIGITS_9})){_END}"), ids.vat_number, "shape", 0.8, need_valid=True),
    _Rule("gb.utr", "tax", _captioned(r"UTR|(?i:unique\s{1,3}tax(?:payer)?(?:['\u2019]?s)?\s{1,3}reference|(?:corporation\s{1,3})?tax\s{1,3}reference)", r"[0-9]{5}\s?[0-9]{5}K?|[0-9]{3}\s?[0-9]{3}\s?[0-9]{4}"), ids.unique_taxpayer_reference),
    _Rule("gb.paye", "tax", _captioned(r"PAYE|(?i:employer(?:['\u2019]?s)?\s{1,3}reference)|ERN", r"[0-9]{3}\s?/\s?[A-Z0-9]{1,10}"), ids.paye_reference),
    _Rule("gb.accounts_office", "tax", _captioned(r"(?i:accounts\s{1,3}office)", r"[0-9]{3}\s?P\s?[A-Z]\s?[0-9]{7}[0-9X]"), ids.accounts_office_reference),
    _Rule("gb.eori", "tax", _captioned("EORI", r"(?:GB|XI)\s?[0-9]{3}\s?[0-9]{4}\s?[0-9]{2}\s?[0-9]{3}"), ids.eori_number),
    _Rule("gb.nino", "person", _captioned(r"(?i:national\s{1,3}insurance)|N\.?I\.?|NINO", r"[A-Z]{2}\s?[0-9]{2}\s?[0-9]{2}\s?[0-9]{2}\s?[A-D]"), _specimen_nino),
    _Rule("gb.nino", "person", re.compile(rf"(?<![0-9A-Za-z])(?P<value>[A-Z]{{2}}\s?[0-9]{{2}}\s?[0-9]{{2}}\s?[0-9]{{2}}\s?[A-D]){_END}"), ids.national_insurance_number, "shape", 0.6),
    _Rule("gb.nhs", "person", _captioned("NHS", r"[0-9]{3}[\s-]?[0-9]{3}[\s-]?[0-9]{4}"), ids.nhs_number),
    _Rule("gb.chi", "person", _captioned(r"CHI|(?i:community\s{1,3}health\s{1,3}index)", r"[0-9]{6}\s?[0-9]{4}"), ids.chi_number, jurisdiction="gb-sct"),
    _Rule("gb.hsc", "person", _captioned(r"H\s?&\s?C|HSC", r"[0-9]{3}[\s-]?[0-9]{3}[\s-]?[0-9]{4}"), ids.hc_number, jurisdiction="gb-nir"),
    _Rule("gb.driver", "person", _captioned(r"(?i:driv(?:er|ing)(?:['\u2019]?s)?\s{1,3}(?:licen[cs]e\s{1,3})?(?:number|no\b\.?)?)", r"[A-Z9]{5}\s?[0-9]{6}\s?[A-Z9]{2}[A-Z0-9]{3}(?:\s?[0-9]{2})?"), ids.driving_licence_number),
    _Rule("gb.fca_frn", "other", _captioned(r"FRN|(?i:firm\s{1,3}reference)|(?:FCA|PRA|(?i:Financial\s{1,3}Conduct\s{1,3}Authority)|(?i:Prudential\s{1,3}Regulation\s{1,3}Authority)|(?i:Financial\s{1,3}Services\s{1,3}Register))(?:['\u2019]s\s{1,3}(?:[Rr]egister))?(?:\s{0,3}[,(]?\s{0,3}(?:firm|reference|register|registration|number|no\b\.?|(?i:no)\b\.?|(?i:number)|under|with|FRN))+", r"[0-9]{6,7}"), ids.fca_firm_reference_number),
    _Rule("gb.ico", "other", _captioned(r"ICO|(?i:information\s{1,3}commissioner(?:['\u2019]s\s{1,3}office)?)|(?i:data\s{1,3}protection)|(?i:registration\s{1,3}number)", r"Z[A-Z]?\s?[0-9]{6,7}"), ids.ico_registration_number),
    _Rule("gb.sra", "other", _captioned(r"SRA|(?i:solicitors\s{1,3}regulation\s{1,3}authority)", r"[0-9]{5,7}"), ids.sra_number),
    _Rule("gb.title_number", "other", _captioned(r"(?i:title)\s{1,3}(?i:numbers?|nos?\b\.?)(?:\s{1,3}(?i:of|at)\s{1,3}(?i:HM\s{1,3}Land\s{1,3}Registry))?", r"[A-Z]{1,3}\s?[0-9]{1,6}|[0-9]{4,6}"), ids.land_registry_title_number,
          many=re.compile(rf"\s{{0,3}}(?:,|and|&)\s{{0,3}}(?:and\s{{1,3}})?(?P<value>[A-Z]{{1,3}}[0-9]{{2,6}}){_END}")),
    _Rule("gb.uprn", "other", _captioned(r"UPRN|(?i:unique\s{1,3}property\s{1,3}reference)", r"[0-9]{6,12}"), ids.uprn),
    _Rule("gb.sic", "other", _captioned(r"SIC(?:\s{1,3}2007)?|(?i:nature\s{1,3}of\s{1,3}business)", r"[0-9]{5}"), ids.sic_code),
    _Rule("gb.upn", "person", _captioned(r"UPN|(?i:unique\s{1,3}pupil)", r"[A-Z][0-9]{11}[0-9A-Z]"), ids.unique_pupil_number),
    _Rule("gb.patent", "other", _captioned(r"(?i:patents?)(?:\s{1,3}(?i:application|publication))?", r"GB\s?[0-9]{7}(?:\.[0-9]|\s?[A-C][0-9]?)?"), ids.patent_number),
    _Rule("gb.trade_mark", "other", _captioned(r"(?i:trade\s?-?marks?)(?:\s{1,3}(?i:application|registration))?", r"UK\s?[0-9]{7,11}[A-Z]?"), ids.trade_mark_number),
    _Rule("gb.trade_mark", "other", re.compile(rf"(?<![0-9A-Za-z])(?P<value>UK00[0-9]{{9}}){_END}"), ids.trade_mark_number, "shape", 0.9),
    _Rule("duns", "company", _captioned(r"D-?U-?N-?S", r"[0-9]{2}-?[0-9]{3}-?[0-9]{4}"), ids.duns_number, jurisdiction="int"),
    _Rule("gb.iban", "bank", re.compile(rf"(?<![0-9A-Za-z])(?P<value>GB[0-9]{{2}}\s?[A-Z]{{4}}(?:\s?[0-9]{{4}}){{3}}\s?[0-9]{{2}}){_END}"), ids.iban, "shape", 1.0),
    _Rule("gb.sort_code", "bank", _captioned(r"(?i:sort\s{0,3}-?\s{0,3}code)|S/C", r"[0-9]{2}[-\s\u2013]?[0-9]{2}[-\s\u2013]?[0-9]{2}"), ids.sort_code),
    _Rule("gb.bank_account", "bank", _captioned(r"(?i:(?:bank\s{1,3})?account(?!s\s{1,3}office))|(?i:a/c)|(?i:acc(?:t)?\b\.?)", r"[0-9]{8}|[0-9]{4}\s[0-9]{4}"), ids.bank_account_number),
    _Rule("lei", "company", _captioned(r"LEI|(?i:legal\s{1,3}entity\s{1,3}identifier)", r"[0-9A-Z]{18}[0-9]{2}"), ids.lei, jurisdiction="int"),
    _Rule("isin", "security", re.compile(rf"(?<![0-9A-Za-z])(?P<value>GB[0-9A-Z]{{9}}[0-9]){_END}"), ids.isin, "shape", 0.7, need_valid=True),
    _Rule("isin", "security", _captioned("ISIN", r"GB[0-9A-Z]{9}[0-9]"), ids.isin),
    _Rule("gb.sedol", "security", _captioned("SEDOL", r"[0-9B-DF-HJ-NP-TV-Z]{6}[0-9]"), ids.sedol),
)  # fmt: skip

_AREAS = (
    "AB AL B BA BB BD BF BH BL BN BR BS BT BX CA CB CF CH CM CO CR CT CV CW DA DD DE DG DH DL DN DT DY E EC EH "
    "EN EX FK FY G GL GU HA HD HG HP HR HS HU HX IG IP IV KA KT KW KY L LA LD LE LL LN LS LU M ME MK ML N NE "
    "NG NN NP NR NW OL OX PA PE PH PL PO PR RG RH RM S SA SE SG SK SL SM SN SO SP SR SS ST SW SY TA TD TF TN "
    "TQ TR TS TW UB W WA WC WD WF WN WR WS WV YO ZE"
)
_POSTCODE = re.compile(
    rf"(?<![0-9A-Za-z])(?P<value>(?:{'|'.join(sorted(_AREAS.split(), key=len, reverse=True))})[0-9][0-9A-Z]?[ \u00a0]{{0,2}}[0-9][ABD-HJLNP-UW-Z]{{2}}|GIR\s?0AA){_END}"
)
_SCOTTISH_COUNTIES = frozenset(
    [
        "ABN",
        "ANG",
        "ARG",
        "AYR",
        "BER",
        "BNF",
        "BUT",
        "CLK",
        "CTH",
        "DMB",
        "DMF",
        "ELN",
        "FFE",
        "GLA",
        "INV",
        "KNC",
        "KNR",
        "KRK",
        "LAN",
        "MID",
        "MOR",
        "NRN",
        "OAZ",
        "PBL",
        "PTH",
        "REN",
        "ROS",
        "ROX",
        "SEL",
        "STG",
        "STH",
        "WGN",
        "WLN",
    ]
)
# Order numbers and the like are not registrations, even next to words such as "VAT" or "company".
_OTHER_NUMBER = re.compile(
    r"(?i:\b(?:invoice|order|purchase|telephone|tel|fax|phone|mobile|claim|case|job|project|policy|ticket|amount|total)\b)[^,;\n]{0,12}$"
)


class UKNumbers:
    """Finds UK registered numbers and tests their check digits."""

    spec = ExtractorSpec(
        id="uk.numbers",
        version="1.0.0",
        kinds=frozenset(
            f"identifier.{k}" for k in ("company", "tax", "bank", "security", "person", "other")
        ),
        locales=frozenset({"en"}),
    )

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:  # noqa: ARG002
        """Yield one candidate for each number, best scheme first where two could fit."""
        text = view.text
        found: list[tuple[int, int, _Rule, str, bool | None]] = []
        for rule in _RULES:
            for match in rule.pattern.finditer(text):
                hit = _check(text, match, rule)
                if hit is None:
                    continue
                found.append(hit)
                while rule.many and (more := rule.many.match(text, found[-1][1])):
                    hit = _check(text, more, rule)
                    if hit is None:
                        break
                    found.append(hit)
        for match in _POSTCODE.finditer(text):
            postcode = ids.postcode(match["value"])
            if postcode:
                found.append((*match.span("value"), _POSTCODE_RULE, *postcode))
        taken: list[tuple[int, int]] = []  # sorted, and never overlapping
        for start, end, rule, value, valid in sorted(
            found, key=lambda f: (-f[2].score, f[0] - f[1], _RULE_ORDER[id(f[2])])
        ):
            place = bisect_left(taken, (start, end))
            if (place and taken[place - 1][1] > start) or (
                place < len(taken) and taken[place][0] < end
            ):
                continue
            taken.insert(place, (start, end))
            yield _candidate(start, end, rule, value, valid)


_POSTCODE_RULE = _Rule("gb.postcode", "other", _POSTCODE, ids.postcode, "shape", 0.9)
_RULE_ORDER = {id(rule): index for index, rule in enumerate((*_RULES, _POSTCODE_RULE))}


_CLAUSE_END = re.compile(r"[;\n]|\.\s{1,3}(?=[A-Z])(?<!No\. )(?<!no\. )")
_FORMED_IN = re.compile(
    r"\b(?i:registered|incorporated|organi[sz]ed|established|formed|existing|registration)\b[^;\n]{0,60}?"
    r"\b(?:in|of|under\s{1,3}the\s{1,3}laws\s{1,3}of)\s{1,3}(?:the\s{1,3})?(?:(?:State|Republic|Province|Island)\s{1,3}of\s{1,3})?"
    r"(?P<place>[A-Z][A-Za-z.]+(?:\s{1,3}[A-Z][a-z]+)?)"
)
_NATIONALITY = re.compile(
    r"\b(?P<place>Scottish|Northern\s{1,3}Irish)\s{1,3}(?i:company|limited|charit|partnership|LLP)"
)
_AFTER_IN = re.compile(
    r"[\s,)(]{0,4}(?:and\s{1,3})?(?:registered\s{1,3})?in\s{1,3}(?:the\s{1,3})?(?P<place>[A-Z][A-Za-z]+(?:\s{1,3}[A-Z][a-z]+)?)"
)
_CORPORATION = re.compile(
    r"\b[A-Z][a-z]+\s{1,3}(?:corporation|limited\s{1,3}liability\s{1,3}company)\b"
)
_AT_HOME = (
    "England",
    "Wales",
    "Great Britain",
    "United Kingdom",
    "UK",
    "Companies",
    "Company",
    "Registrar",
    "Cardiff",
    "London",
)
_NOT_A_NUMBER = re.compile(
    r"\s{1,2}(?:[a-z]+\s{1,2})?(?:shares?|units?|notes?|employees|ordinary|preference|floating)\b|\s[0-9](?![0-9])|/[0-9]"
)
_NUMBER_SIGN = re.compile(
    r"(?i:\b(?:no|nos|number|numbers|numbered|num|reg)\b\.?)[^0-9]{0,8}$|[(#:]\s{0,3}$"
)
_OFFSHORE = re.compile(
    r"\b(?:Hong\s{1,3}Kong|Singapore|Irish|Jersey|Guernsey|Isle\s{1,3}of\s{1,3}Man|Cayman|BVI|Bermudan?|Australian|Indian|"
    r"Cyprus|Malaysian?|Gibraltar|Maltese|New\s{1,3}Zealand)\s{1,3}(?i:compan|registr|regist)"
)
_AMERICAN_BANK = re.compile(r"\b(?:ABA|[Rr]outing|SWIFT\s{1,3}US)\b")
_FLOATING = re.compile(r"(?i:floating\s{1,3}rate)")
_OTHER_REGISTER = re.compile(r"(?i:trade\s?-?mark|patent|design|charit|title|domain)")


def _follows_place(clause: str, raw: str) -> bool:
    """Say whether "Registered in England 01234567" gives a full number right after the place."""
    return len(raw) == 8 and re.search(rf"{_PLACE}\s{{1,3}}$", clause) is not None


def _company_number(text: str, start: int, end: int, rule: _Rule) -> ids.Result:
    """Check a company number against the place where the text says it is registered."""
    raw = text[start:end]
    if _NOT_A_NUMBER.match(text, end):
        return None
    low = max(0, start - 160)
    for stop in _CLAUSE_END.finditer(text, low, start):
        low = stop.end()
    clause = text[low:start]
    if _OFFSHORE.search(clause):
        return None
    if len(raw) <= 5 and not re.search(r"(?i:regist|england|scotland|wales|ireland|house)", clause):
        return None  # "operating company number 2821" of an American carrier
    if rule.rule == "registered-in" and (
        (raw[:1].isdigit() and not _NUMBER_SIGN.search(clause) and not _follows_place(clause, raw))
        or _OTHER_REGISTER.search(clause)
    ):
        return None
    place = None
    for match in (*_FORMED_IN.finditer(clause), *_NATIONALITY.finditer(clause)):
        place = match["place"]
    if place is None and (after := _AFTER_IN.match(text, end)):
        place = after["place"]
    if (place is None or place.startswith(("Delaware",))) and _CORPORATION.search(clause):
        return None
    prefix = ""
    if place:
        if place.startswith("Scot"):
            prefix = "SC"
        elif place.startswith("Northern"):
            prefix = "NI"
        elif not place.startswith(_AT_HOME):
            return None
    if raw[:1].isdigit() and prefix:
        digits = re.sub(r"\s", "", raw).lstrip("0")
        return ids.company_number(prefix + digits) if len(digits) <= 6 else None
    return ids.company_number(raw)


def _check(
    text: str, match: re.Match[str], rule: _Rule
) -> tuple[int, int, _Rule, str, bool | None] | None:
    start, end = match.span("value")
    if rule.rule != "shape" and _OTHER_NUMBER.search(text, max(0, start - 30), start):
        return None
    if rule.scheme == "gb.company":
        result = _company_number(text, start, end, rule)
    elif (
        (
            rule.scheme == "gb.bank_account"
            and _AMERICAN_BANK.search(text, max(0, start - 150), start)
        )
        or (
            rule.scheme == "gb.fca_frn"
            and (
                _NOT_A_NUMBER.match(text, end)
                or _FLOATING.search(text, max(0, start - 2000), start)
            )
        )
        or (
            rule.scheme == "gb.bank_account"
            and (
                _NOT_A_NUMBER.match(text, end)
                or re.search(
                    r"on\s{1,3}account\s{1,3}of\s", text[start - 16 : start] if start > 15 else ""
                )
            )
        )
    ):
        result = None
    else:
        result = rule.check(match["value"])
    if result is None or (rule.need_valid and not result[1]):
        return None
    return start, end, rule, *result


def _candidate(start: int, end: int, rule: _Rule, value: str, valid: bool | None) -> Candidate:
    fields: dict[str, str] = {}
    jurisdiction = rule.jurisdiction
    if rule.scheme == "gb.company":
        fields = describe_company_number(value)
        jurisdiction = fields.pop("jurisdiction", jurisdiction)
        fields["url"] = COMPANIES_HOUSE + value
    elif rule.scheme == "gb.title_number" and value[:3] in _SCOTTISH_COUNTIES:
        jurisdiction = "gb-sct"
    elif rule.scheme == "gb.charity":
        jurisdiction = {"SC": "gb-sct", "NI": "gb-nir"}.get(value[:2], "gb-eaw")
    return Candidate(
        kind=f"identifier.{rule.kind}",
        start=start,
        end=end,
        value=IdentifierValue(
            scheme=rule.scheme,
            value=value,
            valid=valid,
            jurisdiction=jurisdiction,
            fields=tuple(fields.items()),
        ),
        raw_score=rule.score if valid is not False else rule.score / 2,
        rule_id=rule.rule,
    )
