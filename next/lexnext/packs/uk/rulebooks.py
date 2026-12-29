# ruff: noqa: E501
"""Finds rules that are not legislation: Practice Directions, protocols and regulators' rule books.

These are the Practice Directions and pre-action protocols of the civil and family courts, the FCA
Handbook, the PRA Rulebook and the Takeover Code.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from lexnext import Candidate, Context, ExtractorSpec, ReferenceValue, TextView
from lexnext.scanning import Scanner

from ..homeland import land
from .layout import closed_up, latest_date
from .legislation import BRITISH

type Pairs = tuple[tuple[str, str], ...]

HANDBOOK = "https://handbook.fca.org.uk/handbook"


@dataclass(frozen=True, slots=True)
class _Found:
    start: int
    end: int
    id: str
    work: str
    title: str
    rule: str
    form: str = "full"
    pinpoint: Pairs = ()
    url: str | None = None
    jurisdiction: str = "gb"
    fields: tuple[tuple[str, str], ...] = ()
    score: float = 0.9


_BRACKETS = re.compile(r"\(([0-9A-Za-z]{1,5})\)")
_JOIN = (
    r"\s{0,2}(?:,\s{0,2}(?:and\s{1,2}|or\s{1,2})?|\b(?:and|or|to)\s{1,2}|&\s{0,2}|[-\u2013]\s{0,2})"
)

# -- Practice Directions ------------------------------------------------------------------------

_PARA = r"[0-9]{1,3}[A-Z]?(?:\.[0-9]{1,3}[A-Z]?){0,3}(?:\([0-9A-Za-z]{1,4}\)){0,3}(?![0-9A-Za-z]|\.[0-9])"
_PARAS = rf"(?:[Pp]aragraphs?|[Pp]aras?\b\.?|\u00a7{{1,2}})\s{{0,2}}(?P<items>{_PARA}(?:{_JOIN}{_PARA}){{0,8}})"
_PD = Scanner(
    r"(?<![A-Za-z0-9])(?:(?P<book>CPR|FPR|CrimPR|Crim\.?\s?PR)\s{1,2})?"
    r"(?:(?P<short>PD)[\s-]{0,2}|(?P<long>[Pp]ractice\s{1,2}[Dd]irections?|PRACTICE\s{1,2}DIRECTION)\s{1,2}(?:to\s{1,2}Part\s{1,2})?)"
    r"(?P<number>[1-8]?[0-9][A-Z]{0,3})(?![A-Za-z0-9/-]|\.[0-9])"
    r"|\b(?P<that>[Tt]hat\s{1,2}Practice\s{1,2}Direction)\b(?!\s{1,2}[0-9])"
)
_PARAS_BEFORE = re.compile(
    rf"(?<![A-Za-z0-9]){_PARAS}\s{{1,2}}(?:of|to|in)\s{{1,2}}(?:the\s{{1,2}})?$"
)
_PARAS_AFTER = re.compile(
    rf"(?P<gap>(?:,?\s{{1,2}}(?:at\s{{1,2}})?|\s?\()?(?P<apart>,?\s{{0,2}}(?:and\s{{1,2}})?(?:in\s{{1,2}}particular|especially|see|notably),?\s{{1,2}})?){_PARAS}"
)
_PARA_ITEM = re.compile(_PARA)
_CIVIL = Scanner(r"\bCPR\b|\bCivil\s{1,2}Procedure\b")
_FAMILY = Scanner(
    r"\bFPR\b|\bFamily\s{1,2}Procedure\b|(?i:\bfamily\s{1,2}(?:court|division|proceedings)\b)|\bChildren\s{1,2}Act\b"
)
_CRIMINAL = Scanner(r"\bCrimPR\b|\bCriminal\s{1,2}Procedure\b")
_PROTOCOL = Scanner(
    r"\b[Pp]re-?\s?[Aa]ction\s{1,2}[Pp]rotocol\s{1,2}(?:for|on|in)\s{1,2}(?:the\s{1,2}|claims\s{1,2}for\s{1,2})?"
    r"(?P<name>[A-Z][A-Za-z-]+(?:,?\s{1,2}(?:(?:and|of|for|by|in|on|to|based|the|or)\s{1,2}){0,3}[A-Z][A-Za-z-]+){0,9}(?:\s{1,2}\((?:England|Wales)\))?)"
    r"|\b(?P<kind>(?:[A-Z][a-z]+\s{1,2}(?:and\s{1,2})?){1,4})Pre-?Action\s{1,2}Protocol\b"
)
_CONDUCT = Scanner(
    r"\bPractice\s{1,2}Direction\s{0,2}(?:on|for|[-\u2013\u2014:(])?\s{0,2}Pre-?\s?[Aa]ction\s{1,2}[Cc]onduct(?:\s{1,2}(?:and|&)\s{1,2}(?:Pre-?[Aa]ction\s{1,2})?Protocols?)?\)?"
)
_NAMED = Scanner(
    r"\b(?P<insolvency>(?:Insolvency\s{1,2}Practice\s{1,2}Direction|Practice\s{1,2}Direction\s{0,2}[-\u2013\u2014:]?\s{0,2}(?:on\s{1,2})?Insolvency\s{1,2}Proceedings))\b"
    r"|\b(?P<criminal>Criminal\s{1,2}Practice\s{1,2}Directions?(?:\s{1,2}20[0-9]{2})?)\b"
)


def _pieces(match: re.Match[str]) -> list[tuple[int, int, str]]:
    """Return the start, end and value of each number in a list."""
    begin, end = match.span("items")
    return [(m.start(), m.end(), m[0]) for m in _PARA_ITEM.finditer(match.string, begin, end)]


def _pairs(unit: str, raw: str) -> Pairs:
    number = raw.partition("(")[0]
    names = ("subparagraph", "point", "indent", "indent")
    return ((unit, number), *zip(names, _BRACKETS.findall(raw), strict=False))


def _slug(name: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", name.lower()))


def _book_at(place: int, civil: list[int], family: list[int]) -> str:
    """Return whose Practice Direction a bare "PD 27A" is, by the rules named last before it."""
    if not family or not civil:
        return "fpr" if family else "cpr"
    before_civil = bisect_right(civil, place)
    before_family = bisect_right(family, place)
    last_civil = civil[before_civil - 1] if before_civil else -1
    last_family = family[before_family - 1] if before_family else -1
    return "fpr" if last_family > last_civil else "cpr"


def _directions(text: str, british: bool) -> Iterator[_Found]:
    civil = [m.start() for m in _CIVIL.finditer(text)]
    family = [m.start() for m in _FAMILY.finditer(text)]
    named = bool(civil or family or _CRIMINAL.search(text))
    last: tuple[str, str] | None = None
    for match in _PD.finditer(text):
        if match["that"]:
            if last is None:
                continue
            work, title = last
            form = "short"
        else:
            if not match["book"] and not (named if match["short"] else named or british):
                continue
            book = (match["book"] or "").lower().replace(".", "").replace(" ", "")
            book = book or _book_at(match.start(), civil, family)
            work = f"ukpd:{book}/{match['number'].lower()}"
            title = f"Practice Direction {match['number']}"
            if book != "cpr":
                title = f"{ {'fpr': 'FPR', 'crimpr': 'CrimPR'}[book] } {title}"
            form = "full"
        last = work, title
        base = _Found(
            *match.span(), work, work, title, "practice-direction", form, jurisdiction="gb-eaw"
        )
        before = _PARAS_BEFORE.search(text, max(0, match.start() - 90), match.start())
        after = None if before else _PARAS_AFTER.match(text, match.end())
        places = before or after
        if places is None:
            yield base
            continue
        items = _pieces(places)
        made = [
            replace(base, start=start, end=end, id=f"{work}#paragraph_{raw}", pinpoint=_pairs("paragraph", raw))
            for start, end, raw in items
        ]  # fmt: skip
        if before:
            made[0] = replace(made[0], start=before.start())
            made[-1] = replace(made[-1], end=match.end())
        elif places["apart"]:
            yield base
            made[0] = replace(made[0], start=places.end("gap"), form="relative")
        else:
            made[0] = replace(made[0], start=match.start())
        yield from made


def _protocols(text: str) -> Iterator[_Found]:
    for match in _PROTOCOL.finditer(text):
        name = " ".join((match["name"] or match["kind"]).split())
        name = name.removeprefix("The ").removeprefix("Resolution of ")
        yield _Found(
            *match.span(), f"ukpd:protocol/{_slug(name)}", "ukpd:protocol",
            f"Pre-Action Protocol: {name}", "protocol", jurisdiction="gb-eaw",
        )  # fmt: skip
    for match in _CONDUCT.finditer(text):
        yield _Found(
            *match.span(), "ukpd:cpr/pre-action-conduct", "ukpd:cpr/pre-action-conduct",
            "Practice Direction: Pre-Action Conduct and Protocols", "practice-direction",
            jurisdiction="gb-eaw",
        )  # fmt: skip
    for match in _NAMED.finditer(text):
        work, title = (
            ("ukpd:cpr/insolvency", "Practice Direction: Insolvency Proceedings")
            if match["insolvency"]
            else ("ukpd:crimpr", "Criminal Practice Directions")
        )
        yield _Found(*match.span(), work, work, title, "practice-direction", jurisdiction="gb-eaw")


# -- FCA Handbook -------------------------------------------------------------------------------

_CLEAR_CODES = (
    "PRIN SYSC COCON FINMAR GENPRU IFPRU MIFIDPRU BIPRU INSPRU MIPRU COBS ICOBS MCOB BCOBS CMCOB FPCOB PDCOB CASS "
    "DEPP DISP CONRED CREDS CONC UKLR PERG DTR PRR IPRU-INV"
)
_WEAK_CODES = "COND APER FIT TC GEN FEES MAR PROD ESG SUP COMP COLL FUND REC LR EG"
_CODES = "|".join(sorted((*_CLEAR_CODES.split(), *_WEAK_CODES.split()), key=len, reverse=True))
_WEAK = frozenset(_WEAK_CODES.split())
_PART = r"[0-9]{1,2}[A-Z]{0,2}"
_THIRD = r"[0-9]{1,3}[A-Z]{0,2}?"
_STATUS = r"(?:\s?(?:UK|EU|[RGEDC])(?![A-Za-z]))?"
_PROVISION = (
    rf"{_PART}(?:\.{_PART}(?:\.{_THIRD}{_STATUS})?)?(?:\([0-9A-Za-z]{{1,4}}\)){{0,3}}"
    r"(?![A-Za-z0-9]|\.[0-9])"
)
_HANDBOOK = re.compile(
    rf"(?<![A-Za-z0-9])(?:(?:[Cc]hapters?|[Ss]ections?|[Rr]ules?)\s{{1,2}}(?P<first>{_PROVISION})\s{{1,2}}(?:of|in)\s{{1,2}}(?:the\s{{1,2}})?(?P<code1>{_CODES})(?![A-Za-z0-9])"
    rf"|(?P<code2>{_CODES})\s{{1,2}}(?:(?:[Cc]hapter|[Rr]ules?)\s{{1,2}})?(?P<items>{_PROVISION}))"
)
_HANDBOOK_MORE = re.compile(
    rf"{_JOIN}(?P<item>{_PART}\.{_PART}\.{_THIRD}{_STATUS}(?:\([0-9A-Za-z]{{1,4}}\)){{0,3}})(?![A-Za-z0-9]|\.[0-9])"
)
_HANDBOOK_PARTS = re.compile(
    rf"(?P<chapter>{_PART})(?:\.(?P<section>{_PART})(?:\.(?P<rule>{_THIRD})\s?(?P<status>UK|EU|[RGEDC])?(?=\(|$))?)?(?P<groups>(?:\([0-9A-Za-z]{{1,4}}\))*)$"
)
_FCA = Scanner(
    r"\b(?:FCA|FSA|PRA|FSMA)\b|\bFinancial\s{1,2}(?:Conduct|Services)\s{1,2}Authority\b|\bPrincipal\s{1,2}Firm\b"
)
_PRINCIPLES = Scanner(r"\bPRIN\b|\bPrinciples\s{1,2}for\s{1,2}Businesses\b|\bFCA\b")
_PRINCIPLE = re.compile(
    r"\bPrinciples?\s{1,2}(?P<items>1?[0-9](?:(?:,\s?|\s(?:and|or)\s)1?[0-9]){0,6})(?![0-9A-Za-z]|\.[0-9])"
)
_BOOK_NAMES = (
    (Scanner(r"\b(?:FCA(?:['\u2019]s)?\s{1,2}Handbook|FCA\s{1,2}Rulebook|Handbook\s{1,2}of\s{1,2}Rules\s{1,2}and\s{1,2}Guidance)\b"), "ukfca:handbook", "FCA Handbook", HANDBOOK, False),
    (Scanner(r"\b(?:PRA(?:['\u2019]s)?\s{1,2}Rulebook)\b"), "ukpra:rulebook", "PRA Rulebook", "https://www.prarulebook.co.uk", False),
    (Scanner(r"\b(?:The\s{1,2})?(?:City\s{1,2}Code\s{1,2}on\s{1,2}Takeovers\s{1,2}and\s{1,2}Mergers|(?:UK\s{1,2})?Takeover\s{1,2}Code|City\s{1,2}Code)\b"), "uktakeover:code", "Takeover Code", None, False),
    (Scanner(r"\b(?:(?:UK|FCA)\s{1,2})?Listing\s{1,2}Rules\b"), "ukfca:uklr", "UK Listing Rules", f"{HANDBOOK}/uklr1", True),
    (Scanner(r"\bDisclosure\s{1,2}(?:Guidance|Rules)\s{1,2}and\s{1,2}Transparency\s{1,2}Rules\b"), "ukfca:dtr", "Disclosure Guidance and Transparency Rules", f"{HANDBOOK}/dtr1", False),
    (Scanner(r"\bConduct\s{1,2}of\s{1,2}Business\s{1,2}Sourcebook\b"), "ukfca:cobs", "Conduct of Business Sourcebook", f"{HANDBOOK}/cobs1", False),
    (Scanner(r"\bConsumer\s{1,2}Credit\s{1,2}[Ss]ourcebook\b"), "ukfca:conc", "Consumer Credit sourcebook", f"{HANDBOOK}/conc1", False),
)  # fmt: skip


def _handbook_value(code: str, raw: str) -> tuple[str, Pairs, str, tuple[tuple[str, str], ...]]:
    """Return the id, pinpoint, link and status letter of "4.2.1R(1)" in one sourcebook."""
    parts = _HANDBOOK_PARTS.match("".join(raw.split()))
    assert parts is not None  # noqa: S101
    book = code.lower()
    chapter, section, rule = parts["chapter"], parts["section"], parts["rule"]
    number = ".".join(p for p in (chapter, section, rule) if p)
    groups = _BRACKETS.findall(parts["groups"])
    pinpoint: Pairs = (("rule" if rule else "section" if section else "chapter", number),)
    pinpoint += tuple(zip(("paragraph", "subparagraph", "point"), groups, strict=False))
    page = f"{HANDBOOK}/{book}{chapter.lower()}"
    if section:
        page += f"/{book}{chapter.lower()}s{section.lower()}"
    tail = "/".join((number, *groups))
    fields = (("status", parts["status"]),) if parts["status"] else ()
    return f"ukfca:{book}/{tail}", pinpoint, page, fields


def _handbook(text: str) -> Iterator[_Found]:
    regulator = _FCA.search(text) is not None
    for match in _HANDBOOK.finditer(text):
        code = match["code1"] or match["code2"]
        group = "first" if match["code1"] else "items"
        depth = match[group].partition("(")[0].count(".")
        if not regulator and (code in _WEAK or depth < 2):
            clear = code not in _WEAK and _HANDBOOK_AGAIN.search(text)
            if not clear:
                continue
        start, end, raw = match.start(), match.end(), match[group]
        while True:
            name, pinpoint, page, fields = _handbook_value(code, raw)
            yield _Found(
                start, end, name, f"ukfca:{code.lower()}", code, "handbook",
                pinpoint=pinpoint, url=page, fields=fields,
            )  # fmt: skip
            more = _HANDBOOK_MORE.match(text, end) if group == "items" else None
            if more is None:
                break
            start, end, raw = more.start("item"), more.end(), more["item"]
    if _PRINCIPLES.search(text):
        for match in _PRINCIPLE.finditer(text):
            for index, number in enumerate(re.finditer(r"[0-9]+", match["items"])):
                if not 1 <= int(number[0]) <= 12:
                    continue
                begin = match.start("items")
                yield _Found(
                    begin + number.start() if index else match.start(), begin + number.end(),
                    f"ukfca:prin/2.1.1/principle-{number[0]}", "ukfca:prin",
                    "Principles for Businesses", "principle", "relative",
                    (("rule", "2.1.1"), ("principle", number[0])),
                    f"{HANDBOOK}/prin2/prin2s1", score=0.75,
                )  # fmt: skip


_HANDBOOK_AGAIN = re.compile(
    rf"\b(?:{'|'.join(_CLEAR_CODES.split())})\s{{1,2}}[0-9]{{1,2}}[A-Z]{{0,2}}\.[0-9]{{1,2}}[A-Z]?\.[0-9]{{1,3}}[A-Z]?[RGE]\b"
)
"""A rule with its letter shows that the codes in this document are the FCA's."""

# -- PRA Rulebook and Takeover Code ----------------------------------------------------------------

_RULE_NUMBER = r"[0-9]{1,2}[A-Z]?(?:\.[0-9]{1,3}[A-Z]?){0,2}(?:\([0-9A-Za-z]{1,4}\)){0,3}(?![0-9A-Za-z]|\.[0-9])"
_PRA_PART = r"(?P<{name}>[A-Z][A-Za-z-]+(?:\s{{1,2}}(?:(?:and|of|for|to|in)\s{{1,2}})?[A-Z][A-Za-z-]+){{0,6}})\s{{1,2}}Part"
_PRA_FIRST = re.compile(
    rf"\b[Rr]ules?\s{{1,2}}(?P<number>{_RULE_NUMBER})\s{{1,2}}(?:of|in)\s{{1,2}}the\s{{1,2}}{_PRA_PART.format(name='part')}(?:\s{{1,2}}of\s{{1,2}}the\s{{1,2}}(?:PRA\s{{1,2}})?Rulebook)?\b"
)
_PRA_LAST = re.compile(
    rf"\b{_PRA_PART.format(name='part')}(?:\s{{1,2}}of\s{{1,2}}the\s{{1,2}}(?:PRA\s{{1,2}})?Rulebook)?(?:,?\s{{1,2}}(?:at\s{{1,2}})?[Rr]ules?\s{{1,2}}|\s{{1,2}})(?P<number>{_RULE_NUMBER})"
)
_PRA_WHOLE = re.compile(
    rf"\b{_PRA_PART.format(name='part')}\s{{1,2}}of\s{{1,2}}the\s{{1,2}}(?:PRA\s{{1,2}})?Rulebook\b"
)
_FUNDAMENTAL = re.compile(r"\bFundamental\s{1,2}Rules?\s{1,2}(?P<number>[1-8])(?![0-9.])")
_PRA = Scanner(r"\bPRA\b|\bPrudential\s{1,2}Regulation\s{1,2}Authority\b")

_CODE_NAME = r"(?:City\s{1,2}Code\s{1,2}on\s{1,2}Takeovers\s{1,2}and\s{1,2}Mergers|(?:UK\s{1,2})?Takeover\s{1,2}Code|City\s{1,2}Code)"
_TAKEOVERS = Scanner(
    rf"\b{_CODE_NAME}\b|\bPanel\s{{1,2}}on\s{{1,2}}Takeovers\b|\bTakeover\s{{1,2}}Panel\b"
)
_CODE_ALIAS = re.compile(
    rf"{_CODE_NAME}[^\"\u201c.;]{{0,60}}[\"\u201c](?:the\s{{1,2}})?(?:[A-Z][a-z]+\s)?Code[\"\u201d]|[\"\u201c](?:the\s{{1,2}})?Code[\"\u201d]\s{{0,2}}(?:means|:|=)?\s{{0,2}}(?:the\s{{1,2}})?{_CODE_NAME}"
)
_CODE_RULE = re.compile(
    rf"\b(?:Rules?|rules?)\s{{1,2}}(?P<items>{_RULE_NUMBER}(?:{_JOIN}{_RULE_NUMBER}){{0,8}})(?:\s{{1,2}}(?:of|in|to|under)\s{{1,2}}the\s{{1,2}}(?:(?P<full>{_CODE_NAME})|(?P<alias>Code))\b)?"
)
_CODE_FIRST = re.compile(
    rf"\b(?P<full>{_CODE_NAME}),?\s{{1,2}}(?:[Rr]ules?\s{{1,2}})(?P<items>{_RULE_NUMBER}(?:{_JOIN}{_RULE_NUMBER}){{0,8}})"
)
_RULE_ITEM = re.compile(_RULE_NUMBER)
_OF_OTHER = re.compile(r"\s{1,3}(?:of|in|to|under)\s{1,3}(?:the|this|that|these|those|its|[A-Z])\b")
_OTHER_RULES = re.compile(
    r"\bCPR\b|\bProcedure\s{1,2}Rules\b|\bInsolvency\b[^.\n]{0,40}\bRules\b|\bRule\s{1,2}144A?\b|\bPRA\b|\bAIM\s{1,2}Rules\b"
)
_LAST_CODE_RULE = 38


def _pra(text: str) -> Iterator[_Found]:
    if not _PRA.search(text):
        return
    site = "https://www.prarulebook.co.uk"
    for pattern in (_PRA_FIRST, _PRA_LAST, _PRA_WHOLE):
        for match in pattern.finditer(text):
            part = " ".join(match["part"].split()).removeprefix("The ")
            start = match.start() + (match[0].startswith("The ") and 4)
            work = f"ukpra:{_slug(part)}"
            raw = match["number"] if pattern is not _PRA_WHOLE else ""
            tail = "/".join((raw.partition("(")[0], *_BRACKETS.findall(raw))) if raw else ""
            yield _Found(
                start, match.end(), f"{work}/{tail}" if tail else work, work,
                f"PRA Rulebook: {part}", "pra-rulebook", "full" if "Rulebook" in match[0] else "relative",
                _pairs("rule", raw) if raw else (), site, score=0.85,
            )  # fmt: skip
    for match in _FUNDAMENTAL.finditer(text):
        yield _Found(
            *match.span(), f"ukpra:fundamental-rules/2.{match['number']}", "ukpra:fundamental-rules",
            "PRA Rulebook: Fundamental Rules", "pra-rulebook", "named",
            (("rule", f"2.{match['number']}"),), site,
        )  # fmt: skip


def _takeover(text: str) -> Iterator[_Found]:
    if not _TAKEOVERS.search(text):
        return
    alias = _CODE_ALIAS.search(text) is not None
    alone = _OTHER_RULES.search(text) is None
    for match in (*_CODE_FIRST.finditer(text), *_CODE_RULE.finditer(text)):
        named = "full" if match["full"] else "short"
        if not match["full"]:
            other = match.groupdict().get("alias")
            if other and not alias:
                continue
            if not other:
                if not alone or _OF_OTHER.match(text, match.end()):
                    continue
                named = "relative"
        begin, stop = match.span("items")
        items = list(_RULE_ITEM.finditer(text, begin, stop))
        for index, item in enumerate(items):
            number = item[0].partition("(")[0]
            if int(re.match(r"[0-9]+", number)[0]) > _LAST_CODE_RULE:  # type: ignore[index]
                break
            tail = "/".join((number, *_BRACKETS.findall(item[0])))
            yield _Found(
                item.start() if index else match.start(),
                match.end() if index == len(items) - 1 else item.end(),
                f"uktakeover:{tail}", "uktakeover:code", "Takeover Code", "takeover-code", named,
                _pairs("rule", item[0]), score=0.9 if named != "relative" else 0.6,
            )  # fmt: skip


_NEW_LISTING = 2024


def _books(text: str, british: bool) -> Iterator[_Found]:
    for pattern, work, title, url, shared in _BOOK_NAMES:
        for match in pattern.finditer(text):
            if shared and not british and not match[0].startswith(("UK", "FCA")):
                continue
            start = match.start() + (4 if match[0].startswith("The ") else 0)
            if work == "ukfca:uklr" and (latest_date(text) or _NEW_LISTING) < _NEW_LISTING:
                # The UK Listing Rules replaced the Listing Rules in July 2024.
                yield _Found(
                    start, match.end(), "ukfca:lr", "ukfca:lr", "Listing Rules", "rule-book",
                    score=0.85,
                )  # fmt: skip
                continue
            yield _Found(start, match.end(), work, work, title, "rule-book", url=url, score=0.85)


class UKRuleBooks:
    """Finds Practice Directions, pre-action protocols and the rules of UK regulators."""

    spec = ExtractorSpec(
        id="uk.rulebooks",
        version="1.1.0",
        kinds=frozenset({"citation.rule"}),
        locales=frozenset({"en"}),
    )

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:
        """Yield one candidate for each rule, or for each book named without one."""
        closed = closed_up(view.text)
        return closed.restore(self._find(closed.text, context.locale))

    def _find(self, text: str, locale: str) -> Iterator[Candidate]:
        country = land(text, locale)
        british = country == "gb" or (country is None and BRITISH.search(text) is not None)
        found = [
            *_directions(text, british), *_protocols(text), *_handbook(text),
            *_pra(text), *_takeover(text), *_books(text, british),
        ]  # fmt: skip
        end = 0
        for item in sorted(found, key=lambda f: (f.start, -f.end)):
            if item.start < end:
                continue
            end = item.end
            yield Candidate(
                kind="citation.rule",
                start=item.start,
                end=item.end,
                value=ReferenceValue(
                    jurisdiction=item.jurisdiction,
                    form=item.form,  # type: ignore[arg-type]
                    id=item.id,
                    work_id=item.work,
                    pinpoint=item.pinpoint,
                    title=item.title,
                    url=item.url,
                    fields=item.fields,
                ),
                raw_score=item.score,
                rule_id=item.rule,
            )
