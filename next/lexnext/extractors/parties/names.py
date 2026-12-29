# SPDX-License-Identifier: MIT
# ruff: noqa: E501, PLR0915, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading one party name from a known starting point."""

from __future__ import annotations

import re

from .legal_forms import FORM_RE, GOVERNMENT_RE, OPEN_FORMS, ORG_WORDS
from .places import PLACE

_WORD = re.compile(r"[^\s,;:()\[\]\"“”]+")
_JOINERS = frozenset(
    [
        "of",
        "ofthe",
        "the",
        "for",
        "de",
        "del",
        "la",
        "le",
        "du",
        "da",
        "von",
        "van",
        "der",
        "den",
        "di",
        "y",
        "e",
        "et",
        "und",
        "to",
        "at",
        "in",
        "on",
    ]
)
_STOP = frozenset(
    [
        "a",
        "an",
        "whose",
        "which",
        "who",
        "having",
        "with",
        "located",
        "situated",
        "incorporated",
        "organized",
        "organised",
        "existing",
        "represented",
        "acting",
        "hereinafter",
        "herein",
        "hereby",
        "is",
        "are",
        "was",
        "dated",
        "effective",
        "as",
        "by",
        "between",
        "among",
        "this",
        "that",
        "these",
        "those",
        "whereas",
        "recitals",
        "witnesseth",
        "background",
        "article",
        "section",
        "agreement",
        "if",
        "each",
        "both",
        "either",
        "any",
        "all",
        "such",
        "our",
        "we",
        "you",
        "page",
        "exhibit",
        "source",
        "schedule",
        "date",
        "title",
        "name",
        "its",
        "his",
        "her",
        "their",
        "party",
        "parties",
        "now",
        "therefore",
        "dear",
        "re",
        "attention",
        "attn",
        "telephone",
        "fax",
        "email",
        "signed",
        "agreed",
        "for",
        "during",
        "following",
        "regardless",
        "notwithstanding",
        "upon",
        "until",
        "provided",
    ]
)
# "Northgate Re Holdings Ltd.", "Cedar All Star Pipeline, L.P."
_WITHIN_NAMES = frozenset(["re", "all", "our", "now", "source", "title", "page"])
_LABEL_NEXT = re.compile(r"\s{0,3},?\s?\((?:the\s)?[\"“]")
# "Bo (Robert) Lee"
_GIVEN = re.compile(r"\([A-Z][a-z]{1,11}\)\s(?=[A-Z][\w'’\-]+\s?[,(])")
_PERSON_TITLE = re.compile(r"(?:Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Dame|Messrs)\.?\s+")
_SUFFIX = re.compile(
    r",?\s{1,6}(?:Jr|Sr|II|III|IV|Ph\.?\s?D|M\.?\s?D|Esq|CPA|MBA|MBBS|DVM|Pharm\.?D|J\.?D|CFA|DDS|D\.D\.S|D\.O|QC|KC)\b\.?"
)
PERSON_RE = re.compile(
    r"(?:(?:Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Dame)\.?\s+)?[A-ZÀ-Þ][\w'’.\-]{0,30}(?:\s+(?:[A-ZÀ-Þ][\w'’.\-]{0,30}|\([A-Z][\w.'’\-]*\)|[\"“][A-Z]\w+[\"”]|de|del|la|von|van|der|den|di|da|bin|al)){1,4}"
    r"(?:,?\s+(?:Jr|Sr|II|III|IV|Ph\.?\s?D|M\.?\s?D|Esq|CPA|D\.O)\b\.?(?:,?\s+(?:Ph\.?\s?D|M\.?\s?D)\.?)?)?"
)
BLANK_RE = re.compile(
    r"<<[^<>\n]{1,40}>>(?:\s<<[^<>\n]{1,40}>>)?|«[^«»\n]{1,40}»(?:\s«[^«»\n]{1,40}»)?|\[[\s*●•_.\-–—X]*\]|\[\*+\]|\*{3,}|_{3,}|…{2,}|X{3,}(?![\w-])|\[(?:name|insert|company|party|customer|supplier)[^\]]{0,40}\]"
    r"|\[(?:[a-z]+\s){1,3}name\]",
    re.I,
)


_INCORPORATED = re.compile(r"(?i)\b(?:inc|corp|llc|ltd|limited|l\.?p|l\.l\.c|plc)\.?$")
# "Harbor Auto Lease Trust 2024-A"
_SERIES = re.compile(r"\s+\d{4}-[A-Z\d]{1,3}\b(?!-)$")
_CITY_BANK = re.compile(r",\s[A-Z][A-Za-z.]+(?:\s[A-Z][a-z]+)?,\s+(?=N\.?\s?A\b)")
_NICKNAME = re.compile(r"[\"“][A-Z][a-z]+[\"”]\s+(?=[A-Z][a-z]+)")


_COMPANY_OF = re.compile(
    r"(?i:of)\s(?:(?i:the)\s)?[A-Z][\w'’\-]+(?:\s[A-Z][\w'’\-]+)?(?=\s*,\s*(?i:an?)\s+(?i:\w+\s+)?(?i:corporation|company|partnership)\b)"
)


def _starts_name(token: str) -> bool:
    if token[0].isupper():
        return True
    if token[0].isdigit():
        return not re.fullmatch(r"\d{4,}(?:-\d+)?", token)
    # Brands such as "iVillage", "e-centives", "theglobe.com" and "eFashion".
    return bool(
        re.match(
            r"[a-z]{1,2}-?[A-Z]|d['’][A-Z]|[a-z]-[a-z]|[a-z]+\.(?:com|net|org|io)\b|(?:[a-z]\.){2,}|[a-z]+[A-Z]",
            token,
        )
    )


def has_form(name: str) -> bool:
    """Tell whether a name ends in a company ending ("Inc.", "GmbH")."""
    if series := _SERIES.search(name):
        return bool(re.search(r"(?i)\btrust$", name[: series.start()]))
    return any(
        m.end() == len(name) and m.start() > 0 and not name[m.start() - 1].isalnum()
        for m in FORM_RE.finditer(name)
    )


def longer_name_end(text: str, end: int, surface: str) -> int | None:
    """Find where another company's name ends ("Acme" in "Acme Holdings, Inc.")."""
    if has_form(surface):
        return None
    ahead = re.match(r"\s+(?:(?:[A-Z][\w\-]*|&),?\s+){1,3}", text[end : end + 60])
    if ahead:
        for gap in re.finditer(r"\S\s+", ahead[0]):
            if form := FORM_RE.match(text, end + gap.end()):
                return form.end()
    return None


def looks_organisational(name: str) -> bool:
    """Tell whether a name reads as an organisation and not a person."""
    words = re.findall(r"[a-z&]+", name.lower())
    return (
        has_form(name)
        or "&" in words
        or any(w in ORG_WORDS for w in words)
        or bool(GOVERNMENT_RE.match(name))
        or ".com" in name.lower()
    )


def _form_at(text: str, pos: int, limit: int) -> int | None:
    match = FORM_RE.match(text, pos, limit)
    return match.end() if match else None


def _skip_space(text: str, pos: int, limit: int) -> int:
    while pos < limit and text[pos].isspace():
        pos += 1
    return pos


def _form_ahead(text: str, pos: int, limit: int) -> int | None:
    """Return the end of the next company ending within the same run of name words."""
    count = 0
    while pos < limit and count < 7:
        pos = _skip_space(text, pos, limit)
        if count and text[pos : pos + 1] == ",":
            after = _skip_space(text, pos + 1, limit)
            return _form_at(text, after, limit)
        if count and (end := _form_at(text, pos, limit)):
            return end
        word = _WORD.match(text, pos, limit)
        if not word or not (
            _starts_name(word[0]) or word[0] in _JOINERS or word[0] in {"&", "and"}
        ):
            return None
        pos = word.end()
        count += 1
    return None


def _form_or_trust(text: str, pos: int, limit: int) -> bool:
    return bool(
        re.compile(r"\S+\s+(?:(?:Owner|OWNER|Grantor|GRANTOR)\s+)?(?:Trust|TRUST)\b").match(
            text, pos, limit
        )
    )


_CAP = r"(?!(?:AND|OF|FOR)\b)[A-Z][\w'’\-]*"
_LIST = rf"{_CAP}(?:\s{_CAP}){{0,3}}"
_GAP = r"\s{1,12}"  # a layout can start the next line with spaces
_POLICY = (
    r"(?:Agriculture|Animal|Plant|Business|Borders|Budget|Care|Climate|Communit(?:y|ies)|Culture|Customs|Development|Drugs?|Education|Employment|"
    r"Energy|Environment(?:al)?|Exchange|Families|Firearms|Fisheries|Food|Forestry|Health|Homes|Housing|Human|Immigrant|Immigration|"
    r"Industr(?:y|ial)|Infrastructure|Innovation|Labou?r|Levelling|Local|Media|Mobility|Natural|Net|Pensions|Records|Revenue|"
    r"Rural|Science|Security|Skills|Social|Space|Sport|Standards|Technology|Trade|Transport|Urban|Welfare|Wildlife|Work)"
)
_OFFICE = r"(?:Agency|Authority|Commission|Administration|Service|Services|Section|Division|Bureau|Office|Council|Executive|Inspectorate|Directorate|Branch)"
# "Secretary of State for Digital, Culture, Media and Sport", "Homes and Communities Agency"
_PUBLIC_BODY = re.compile(
    rf"(?i:the\s+)?(?:(?:{_CAP}\s){{0,4}}?(?i:secretary|minister|department|ministry|office|institute|board)\s(?i:of(?:\sstate)?|for)(?i:\sfor)?\s(?i:the\s)?{_LIST}(?:,{_GAP}{_LIST}){{0,4}},?{_GAP}(?i:and|&){_GAP}(?=(?i:{_POLICY})\b){_LIST}"
    rf"|{_CAP}(?:\s{_CAP})?\s(?i:and)\s(?=(?i:{_POLICY}|employee|consumer|public)\b)(?:{_CAP}\s){{1,3}}(?i:{_OFFICE})\b)"
)
# "the Health and Safety Executive", "Office of Rail and Road (ORR)": one body, not two.
_JOINED_BODY = re.compile(
    rf"(?:{_CAP}\s){{1,3}}(?i:and)\s(?:{_CAP}\s){{1,3}}(?i:{_OFFICE}|Union|Association|Federation|Society|Guild)\b"
    rf"|(?i:office|department|ministry|institute)\s(?i:of|for)\s{_CAP}(?:\s{_CAP})?\s(?i:and)\s{_CAP}(?:\s{_CAP})?(?=\s*(?:[(,.\n]|(?i:in|for|concerning|regarding|relating)\b))"
)
# Countries with "and" in their names.
_LAND_AND = re.compile(
    r"(?i:governments?|republic|state|kingdom)\s+(?i:of)\s+(?i:the\s+)?(?i:united\s+kingdom\s+of\s+great\s+britain\s+and\s+(?:northern\s+)?ireland"
    r"|(?:(?:republic|state|federation)\s+of\s+)?(?:trinidad\s+and\s+tobago|antigua\s+and\s+barbuda|bosnia\s+and\s+herzegovina|"
    r"(?:saint|st\.?)\s+kitts\s+and\s+nevis|sao\s+tome\s+and\s+principe))\b"
)
_NAMED_BODY = re.compile(
    r"(?i:the\s+)?(?i:(?:(?:his|her)\s+majesty,?\s+(?:the\s+)?(?:king|queen)|sovereign|crown|(?:king|queen))\s+in\s+right\s+of\s+(?:the\s+)?)(?:(?i:(?:state|province|commonwealth)\s+of\s+))?[A-Z][A-Za-z]+(?:\s(?!(?i:and|acting)\b)[A-Z][A-Za-z]+){0,2}"
    r"|(?i:the\s+)?(?i:(?:lords\s+)?commissioners\s+(?:for|of)\s+)?(?i:(?:his|her)\s+majesty['’]?s?\s+|hm\s+)(?:(?i:revenue\s+(?:and|&)\s+customs|treasury)\b"
    r"|(?i:government)\s+(?i:in|of)\s+(?i:the\s+)?(?:(?i:commonwealth|dominion|republic|union|kingdom)\s+(?i:of)\s+(?i:the\s+)?)?[A-Z][A-Za-z]+(?:\s(?!(?i:and)\b)[A-Z][A-Za-z]+){0,3})"
)
# "The Corporation of the Town of Eastmere"
_TOWN_CORPORATION = re.compile(
    rf"(?i:the\s+)?(?i:(?:municipal\s+)?corporation{_GAP}of{_GAP}the{_GAP}(?:united{_GAP})?(?:city|town|townships?|village|count(?:y|ies)|(?:regional{_GAP}|district{_GAP})?municipality|district|borough){_GAP}of){_GAP}{_CAP}(?:[ ]{_CAP}){{0,3}}(?:/{_CAP})?"
    rf"|(?i:the\s+)?(?i:(?:municipal\s+)?corporation{_GAP}of{_GAP}the{_GAP}(?:united{_GAP})?(?:cities|towns|townships|villages|counties|districts|boroughs){_GAP}of){_GAP}{_CAP}(?:[ ]{_CAP}){{0,2}}{_GAP}(?i:and){_GAP}{_CAP}(?:[ ]{_CAP}){{0,2}}"
)
# "Guild of Stage Painters, Riggers and Allied Trades of the Northern Region ("
_TRADES = re.compile(
    rf"(?i:the\s+)?(?:{_CAP}{_GAP}){{0,3}}(?i:guild|institute|council|union|association|society|federation|alliance|department|ministry|corporation|academy|college|brotherhood|league|board|chamber|order){_GAP}"
    rf"(?:(?i:of|for|to){_GAP}(?:(?i:the){_GAP})?)(?:{_CAP}{_GAP}(?i:of|for){_GAP}(?:(?i:the){_GAP})?)?(?P<first>{_LIST}(?P<more>(?:,{_GAP}{_LIST}){{1,5}})?),?{_GAP}(?i:and|&){_GAP}(?P<last>{_LIST})"
    rf"(?P<region>{_GAP}(?i:of|in){_GAP}(?:(?i:the){_GAP})?{_LIST})?(?=\s*(?:\(|,\s*(?:an?\s|\d)|[,.]?\s*\n|\Z))"
)
# "International Bank for Roads and Bridges", "Marlow Fund for Roads, Lakes and Bridges"
_BODY_FOR = re.compile(
    rf"(?i:the\s+)?(?:{_CAP}{_GAP}){{0,4}}(?i:bank|fund|association|union|agency|organi[sz]ation|institute|foundation|council|cent(?:er|re)|society|federation){_GAP}(?i:for){_GAP}(?:(?i:the){_GAP})?{_LIST}(?:(?:,{_GAP}{_LIST}){{1,4}}(?=,?{_GAP}(?i:and|&){_GAP}))?(?P<last>,?{_GAP}(?i:and|&){_GAP}{_LIST})?"
)
_MINISTRY = re.compile(rf"\s+(?i:for)\s+(?:(?i:the)\s+)?{_LIST}")
_OF_DEPARTMENT = re.compile(
    rf"\s+(?i:for|of)\s+(?:(?i:the)\s+)?{_LIST}(?:,\s{_LIST}){{0,3}}(?:,?\s(?i:and)\s{_LIST})?"
)
_OF_PLACE = re.compile(
    rf"(?i:of)\s+(?:(?i:the)\s+)?(?=[A-Z])(?i:{PLACE})(?!\s+(?i:inc|corp|ltd|llc))"
)
_IN_BODY = re.compile(
    r"(?i)\b(?:institute|association|council|society|board|union|federation|ministry|commission|office)\b(?:\s+of\s+[\w\s]+)?$|\b(?:accountants|architects|surveyors|engineers)$"
)
_OF_COUNTRY = re.compile(rf"\s+(?i:of)\s+(?i:(?:the\s+)?{PLACE})\s+(?:{FORM_RE.pattern})")
_BRANCH = re.compile(r",?\s(?:[A-Z][A-Za-z.]+\s){1,3}(?:Branch|BRANCH)\b")
# "Institute of Chartered Accountants in England and Wales"
_IN_NATION = re.compile(
    r"\s+(?i:in|of|for)\s+(?i:the\s+)?(?i:england\s+(?:and|&)\s+wales|england|wales|scotland|northern\s+ireland|ireland|great\s+britain|united\s+kingdom)\b"
)
# "Department of the Interior--National Park Service"
_DASH_UNIT = re.compile(rf"\s?(?:--|—|–)\s?(?:{_CAP}\s){{1,4}}{_OFFICE}\b")
_UNIT = re.compile(
    rf",\s(?:(?:{_CAP}|and|of|for)\s){{1,6}}(?:Division|Section|Bureau|Branch|Directorate)\b"
)


def _public_body(text: str, pos: int, limit: int) -> int | None:
    match = _PUBLIC_BODY.match(text, pos, min(limit, pos + 220))
    if match is None:
        return None
    # "Department of Energy and Trade Winds, Inc." names two parties.
    after = text[match.end() : match.end() + 30]
    return None if FORM_RE.match(after.lstrip(" ,")) or has_form(match[0]) else match.end()


def _joined_body(text: str, start: int, limit: int) -> int | None:
    if land := _LAND_AND.match(text, start, limit):
        return land.end()
    if text.startswith("THE ", start):
        start += 4
    if text[max(0, start - 4) : start].lower().strip() != "the":
        return None  # "Alder and Harbor Agency" can be two parties
    match = _JOINED_BODY.match(text, start, min(limit, start + 160))
    if match is None:
        return None
    left = re.split(r"(?i)\sand\s", match[0])[0]
    own = looks_organisational(left) and not re.match(
        r"(?i)(?:office|department|ministry|institute)\b", left
    )
    return None if own or has_form(match[0]) else match.end()


# A heading above signatures, alone on its line.
_SIGNED = re.compile(r"(?i)(?:signed|agreed|accepted|executed)(?:[ \t]+by)?[ \t]*:?[ \t]*\n")


# "John Example / Manager / Harbour Mills Ltd"
_SIGNER = re.compile(
    r"[A-Z][\w'’.\-]*(?:[ ][A-Z][\w'’.\-]*){1,3}[ \t]*\n[ \t]*(?:[A-Z][a-z]+[ ]){0,2}(?:Manager|Director|President|Secretary|Chairman|Chair|Officer|Mayor|Minister|Treasurer)[ \t]*\n"
)


# "Farriers, Saddlers and Coachbuilders Union, Local 88"
_TRADES_FIRST = re.compile(
    rf"(?i:the\s+)?(?:[A-Z][A-Za-z\-]+[Ss],{_GAP}){{1,5}}[A-Z][A-Za-z\-]+[Ss],?{_GAP}(?i:and|&){_GAP}(?:{_CAP}{_GAP}){{0,2}}[A-Z][A-Za-z\-]+[Ss][’']?{_GAP}(?:{_CAP}{_GAP}){{0,2}}(?i:union|association|federation|guild|brotherhood)\b(?:,?{_GAP}(?i:local)(?:{_GAP}(?i:union))?(?:{_GAP}(?i:no\.?))?{_GAP}\d+)?"
)


def _trades(text: str, start: int, limit: int) -> int | None:
    """Read a body named after several trades: "Institute of Bakers, Millers and Grocers"."""
    if first := _TRADES_FIRST.match(text, start, min(limit, start + 200)):
        return first.end()
    match = _TRADES.match(text, start, min(limit, start + 260))
    if match is None or looks_organisational(match["last"]):
        return None
    if match["more"] is None and not match["last"].lower().endswith("s"):
        return None  # "the Institute of Bakers and Ann Alder"
    return match.end()


def _body_for(text: str, start: int, limit: int) -> int | None:
    match = _BODY_FOR.match(text, start, min(limit, start + 220))
    if match is None:
        return None
    end = match.end()
    if match["last"]:
        # "... for Roads and Harbour Mills Ltd" names two parties.
        right = re.sub(r"(?i)^,?\s*(?:and|&)\s+", "", match["last"])
        if looks_organisational(right) or FORM_RE.match(text[end : end + 30].lstrip(" ,")):
            end = match.start("last")
    return None if FORM_RE.match(text[end : end + 30].lstrip(" ,")) else end


def read_name(text: str, pos: int, limit: int) -> tuple[int, int] | None:
    """Read a party name that starts at ``pos``; return its range, or ``None``."""
    pos = _skip_space(text, pos, limit)
    if _SIGNED.match(text, pos, limit) or _SIGNER.match(text, pos, limit):
        return None
    start = pos + 4 if text.startswith("the ", pos) else pos
    named = _NAMED_BODY.match(text, start, limit)
    end = named.end() if named else _public_body(text, start, limit)
    if end is None and (town := _TOWN_CORPORATION.match(text, start, limit)):
        end = town.end()
    if end is None:
        end = (
            _trades(text, start, limit)
            or _joined_body(text, start, limit)
            or _body_for(text, start, limit)
        )
    span = (start, end) if end else _read_name(text, pos, limit)
    if (
        span
        and re.search(
            r"(?i)\b(?:secretary\s+of\s+state|minister|department|ministry|office)$",
            text[slice(*span)],
        )
        and (field := _MINISTRY.match(text, span[1], limit))
    ):
        if field[0].lower().endswith("department") and (
            rest := _OF_DEPARTMENT.match(text, field.end(), limit)
        ):
            return span[0], rest.end()  # "Secretary of State for the Department for Transport"
        return span[0], field.end()
    if (
        span
        and text[span[0] : span[1]].endswith(" AS")
        and re.match(
            r"\s+(?:REGARDS|FOLLOWS|TO|THE|AN?|REPRESENTED)\b", text[span[1] : span[1] + 14]
        )
    ):
        kept = text[span[0] : span[1] - 2].rstrip(" \t\r\n\v\f\u00a0,")
        return span[0], span[0] + len(kept)  # "... IN IRELAND AS REGARDS THE GATEWAY"
    if span and (
        topic := re.search(
            r"(?<!\band)(?<!\bAND)\s+(?:CONCERNING|REGARDING|RELATING|(?:SIGNED|DONE|DATED)(?=\s*$|\s+(?:AT|ON|IN)\b))",
            text[slice(*span)],
        )
    ):
        return span[0], span[0] + topic.start()
    if span and not end and has_form(text[slice(*span)]):
        office = re.compile(
            r"(?i)(?:\w+\s){0,3}?(?:department|ministry|commonwealth|state|republic|kingdom|government|city|county|town|village|borough|township|parish)\sof\s.*?(?=\sand\s)"
        )
        if two := office.match(text, *span):
            return span[0], two.end()  # "Department of Energy and Trade Winds, Inc."
    if span and (end or GOVERNMENT_RE.match(text[slice(*span)].removeprefix("United States "))):
        end = span[1]
        comma = text.find(",", span[0], end)
        if comma > 0 and not _PUBLIC_BODY.match(text, start, limit) and _UNIT.match(text, comma):
            end = comma
        if dash := _DASH_UNIT.match(text, end, min(limit, end + 90)):
            end = dash.end()
        elif nation := _IN_NATION.match(text, end, limit):
            end = nation.end()
        while unit := _UNIT.match(text, end, min(limit, end + 90)):
            end = unit.end()
        return span[0], end
    if span and re.search(r"(?i)\btrust\s+company$", text[slice(*span)]):
        after = _skip_space(text, span[1], min(limit, span[1] + 60))
        if place := _OF_PLACE.match(text, after, limit):
            span = span[0], place.end()  # "Morgan Guaranty Trust Company of New York"
    if span and _IN_BODY.search(text[slice(*span)]) and (nation := _IN_NATION.match(text, span[1])):
        return (span[0], nation.end()) if nation.end() <= limit else span
    if span and (branch := _BRANCH.match(text, span[1], min(limit, span[1] + 50))):
        return span[0], branch.end()
    return span


def _read_name(text: str, pos: int, limit: int) -> tuple[int, int] | None:
    pos = _skip_space(text, pos, limit)
    if (
        text[pos : pos + 4].lower() == "the "
        and text[pos + 4 : pos + 5].isupper()
        and not text[pos : pos + 3].isupper()
    ) and text[pos] == "t":
        pos += 4
    blank = BLANK_RE.match(text, pos, limit)
    if blank:
        return blank.span()
    start = pos
    title = _PERSON_TITLE.match(text, pos, limit)
    if title:
        pos = title.end()
    end = pos
    words = 0
    formed = False
    while pos < limit and words < 16:
        gap_start = pos
        pos = _skip_space(text, pos, limit)
        gap = text[gap_start:pos]
        if words and ("\n\n" in gap or re.search(r"\n\s*\n", gap)):
            break
        if words and len(gap) >= 4 and not re.fullmatch(r"\s*\n\s*", gap):
            break  # a second column
        if (
            words
            and "\n" in gap
            and not formed
            and re.match(r"\d{1,5}\s+[A-Z][a-z]", text[pos : pos + 9])
        ):
            break  # the address, on the next line
        char = text[pos : pos + 1]
        if words and char in '"“' and (nick := _NICKNAME.match(text, pos, limit)):
            pos = nick.end()  # Timothy "Tim" Reed
            continue
        if char == ",":
            if not formed and (city := _CITY_BANK.match(text, pos, limit)):
                bank = re.compile(r"N\.?\s?A\b\.?").match(text, city.end(), limit)
                if bank:  # "Harbor Bank, Dayton, NA"
                    end = bank.end()
                    break
            after = _skip_space(text, pos + 1, limit)
            form = _form_at(text, after, limit)
            if (
                form
                and not re.match(r"(?i)co\b(?!\.)", text[after:form])
                and not (
                    text[after:form].isalpha()
                    and text[after:form] in {"AS", "SE", "AB"}
                    and text[form : form + 1] == ","
                )
            ):
                end = pos = form
                formed = True
                words += 1
                continue
            suffix = _SUFFIX.match(text, pos, limit)
            if suffix:
                end = pos = suffix.end()
                continue
            partners = re.compile(
                r",\s*(?:[A-Z][\w'’\-]+,?\s+){1,3}?(?:&|and)\s+[A-Z][\w'’\-]+"
            ).match(text, pos, limit)
            if not formed and partners and words <= 2:
                form = _form_at(
                    text,
                    _skip_space(
                        text,
                        partners.end() + (text[partners.end() : partners.end() + 1] == ","),
                        limit,
                    ),
                    limit,
                )
                if form or re.search(r"&\s+(?:Co|CO)", partners[0]):
                    end = pos = form or partners.end() + (
                        text[partners.end() : partners.end() + 1] == "."
                    )
                    formed = bool(form)
                    words += 3
                    continue
            country = re.compile(r",\s*\([A-Z][A-Za-z.& ]{1,25}\)\s*").match(text, pos, limit)
            if country and (form := _form_at(text, country.end(), limit)):
                end = pos = form
                formed = True
                words += 2
                continue
            if GOVERNMENT_RE.match(text[start:end]) and not (
                re.match(r"(?i)united\s+states\s+of\s+america$", text[start:end])
            ):
                place = re.compile(r",\s*[A-Z][A-Za-z]+\b(?:\s[A-Z][a-z]+\b)?(?!\s*\d)").match(
                    text, pos, limit
                )
                if place:
                    end = place.end()
            break
        if char == "(" and words and (given := _GIVEN.match(text, pos, limit)):
            pos = given.end()
            continue
        if char == "(":
            inner = re.compile(
                r"\(\s*(?:[A-Z]|(?:19|20)\d\d\b)[\w.&\- ]{0,30}\)(?!\s+[Aa]n?\s)"
            ).match(text, pos, limit)
            if inner and not formed:
                after = _skip_space(text, inner.end(), limit)
                word = _WORD.match(text, after, limit)
                if _form_at(text, after, limit) or (
                    word and _starts_name(word[0]) and _form_ahead(text, after, limit)
                ):
                    pos = end = inner.end()
                    continue
            break
        if text.startswith("<<", pos):
            closing = text.find(">>", pos, min(limit, pos + 20))
            if closing > 0:
                pos = closing + 2
                continue
        if not char or char in ';:[]"“”)':
            break
        form = _form_at(text, pos, limit) if words else None
        if form and re.match(r"\s+(?:Consolidated|CONSOLIDATED)\b", text[form : form + 14]):
            end = pos = _skip_space(text, form, limit) + len("Consolidated")
            words += 2
            continue
        if form:
            if country := _OF_COUNTRY.match(text, form, limit):
                form = country.end()  # "Alder Corporation of New Zealand Limited"
            opened = text[pos:form].lower() in OPEN_FORMS
            end = pos = form
            words += 1
            formed = True
            if not opened:
                # Only another ending may follow ("Co. Ltd", "LLC").
                after = _skip_space(text, pos, limit)
                if not _form_at(text, after, limit) or after - pos > 2:
                    break
            continue
        word = _WORD.match(text, pos, limit)
        if not word:
            break
        token = word[0]
        bare = token.rstrip(".,'’")
        low = bare.lower()
        if formed and "\n" in gap and _INCORPORATED.search(text[start:end]):
            break  # the next line of a list holds the next company
        if formed:
            if low == "americas" and re.search(r"(?i)trust\s+company\s*$", text[start:pos]):
                pos = end = word.end()  # "Deutsche Bank Trust Company Americas"
                break
            # "Trust Company of America", "Savings Company FSB": go on only when it clearly is one name.
            if low == "of" and (seat := _COMPANY_OF.match(text, pos, limit)):
                end = seat.end()  # "Granite Quarry Company of Millhaven, a corporation"
                break
            if low == "of" and re.match(r"(?i:of)\s+(?:(?i:the)\s+)?[A-Z]", text[pos : pos + 12]):
                pos = word.end()
                continue
            if not (
                _starts_name(token)
                and low not in _STOP
                and _form_ahead(text, end, limit)
                and end - start < 60
            ):
                break
        shouted = token.isupper() and len(token) > 1 and _form_ahead(text, pos, limit) is not None
        if words == 0 and not shouted and (low in _STOP or not _starts_name(token)):
            plain = low not in _STOP and re.match(r"[a-z]\w+$", bare)
            if not plain or not _form_ahead(text, pos, min(limit, pos + 60)):
                return None
        if low in {"and", "&", "+", "/", "-", "–"} and words:
            after = _skip_space(text, word.end(), limit)
            following = _WORD.match(text, after, limit)
            if not following or not _starts_name(following[0]):
                break
            if words > 2 and re.match(r"The\s[A-Z][a-z]", text[after : after + 6]):
                break  # "The Tarn School Board and The Corporation of the Town of Eddle"
            if low == "and" and text[pos:limit].startswith(("and New Jersey", "AND NEW JERSEY")):
                pos = end = pos + len("and New Jersey")
                words += 2
                continue
            if low == "and":
                form_end = _form_ahead(text, after, limit)
                left = text[start:end]
                right = text[after : form_end or after]
                many_left = len(left.split()) >= 2 and not GOVERNMENT_RE.match(left)
                generic = re.fullmatch(
                    r"(?i)(?:sons|life|trust|savings|loan|co|company|associates|partners|health|science|technology|marketing|sales|services|gas|resorts|outlet|stores|retail|systems|exploration|minerals|light|power|electric|engineering)\b.*",
                    right,
                )
                if (
                    not form_end
                    or formed
                    or (many_left and not generic and not looks_organisational(left + " x"))
                ):
                    break
                if many_left and not generic and len(right.split()) > 2:
                    break
            pos = word.end()
            continue
        if low in _JOINERS and words and not (token.isupper() and len(bare) == 1):
            after = _skip_space(text, word.end(), limit)
            following = _WORD.match(text, after, limit)
            if (
                low == "of"
                and token.islower()
                and words > 1
                and text[start:end].isupper()
                and following
                and not following[0].isupper()
            ):
                break  # "ALDER CITY COUNCIL of Alder Town Hall"
            if low in {"in", "on", "at", "to", "for", "e", "y"} and not (
                _form_ahead(text, after, limit)
                and (token[0].islower() or (token.isupper() and text[start:end].isupper()))
            ):
                break
            if (
                not following
                or following[0][0].isdigit()
                or not (_starts_name(following[0]) or following[0] in _JOINERS)
            ):
                break
            pos = word.end()
            continue
        inside = (
            low in _WITHIN_NAMES
            and token[0].isupper()
            and (_form_ahead(text, pos, limit) or _LABEL_NEXT.match(text, word.end(), limit))
        )
        if words and low in _STOP and not token.isupper() and not inside:
            break
        if words and low in {
            "whereas",
            "acting",
            "recitals",
            "witnesseth",
            "hereinafter",
            "whose",
            "having",
            "located",
            "with",
            "dated",
        }:
            break
        if words and re.match(r"\d{4}-[A-Z\d]{1,3}$", token) and _form_or_trust(text, pos, limit):
            pos = word.end()  # "Harbor Receivables 2031-4 Owner Trust"
            continue
        if not _starts_name(token):
            if words == 0 or (token[0].islower() and re.search(r"\.\w", token)):
                pass
            elif (
                words == 1
                and len(token) < 12
                and re.match(rf",?\s+(?:{FORM_RE.pattern})", text[word.end() : word.end() + 30])
            ):
                pass  # "2seventy bio, Inc."
            elif (
                text[start].islower()
                and "\n" not in gap
                and re.match(r"[a-z]{3,}\s?(?:,\s+an?\s|\(\s?[\"“])", text[pos : pos + 40])
            ):
                pass  # brands in small letters: "i-on interactive, a Florida corporation"
            else:
                break
        pos = end = word.end()
        words += 1
        # A full stop after an ordinary word ends the sentence; initials go on.
        if (
            token.endswith(".")
            and len(bare) > 3
            and "." not in bare
            and not re.match(r"(?i)(?:bros|intl|assoc|mfg|univ|dept|pharm|tech|labs|natl)$", bare)
        ) and not _form_at(text, _skip_space(text, pos, limit), limit):
            end -= 1
            break
    if words == 0:
        return None
    if re.search(r"(?i)\btrust$", text[start:end]) and (
        series := re.compile(r"\s{1,3}\d{4}-[A-Z\d]{1,3}\b(?!-)").match(text, end, limit)
    ):
        end = series.end()
    name = text[start:end]
    trimmed = re.sub(r"(?:[\s,;:'’\-–*]|(?<=[a-z]{4})\.)+$", "", name)
    return (start, start + len(trimmed)) if len(trimmed) > 1 else None
