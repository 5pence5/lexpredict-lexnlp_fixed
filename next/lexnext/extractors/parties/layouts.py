# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading parties from the layout: "Seller: Ana Reis", numbered items and lists of states.

Short contracts and treaties often have no company ending and no "between". The place of
a name on the page then says that it is a party.
"""

from __future__ import annotations

import re

from .introduction import (
    _ENTRY,
    _STOP,
    Draft,
    _is_short_form,
    _read_passage,
    _sentence_end_of_list,
    clean,
    kind_of,
)
from .names import BLANK_RE, has_form, looks_organisational, read_name
from .places import COUNTRIES, place_code
from .records import Alias
from .roles import is_role, only_role

_WINDOW = 5000
_ITEM_MARK = r"(?:\(?(?:\d{1,2}|[A-Za-z])[.)][ \t]*)?"
# "Seller: Ana Reis", "1) Supplier ("Seller")" and the name on the next line
_FIELD = re.compile(
    rf"(?m)^[ \t]*{_ITEM_MARK}(?:(?i:the)[ ])?(?P<role>[^\W\d_]+(?:[ ][^\W\d_]+)?)(?:\([a-z]{{1,3}}\))?(?:[ \t]*\([^()\n]{{1,40}}\))?"
    r"[ \t]*(?::[ \t]*(?:\n[ \t]*)?|(?<=\t)|(?<=[A-Z)])[ \t]*\n[ \t]*)(?=[^\W\d_])(?P<value>[^\n]{3,200})$"
)
# People and things that a form names without binding them.
_NO_SIDE = frozenset(
    "individual person user affiliate author team club state city county subsidiary manager "  # noqa: SIM905
    "administrator controller processor firm member operator company executive representative agent "
    "host talent trustee bank fund trust broker owner director provider principal association "
    "corporation partner participant artist parent dealer institution university".split()
)
_LINE_NAME = re.compile(
    r"(?:(?:Mr|Mrs|Ms|Dr|M|Mme)\.?\s)?[^\W\d_][\w.'’&/\-]*(?:[ ](?:(?:of|the|for|and|de|do|da|dos|das|del|la|le|von|van|der|du|des)[ ])*[^\W\d_a-z][\w.'’&/\-]*){0,9}"
)


def label_lines(text: str) -> list[Draft]:
    """Read "Seller: Ana Reis / Buyer: Tom Hale", or each role on a line above its name."""
    drafts: list[Draft] = []
    last = 0
    for match in _FIELD.finditer(text, 0, min(len(text), _WINDOW)):
        role = match["role"]
        if (
            not is_role(role)
            or role.lower() in _NO_SIDE
            or any(a.text.lower() == role.lower() for d in drafts for a in d.aliases)
        ):
            continue
        if drafts and match.start() - last > 700:
            break
        at = match.start("value")
        named = _LINE_NAME.match(text, at, match.end("value"))
        read = read_name(text, at, match.end("value"))
        end = max(named.end() if named else at, read[1] if read else at)
        name = clean(text[at:end]).rstrip(" .,")
        if (
            len(name.split()) < 2
            or BLANK_RE.match(name)
            or only_role(name)
            or text[end : end + 1] == ":"
            or re.match(r"[ ][a-z]+[ ][a-z]+[ ][a-z]", text[end : end + 40])
        ):
            continue
        label = Alias(role, *match.span("role"), True)
        drafts.append(
            Draft(
                name,
                at,
                at + len(text[at:end].rstrip(" .,")),
                kind=kind_of(name, False),
                aliases=[label],
                score=3.0,
            )
        )
        last = match.end()
    return drafts if len(drafts) >= 2 else []


_FIRST = re.compile(r"(?m)^[ \t]*(?P<mark>\(1\)|1[.)]|(?:\d\.){1,3}1|\(a\)|a[.)]|A\.)[ \t]+(?=\S)")
_LABELLED = re.compile(
    r"\((?:[^()\"“”]{0,60}[\"“”‘'])|\b(?:hereinafter|herein|hereafter)\b|\([A-Z][a-z]+\)"
)


_OPENS = re.compile(r"(?i)\b(?:parties|between|among|made\s+by)\b[^.]{0,120}$")


def numbered_items(text: str) -> list[Draft]:
    """Read "(1) Holt Council of 1 High Street ("the Council") (2) Moss Homes ..."."""
    for first in _FIRST.finditer(text, 0, min(len(text), _WINDOW)):
        mark = first["mark"]
        following = (
            mark[:-1] + "2"
            if mark[-1] == "1"
            else mark.replace("1", "2").replace("a", "b").replace("A", "B")
        )
        second = re.compile(rf"(?m)^[ \t]*{re.escape(following)}[ \t]+(?=\S)").search(
            text, first.end(), min(len(text), first.end() + 1200)
        )
        if second is None or not (
            first.start() < 900 or _OPENS.search(text[max(0, first.start() - 250) : first.start()])
        ):
            continue
        stop = re.compile(r"\n[ \t]*\n(?![ \t]*[(\"“])").search(text, second.end())
        end = min(stop.start() if stop else len(text), second.end() + 900)
        if not (
            _LABELLED.search(text, first.end(), second.start())
            and _LABELLED.search(text, second.end(), end)
        ):
            continue
        third = re.compile(
            rf"(?m)^[ \t]*{re.escape(following.replace('2', '3').replace('b', 'c').replace('B', 'C'))}[ \t]+(?=\S)"
        ).search(text, second.end(), min(len(text), second.end() + 1200))
        if third:
            end = max(end, min(len(text), third.end() + 400))
        drafts = [
            d
            for d in _read_passage(text, first.end(), end, 3)
            if has_form(d.name or "")
            or (d.aliases and (d.kind == "government" or not d.name or " " in d.name))
        ]
        if len(drafts) >= 2 and drafts[0].start - first.end() < 15:
            return drafts
    return []


_CAP = r"(?:the\s+)?[A-Z][\w'’\-]*(?:\s[A-Z][\w'’\-]*){0,2}"
# "The Governments of Ghana, Togo and Benin"
_PLURAL = re.compile(
    rf"\b(?i:republics|governments|kingdoms|counties|cities|towns|villages|townships|provinces|states|municipalities)\s+(?i:of)\s+(?P<list>{_CAP}(?:,\s{_CAP}){{0,12}},?\s(?i:and)\s{_CAP})"
    r"(?=[\s,]*(?:\(|(?:have|hereby|agree|hereinafter|being|wishing|desiring)\b|\n))"
)
_SIGN_OR_AMONG = re.compile(
    r"(?i)(?:\b(?:between|among|amongst|parties)\s*:?|\bsign\s+of|\bsigned\s+by)\s*(?:the\s+)?$"
)
_SPLIT = re.compile(r",?\s+(?i:and)\s+(?:the\s+)?|,\s+(?:the\s+)?")
# "France, Italy and Spain (the "Contracting States")"
_COUNTRIES_LISTED = re.compile(
    rf"(?:(?<=\n)|\A)[ \t]*(?P<list>{_CAP}(?:,\s{_CAP}){{0,30}},?\s(?i:and)\s{_CAP})(?=\s*(?:\(|,\s*\n|,?\s(?:have|hereby|agree|hereinafter|being|wishing|desiring|recogni)))"
)
_STATE = r"(?:(?i:independent|federal|democratic|people['’]s|united|islamic)\s)*(?i:republic|kingdom|state|commonwealth|federation|government|principality|grand\s+duchy|sultanate|province|union)\s(?i:of)\s(?:(?i:the)\s)?(?:(?i:republic|kingdom|state|commonwealth|federation|province)\s(?i:of)\s(?:(?i:the)\s)?)?[A-Z][\w'’\-]*(?:[ ](?:d['’])?(?!AND\b)[A-Z][\w'’\-]*){0,2}"
_CROWN = r"(?i:(?:his|her)\s+majesty,?\s+the\s+(?:king|queen)\s+in\s+right\s+of)\s+(?:(?i:the\s+province\s+of)\s+)?[A-Z][\w\-]*(?:\s(?!AND\b)[A-Z][\w\-]*){0,2}"
_STATES = re.compile(
    rf"(?i:\bthe\s+)?(?:{_CROWN}|{_STATE})(?:\s*(?:,|(?:[-–—]\s*)?(?i:\band\b)(?:\s*[-–—])?|;)+\s*(?i:the\s+)?(?:{_CROWN}|{_STATE}))+"
)
_ONE_STATE = re.compile(rf"{_CROWN}|{_STATE}")


def _spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    out, at = [], start
    for gap in _SPLIT.finditer(text, start, end):
        out.append((at, gap.start()))
        at = gap.end()
    return [(a + 4 if text[a : a + 4] == "the " else a, b) for a, b in [*out, (at, end)]]


_ACT_OF_STATES = re.compile(
    r"(?i)\b(?:have|sont|haben|han)\s+(?:hereby\s+)?(?:agreed|convenus|folgendes|convenido|decided|resolved)\b"
)
_STATE_LINE = re.compile(
    r"[ \t]*(?i:(?:the|le|la|les|l['’])\s*)?(?P<name>[A-ZÀ-Þ][\w'’\-]*(?:[ ](?:(?:of|the|and|de|du|des|di|d['’])[ ]?)*[A-ZÀ-Þ][\w'’\-]*){0,7})[ \t]*[,;][ \t]*(?:and|et|AND|ET)?[ \t]*(?=\n)"
)
_STATE_WORD = re.compile(
    r"(?i)\b(?:kingdom|republic|r[ée]publique|royaume|grand[\s-]duch(?:y|[ée])|state|federation|principality|confederation)\b"
)


def _state_lines(text: str, window: int) -> list[tuple[int, int]]:
    """Read "THE KINGDOM OF NORR, / THE REPUBLIC OF TAVIA, / NEWLAND," with one state a line."""
    acts = _ACT_OF_STATES.search(text, 0, window)
    if acts is None:
        return []
    found: list[tuple[int, int]] = []
    for line in re.finditer(r"(?m)^[^\n]+", text[: acts.start()]):
        if match := _STATE_LINE.match(text, line.start(), line.end() + 1):
            found.append(match.span("name"))
    states = sum(
        bool(_STATE_WORD.search(text[a:b]) or text[a:b].lower() in COUNTRIES) for a, b in found
    )
    return found if len(found) >= 2 and states * 2 > len(found) else []


def state_lists(text: str) -> list[Draft]:
    """Read states, provinces or counties that a treaty or compact lists together."""
    window = min(len(text), 4000)
    spans: list[tuple[int, int]] = []
    if match := _PLURAL.search(text, 0, window):
        spans = _spans(text, *match.span("list"))
    if not spans:
        spans = _state_lines(text, window)
    if not spans:
        for match in _COUNTRIES_LISTED.finditer(text, 0, window):
            found = _spans(text, *match.span("list"))
            if all(clean(text[slice(*s)]).lower() in COUNTRIES for s in found):
                spans = found
                break
    for match in () if spans else _STATES.finditer(text, 0, window):
        if _SIGN_OR_AMONG.search(text[max(0, match.start() - 60) : match.start()]):
            spans = [m.span() for m in _ONE_STATE.finditer(text, *match.span())]
            break
    drafts: list[Draft] = []
    for a, b in spans:
        name = clean(text[a:b])
        if all(d.name != name for d in drafts):
            drafts.append(Draft(name, a, b, kind="government", score=3.0, sure=True))
    return drafts if len(drafts) >= 2 else []


_MADE = re.compile(
    r"(?i)\b(?:agreement|contract|lease|deed|memorandum|licen[cs]e|treaty|made|entered|dated|convention|protocol|accord|arrangement)\b"
)


def _is_side(draft: Draft) -> bool:
    """Tell whether a reading has more than a capital letter to say that it is a party."""
    if draft.name is None:
        return True
    if re.search(r"\w{3}\.\s[A-Z]|\d[A-Z]{2}\b", draft.name):
        return False  # the end of an address, and the sentence after it
    if has_form(draft.name) or draft.entity_type:
        return True
    if draft.kind == "government":
        return True
    fitting = [a for a in draft.aliases if a.is_role or _is_short_form(a.text, draft.name)]
    return bool(fitting) and all(a.text.lower() != draft.name.lower() for a in fitting)


_UNDERSIGNED = re.compile(
    r"(?i)\bthe\s+undersigned\s*:\s*(?=\S)|\b(?:entered\s+into|made)\b[^.;\n]{0,60}?\bby\s+(?:the\s+)?(?-i:(?=[A-Z]))"
)


def loose_opening(text: str) -> list[Draft]:
    """Read "between A and B" where neither looks like a company, but both look like parties."""
    window = min(len(text), 2500)
    for entry in (*_ENTRY.finditer(text, 0, window), *_UNDERSIGNED.finditer(text, 0, window)):
        if entry.start() > 1000 and not _MADE.search(text[entry.start() - 150 : entry.start()]):
            continue
        stop = _STOP.search(text, entry.end() + 15, min(len(text), entry.end() + 2000))
        end = stop.start() if stop else min(len(text), entry.end() + 1200)
        end = _sentence_end_of_list(text, entry.end(), end)
        drafts: list[Draft] = []
        for draft in _read_passage(text, entry.end(), end, 2.5):
            if all(d.name is None or d.name != draft.name for d in drafts):
                drafts.append(draft)
        near = drafts and drafts[0].start - entry.end() < 60
        if near and 2 <= len(drafts) <= 6 and all(_is_side(d) for d in drafts):
            return drafts
    return []


_CALLED = re.compile(
    r"\(?\b(?:hereinafter|hereafter|herein)\s(?:(?:only|called|referred\s+to|known|designated|as|the)\s+){0,5}[\"“‘']?(?P<role>[A-Za-z]{4,16})[\"”’']?\s*\)?"
)


def called_pairs(text: str) -> list[Draft]:
    """Read "Halton Mills Limited / herein called the Grantor / and / Rosewood Homes Limited ..."."""
    window = min(len(text), 4000)
    calls = [m for m in _CALLED.finditer(text, 0, window) if is_role(m["role"])]
    drafts: list[Draft] = []
    floor = 0
    for call in calls:
        block = text[max(floor, call.start() - 330) : call.start()].rstrip()
        base = max(floor, call.start() - 330)
        at = base + max((m.end() for m in re.finditer(r"\n[ \t]*\n\s*", block)), default=0)
        while at < call.start():
            line = text.find("\n", at, call.start())
            here = re.compile(r"[ \t]*(?:(?i:and|between)\s*:?\s+)?(?:\(?\w{1,2}[.)]\s+)?").match(
                text, at
            )
            span = read_name(text, here.end() if here else at, call.start())
            name = clean(text[slice(*span)]) if span else ""
            public = kind_of(name, False) == "government"
            if span and (public or looks_organisational(name)) and not only_role(name):
                label = Alias(call["role"], *call.span("role"), True)
                drafts.append(
                    Draft(name, *span, kind=kind_of(name, False), aliases=[label], score=3.0)
                )
                break
            if line < 0:
                break
            at = line + 1
        floor = call.end()
    return drafts if len({d.aliases[0].text.lower() for d in drafts}) >= 2 else []


# "zwischen der Hafenbau GmbH ... und der Seewerk AG", "por una parte, el Instituto ... y, por la otra, el Sindicato"
_ARTICLE = r"(?:(?:der|die|dem|den|das|el|la|los|las|le|les|o|a|il|lo)\s+|l['’]\s*)?"
_FOREIGN_FIRST = re.compile(
    rf"\b(?i:zwischen|entre(?:\s+les\s+soussignés\s*:?)?|(?:por|de)\s+una\s+parte\s*,|tra)\s+(?:\d[.)]\s*)?(?i:{_ARTICLE})(?=[A-ZÀ-Þ])"
)
_FOREIGN_NEXT = re.compile(
    rf"\b(?i:(?:und|y|et|e)\s*,?\s+(?:(?:por|de)\s+la\s+otra(?:\s+parte)?\s*,\s*)?|de\s+otra\s+parte\s*,\s*)(?i:{_ARTICLE})(?=[A-ZÀ-Þ])|\n[ \t]*\d[.)]\s*(?i:{_ARTICLE})(?=[A-ZÀ-Þ])"
)
_FOREIGN_NAME = re.compile(
    r"(?:(?:Dña|Don|Doña|Mme|Mlle|M|Sr|Sra|Herr|Frau)\.?\s)?[A-ZÀ-Þ][\w'’.&\-]*(?:[ ](?:(?:de|del|do|da|dos|das|des|du|la|le|les|los|y|et|e|und|für|der|di|para|pour)[ ]){0,3}(?:l['’]|d['’])?[A-ZÀ-Þ(?!)][\w'’.&\-]*){1,8}"
)
_FOREIGN_LABEL = re.compile(
    r"[^()]{0,160}?(?:\(\s*(?:(?:nachfolgend|im\s+Folgenden|en\s+adelante|ci-après|les?|la|el|der|die)\s*,?\s*){0,3}[\"“„«]?\s*(?P<label>[A-ZÀ-Þ][\w\-]{1,20})\s*[\"”“»]?\s*\)|\ben\s+adelante\s+(?:el|la)\s+(?P<plain>[A-ZÀ-Þ]{4,})"
    r"|,\s(?:als|como|en\s+qualité\s+d(?:e\s+|['’]))\s*(?P<as>\w{4,20})\b)"
)


def foreign_pair(text: str) -> list[Draft]:
    """Read the two sides of a German, French, Spanish or Portuguese opening."""
    first = _FOREIGN_FIRST.search(text, 0, min(len(text), 2500))
    if first is None:
        return []
    end = min(len(text), first.end() + 1500)
    starts = [first.end(), *(m.end() for m in _FOREIGN_NEXT.finditer(text, first.end(), end))]
    drafts: list[Draft] = []
    floor = 0
    for at in starts:
        match = _FOREIGN_NAME.match(text, at, end) if at >= floor else None
        if match is None or only_role(match[0]):
            continue
        read = read_name(text, at, end)
        stop = read[1] if read and has_form(text[slice(*read)]) else match.end()
        name = (
            clean(text[at:stop]).rstrip(" .,")
            if not has_form(text[at:stop])
            else clean(text[at:stop])
        )
        draft = Draft(
            name, at, at + len(text[at:stop].rstrip(" ,")), kind=kind_of(name, False), score=3.0
        )
        following = min([s for s in starts if s > stop] or [end])
        if label := _FOREIGN_LABEL.match(text, stop, following):
            group = next(g for g in ("label", "plain", "as") if label[g])
            draft.aliases.append(Alias(label[group], *label.span(group), is_role(label[group])))
            floor = label.end()
        drafts.append(draft)
        floor = max(floor, stop)
    labelled = sum(bool(d.aliases) or has_form(d.name or "") for d in drafts)
    kept = [
        d
        for d in drafts
        if d.aliases or has_form(d.name or "") or looks_organisational(d.name or "")
    ]
    return kept if len(kept) >= 2 and labelled else []


# "The Ports Office, in exercise of its powers, grants to Harbour FM a licence"
_GRANTS = re.compile(
    r"(?:^|\n)[ \t]*(?i:the\s+)?(?=[A-Z])(?P<head>[^.;\n]{3,260}?),?\s(?:hereby\s)?grants?\sto\s(?:the\s)?(?=[A-Z])(?P<rest>[^.;\n]{3,200}?)\s(?:a|an|the)\s(?:[\w\-]+\s){0,3}(?:licen[cs]e|permit|concession|lease|right)\b"
)


def granted(text: str) -> list[Draft]:
    """Read who grants a licence, and to whom, in one sentence."""
    match = _GRANTS.search(text, 0, min(len(text), 3000))
    if match is None:
        return []
    out = []
    for group in ("head", "rest"):
        span = read_name(text, match.start(group), match.end(group))
        name = clean(text[slice(*span)]) if span else ""
        if not span or is_role(name) or len(name.split()) < 2 or place_code(name):
            return []
        out.append(Draft(name, *span, kind=kind_of(name, False), score=2.5))
    return out


# "Hill Capital Inc. joins in this Lease as surety", "Bluewave Inc. ("Guarantor") guarantees payment"
_JOINS = re.compile(
    r"\s*(?:\(\s*(?:the\s)?[\"“]?(?P<role>[A-Z][a-z]+)[\"”]?\s*\)\s*)?(?:,?\s*(?:hereby\s+)?(?P<joins>joins\s+in\s+(?:signing\s+)?this|guarantees\s+(?:the\s+)?(?:\w+\s+){0,3}(?:payment|performance|obligations)))\b(?P<tail>[^.]{0,160})"
)
_AS_WHOM = re.compile(r"\bas\s+(?:the\s+)?(?P<role>Guarantor|Surety|Co-Tenant|Indemnitor)\b")


def joining_parties(text: str, drafts: list[Draft]) -> list[Draft]:
    """Read who joins a contract in a clause, as guarantor of one side."""
    out: list[Draft] = []
    for verb in re.finditer(r"\b(?:joins\s+in|guarantees)\b", text):
        begin = max(text.rfind(".", 0, verb.start() - 40), verb.start() - 200, 0)
        for start in re.compile(r"(?<![\w.&'’\-])[A-Z][\w]+").finditer(text, begin, verb.start()):
            span = read_name(text, start.start(), len(text))
            name = clean(text[slice(*span)]) if span else ""
            if not span or not has_form(name) or len(name.split()) < 2:
                continue
            joins = _JOINS.match(text, span[1])
            if joins is None or joins.start("joins") != verb.start():
                continue
            if any(d.name and clean(d.name).lower() == name.lower() for d in [*drafts, *out]):
                break
            label = _AS_WHOM.search(text, *joins.span("tail"))
            source = joins if joins["role"] else label
            if source is None or not is_role(source["role"]):
                break
            alias = Alias(source["role"], *source.span("role"), True)
            out.append(Draft(name, *span, kind=kind_of(name, False), aliases=[alias], score=3.0))
            break
    return out
