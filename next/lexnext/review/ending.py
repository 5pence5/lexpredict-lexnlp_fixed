# ruff: noqa: RUF001
"""Checks on time: how the contract goes on, how it ends, and what silence costs."""

from __future__ import annotations

import re
from collections.abc import Iterator
from decimal import Decimal
from typing import Final

from lexnext._durations import duration_text, notice_text, renewal_limit_text
from lexnext.core.model import Extraction
from lexnext.core.values import DurationValue
from lexnext.extractors.keyfacts.notice import opens_window

from .contract import EVERYONE, Contract, Sentence, rx
from .model import Point

_IN_DAYS: Final = {"day": 1, "week": 7, "month": 30, "quarter": 91, "year": 365}


def lengths(contract: Contract, start: int, end: int) -> list[tuple[int, int, DurationValue]]:
    """Return the lengths of time in a range, with their positions."""
    return [
        (e.start, e.end, e.value)
        for e in contract.result.within(start, end)
        if e.kind == "duration" and isinstance(e.value, DurationValue)
    ]


def days(value: DurationValue) -> float:
    """Return about how many days a length of time is."""
    size = _IN_DAYS.get(value.unit, 0)
    return float(value.count) * size * (1.4 if value.business else 1)


def said(value: DurationValue) -> str:
    """Return a length of time in plain words."""
    if value.count == Decimal("0.5") and not value.business:
        return f"half a {value.unit}"
    return duration_text(value)


# -- renewal ------------------------------------------------------------------------

_IT: Final = (
    r"(?:(?:this|the|such|said)\s+(?:\w+\s+){0,3}?(?:agreement|contract|term|licen[cs]e|lease"
    r"|appointment|engagement|subscription|arrangement)|it|term)"
)
_RENEWS: Final = rx(
    rf"""\bautomatic(?:ally)?\s+(?:be\s+)?(?:\w+\s+){{0,3}}?(?:renew\w*|exten(?:d|ds|ded
        |sions?)|continu\w+|roll\w*)\b
    |\b(?:renew(?:s|ed)?|extend(?:s|ed)?|continues?)\s+(?:\w+\s+){{0,3}}?automatically\b
        |\brenew(?:s|ed)?\s+tacitly\b
    |\b{_IT}\b[^.;]{{0,120}}?\b(?:shall|will)\s+(?:\w+\s+){{0,3}}?(?:renew|be\s+renewed
        |be\s+extended|extend|continue)\b[^.;]{{0,120}}?\b(?:successive|additional|further
        |year[\s-]to[\s-]year|month[\s-]to[\s-]month
        |from\s+year\s+to\s+year)\b(?=.{{0,400}}?\bunless\b.{{0,200}}?\bnoti)
    |\bunless\b.{{0,300}}?\bnoti\w+\b.{{0,300}}?\b{_IT}\b[^.;]{{0,80}}?\b(?:shall
        |will)\s+(?:\w+\s+){{0,3}}?(?:renew|be\s+renewed|be\s+extended|extend|continue)\b"""
)
_NOT_THE_TERM: Final = rx(
    r"""\b(?:letters?\s+of\s+credit|insurance|polic(?:y|ies)|domain|registrations?|patents?
        |trade\s?marks?|purchase\s+order|commercial\s+paper|time\s+to|deadline
        |delivery\s+date|closing\s+date|cure\s+period|options?\s+to|force\s+majeure
        |suspen\w+|(?:such|support|restricted|standstill)\s+period)\b"""
)
_BY_CHOICE: Final = rx(
    r"""\b(?:shall|will|does|do)\s+not\s+(?:be\s+)?(?:automatically|renew)
        |\bnot\s+(?:be\s+)?automatic|\bno\s+automatic
    |\b(?:mutual\w*\s+(?:\w+\s+)?agree\w*|agreed?\s+(?:in\s+writing|by\s+(?:the\s+
        |both\s+)?parties)|if\s+(?:both|the)\s+parties\s+(?:\w+\s+)?agree
        |mutual\s+(?:written\s+)?consent|specifically\s+approved|(?:has|have)\s+the\s+meaning)\b"""
)
_FOR_CAUSE: Final = rx(r"\bwith\s+cause\b|\bfor\s+cause\b|(?<!than\s)\b(?:breach|default)")
_ITSELF: Final = rx(rf"\b{_IT}\b|^\W*(?:\w+\W+){{0,3}}?renewal\b")
_BEFORE: Final = rx(
    r"\b(?:before|prior\s+to|preceding|in\s+advance\s+of|prior\s+written\s+notice"
    r"|advance\s+(?:written\s+)?notice|notice)\b"
)
_STOP: Final = rx(r"\bnoti\w+|\bterminat\w+|\bcancel\w*|\belects?\b|\bunless\b")
_A_TERM: Final = rx(
    r"\W*(?:additional\s+|successive\s+|renewal\s+|extension\s+)*(?:terms?"
    r"|periods?|basis|extensions?|renewals?|each|thereafter)\b"
)
_AGAIN: Final = rx(
    r"\b(?:terms?|periods?|basis|extensions?|renewals?)\b|\beach\b|\bat\s+a\s+time\b"
)


_ONCE: Final = rx(r"\ban?\s+(?:(?:single|one-time)\s+)?(?:additional|further)\s+(?:term|period)\b")


def _renewal_fact(
    contract: Contract, kind: str, sentence: Sentence, following: Sentence | None = None
) -> Extraction[object] | None:
    """Use a key fact only for the sentence under review or the next notice clause."""
    end = following.end if following else sentence.end
    return next(
        (e for e in contract.result.of_kind(kind) if e.start < end and e.end > sentence.start),
        None,
    )


def _renewal_length(
    contract: Contract,
    sentence: Sentence,
    begin: int,
    notice: DurationValue | None,
    rule: Extraction[object] | None,
) -> tuple[DurationValue | None, str]:
    """Describe the length of each renewal separately from their maximum number."""
    if rule and (limit := renewal_limit_text(rule)):
        size = getattr(rule.value, "length", None)
        if size is None:
            return None, f" {limit}"
        unit = " each" if getattr(rule.value, "repeats", False) else ""
        return size, f" {limit}, for {said(size)}{unit},"
    size = _again(contract, sentence, begin, notice)
    if size is None:
        return None, ""
    if _ONCE.search(sentence.text):
        return size, f" once, for {said(size)},"
    return size, f" for {said(size)} at a time"


def renewal(contract: Contract) -> Iterator[Point]:
    """Find a contract that renews by itself, and how early someone must say no."""
    for sentence, match in contract.having(_RENEWS):
        text = sentence.text
        rule = _renewal_fact(contract, "contract.renewal", sentence)
        if rule and getattr(rule.value, "how", None) != "automatic":
            continue
        if _NOT_THE_TERM.search(match[0]) or (not rule and _BY_CHOICE.search(text)):
            continue
        lead = text[max(0, match.start() - 80) : match.start()]
        if _NOT_THE_TERM.search(lead) or not _ITSELF.search(
            text, max(0, match.start() - 200), match.end()
        ):
            continue
        following = contract.sentence_after(sentence)
        period = _renewal_fact(contract, "contract.renewal_notice", sentence, following)
        doubt = rule.attribute("doubt") if rule else None
        used: tuple[Sentence, ...] = (sentence,)
        notice: DurationValue | None
        if period and (isinstance(period.value, DurationValue) or period.attribute("doubt")):
            notice = period.value if isinstance(period.value, DurationValue) else None
            doubt = period.attribute("doubt") or period.attribute("date_doubt") or doubt
            if following and period.start >= following.start:
                used = (sentence, following)
        else:
            notice = _notice(contract, sentence)
        if (
            notice is None
            and not doubt
            and following is not None
            and _STOP.search(following.text)
            and not _FOR_CAUSE.search(following.text)
        ):
            notice = _notice(contract, following)
            used = (sentence, following) if notice else used
        size, each = _renewal_length(
            contract, sentence, sentence.start + match.start(), notice, rule
        )
        conditional = re.search(
            r"\b(?:provided|if|in\s+the\s+event)\b[^.;]{0,60}\b(?:achiev\w+|receiv\w+"
            r"|exceeds?|meets?|met|satisf\w+|complied|complies|at\s+least\s+\W?\d)\b",
            text,
            re.I,
        )
        quotes = [contract.quote_around(sentence, *match.span())]
        if len(used) > 1:
            quotes.append(contract.quote(used[1].start, used[1].end))
        if doubt:
            dates = period and period.attribute("date_doubt") == doubt
            check = "date order" if dates else "periods"
            title = f"Renews by itself. Check the {check} before setting a reminder."
            why = f"Check the renewal clause because {doubt}."
            weight = 78
        elif notice is not None:
            early = days(notice)
            when = notice_text(period) if period else said(notice)
            title = f"Renews by itself{each} unless someone gives notice {when} before the end."
            why = "Put the last day for notice in a calendar. After it, the contract runs on."
            weight = 78 if early >= 60 or (size and days(size) > 370) else 68
        else:
            title = f"Renews by itself{each.rstrip(',')}."
            why = "No last day for saying no was found beside it. Look for how to stop the renewal."
            weight = 72
        yield Point(
            check="renewal",
            group="time",
            title=title,
            why=why,
            quotes=tuple(quotes),
            sure=not doubt and not conditional and not contract.attachment_at(sentence.start),
            weight=weight,
        )
        return


def _notice(contract: Contract, sentence: Sentence) -> DurationValue | None:
    """Return how long before the end notice must be given."""
    for start, end, value in lengths(contract, sentence.start, sentence.end):
        after = contract.text[end : min(sentence.end, end + 60)]
        # "periods of one year unless a party gives notice": the notice has a length of its own.
        after = re.split(r"\b(?:unless|provided|except)\b", after, maxsplit=1, flags=re.I)[0]
        before = contract.text[max(sentence.start, start - 200) : start]
        if _A_TERM.match(after) or opens_window(before, len(before)):
            continue  # "for one (1) year periods, unless notice is given ..."
        if _BEFORE.search(after) and (_STOP.search(before) or _STOP.search(after)):
            return value
    return None


def _again(
    contract: Contract, sentence: Sentence, begin: int, notice: DurationValue | None
) -> DurationValue | None:
    """Return how long each renewal lasts."""
    for start, end, value in lengths(contract, begin, sentence.end):
        if value is notice or value.unit not in {"month", "year", "quarter", "week"}:
            continue
        if _BEFORE.match(contract.text[end : end + 12].strip()):
            continue
        near = contract.text[max(begin, start - 60) : min(sentence.end, end + 40)]
        if _AGAIN.search(near):
            return value
    return None


# -- ending it without a reason --------------------------------------------------------

_ENDS_IT: Final = rx(
    r"""\b(?:terminate|cancel|withdraw\s+from|end)\b(?:\s+(?:or\s+\w+
        |\(\w+\)))?\s+(?:\w+\s+){0,2}?(?:this|(?:the|its|his(?:/her)?|her
        |your|(?:executive|employee)['’]s)\s+(?:\w+\s+){0,3}?(?:agreement|contract|licen[cs]e|lease|tenancy|engagement
        |appointment|employment|services|arrangement|relationship|consultant|executive
        |employee)|employment)\b
    |\b(?:agreement|contract|licen[cs]e|lease|engagement|employment|appointment
        |term)\b[^.;]{0,80}?\b(?:may|can|shall|will)\s+(?:also\s+)?be\s+(?:earlier\s+)?(?:terminated
        |cancell?ed|ended|terminable)\b"""
)
_NO_REASON: Final = rx(
    r"""\b(?:for\s+(?:its\s+|their\s+)?(?:own\s+)?convenience|without\s+cause
        |for\s+any\s+(?:or\s+no\s+)?reason|for\s+any\s+reason\s+or\s+(?:for\s+)?no\s+reason
        |with\s+or\s+without\s+cause|at\s+will|for\s+no\s+reason
    |(?:in|at)\s+(?:its|his|her|their)\s+(?:sole|absolute
        |own)\s+(?:and\s+\w+\s+)?(?:discretion|option)|without\s+(?:giving\s+)?(?:any\s+)?reasons?
        |at\s+any\s+time)\b"""
)
_WITH_REASON: Final = rx(
    r"""\b(?:breach\w*|default\w*|insolven\w*|bankrupt\w*|for\s+cause|if(?!\s+terminat)
        |for\s+(?!any\b|no\b)[\w,\s]{3,80}?\breasons|any\s+of\s+the\s+following
        |following\s+reasons|in\s+the\s+event|upon\s+(?:the\s+)?(?:occurrence|failure|sale
        |change)|fails?|failure|force\s+majeure|change\s+(?:of|in)\s+control|because
        |on\s+the\s+(?:basis|grounds?)
        |should\s+(?:the|either|any)|following\s+(?:a|any|the)|after\s+(?:a
        |any)\s+(?:material|breach)|as\s+a\s+result|condemn\w*|destroy\w*|damage\w*
        |unless)\b"""
)
_NOT_ALL: Final = rx(
    r"""\b(?:work\s+orders?|statements?\s+of\s+work|purchase\s+orders?|sow|sublicen\w+
        |sub-?\s?(?:servic|contract|distribut|licens)\w*|services?\s+(?:in|to)
        |in\s+(?:whole\s+or\s+)?part|products?|access|trial|participation|major\s+account
        |consent|merger\s+agreement|separation\s+agreement|survive\w*)\b"""
)


_CLEAR_CUT: Final = rx(
    r"""\b(?:convenience|without\s+cause|any\s+(?:or\s+no\s+)?reason|no\s+reason|at\s+will
        |without\s+(?:giving\s+)?(?:any\s+)?reasons?)\b"""
)
_FOR_BREACH: Final = rx(
    r"""\b(?:breach\w*|default\w*|insolven\w*|bankrupt\w*|for\s+[“"']?cause
        |(?<!or\s)with\s+[“"']?cause)\b"""
)
_NOTICE: Final = re.compile(
    r"(?:['’]s\b)?[\s)'’*]*(?:(?:prior|previous|advance|written)[\s,]+){0,3}notice\b", re.I
)


def _notice_given(contract: Contract, sentence: Sentence) -> DurationValue | None:
    """Return the length of "thirty days' prior written notice"."""
    for _, end, value in lengths(contract, sentence.start, sentence.end):
        if _NOTICE.match(contract.text, end, sentence.end):
            return value
    return None


_AT_WILL: Final = rx(
    r"""\bat-?\s?will\s+(?:employ\w+|basis)|\b(?:employment|be)\s+(?:\w+\s+){0,6}?at-?\s?will\b
        |\bnot\s+(?:be\s+)?obligat\w+|\bnothing\s+(?:\w+\s+){0,3}(?:in|contained)\b
        |\b(?:terminate|end)\s+this\s+(?:proxy|power|appointment|authority|subscription)\b
        |\b(?:no|not|nor|neither)\b[^.;]{0,120}?\b(?:right|guarantee|promise)\s+(?:to|of)\s+(?:\w+\s+)?
            (?:continu\w+|be\s+(?:\w+\s+)?(?:employed|retained)|remain\w*|employment)\b"""
)
"""Employment that either side may leave, a reminder that nothing changes, or a mere part."""

_MAY_RESIGN: Final = rx(
    r"""\b(?:may|can|right\s+to|entitled\s+to|free\s+to)\s+(?:\w+\s+){0,4}?resign\b
        |\bresign\w*\s+(?:\w+\s+){0,4}?(?:for\s+any\s+reason|at\s+any\s+time
        |(?:without|other\s+than\s+for)\s+[“"]?good\s+reason)\b
        |\bvoluntar(?:y|ily)\s+(?:resign\w*|terminat\w*)\b|\bwithout\s+[“"]?good\s+reason\b"""
)
"""An employee who may resign can leave too, whatever the clause on dismissal says."""


def _needs_no_reason(contract: Contract, sentence: Sentence) -> bool:
    text = sentence.text
    if _AT_WILL.search(text):
        return False
    if _NO_REASON.search(text):
        # "Either party may at any time end it for breach" says when, not why.
        return bool(_CLEAR_CUT.search(text)) or not _FOR_BREACH.search(text)
    # "The Supplier may terminate this Agreement on 90 days' notice", and nothing about why.
    return (
        len(text) < 450
        and not _WITH_REASON.search(text)
        and _notice_given(contract, sentence) is not None
    )


_TELLS_THE_END: Final = rx(
    r"""\b(?:shall|will|may|must)\s+(?:\w+\s+)?(?:give|provide|send|serve|deliver)\b[^.;]{0,60}?
        \bnotice\s+of\s+(?:the\s+|such\s+|its\s+|any\s+)?termination\b"""
)


def ending_for_one(contract: Contract) -> Iterator[Point]:
    """Find a right to end the contract without a reason that only one side has."""
    found: list[tuple[Sentence, re.Match[str], frozenset[str], bool]] = []
    for sentence, match in contract.having(_ENDS_IT):
        if contract.attachment_at(sentence.start) or not _needs_no_reason(contract, sentence):
            continue
        text = sentence.text
        who = _who_ends(contract, sentence, match)
        clear = not _WITH_REASON.search(text) and not _NOT_ALL.search(text) and len(text) < 700
        clear = (
            clear and re.search(r"\b(?:may|can|right|entitled|option)\b", text, re.I) is not None
        )
        found.append((sentence, match, who, clear))
    if not found or any(not who or EVERYONE in who for _, _, who, _ in found):
        return
    whom = frozenset[str]().union(*(who for _, _, who, _ in found))
    if len(whom) != 1 or len(contract.party_ids) < 2 or _MAY_RESIGN.search(contract.text):
        return
    for sentence, match in contract.having(_TELLS_THE_END):
        if contract.meant(sentence.start, sentence.start + match.start()) - whom:
            return  # the other side gives notice of an end too, so it has a way out
    best = next((f for f in found if f[3]), None)
    if best is None:
        return
    sentence, match, _, _ = best
    name = contract.name(next(iter(whom)))
    notice = _notice_given(contract, sentence)
    ending = "’" if notice and said(notice).endswith("s") else "’s"
    how = f" on {said(notice)}{ending} notice" if notice else ""
    yield Point(
        check="termination_one_sided",
        group="one_sided",
        title=f"Only {name} can end the contract without a reason{how}.",
        why="No such right was found for the other side, which may be bound for the full term.",
        quotes=(contract.quote_around(sentence, *match.span()),),
        weight=82,
        party=name,
    )


def _who_ends(contract: Contract, sentence: Sentence, match: re.Match[str]) -> frozenset[str]:
    at, end = sentence.start + match.start(), sentence.start + match.end()
    if re.search(r"\bbe\s+(?:earlier\s+)?\w+(?:ed|able)$", match[0], re.I):
        by = re.compile(r"\s+(?:[\w']+\s+){0,12}?by\s+", re.I).match(
            contract.text, end, sentence.end
        )
        if by and re.match(r"(?:either|any|each|both)\b", contract.text[by.end() :], re.I):
            return frozenset({EVERYONE})
        if by:
            return contract.first_meant(by.end(), min(sentence.end, by.end() + 60))
        return frozenset()
    may = [
        m.start()
        for m in re.finditer(
            r"\b(?:may|shall|can|has|have|is)\b", sentence.text[: match.start()], re.I
        )
    ]
    stop = sentence.start + may[-1] if may else at
    if re.search(
        r"\b(?:both|either|each)\b|\byou\s+(?:and|or)\b", sentence.text[: match.start()], re.I
    ):
        return frozenset({EVERYONE})  # "both you and the Company have the right to ..."
    return contract.last_meant(max(sentence.start, stop - 160), stop) or contract.last_meant(
        sentence.start, at
    )


# -- what silence costs ----------------------------------------------------------------

_DEEMED: Final = rx(
    r"""\b(?:shall|will|is|are|be)\s+(?:\w+\s+){0,2}?(?:deemed|considered
        |conclusively\s+presumed)\s+(?:to\s+(?:have\s+(?:been\s+)?
        |be\s+)?)?(?:\w+\s+){0,3}?(?P<what>accept(?:ed|ance)|approv(?:ed|al)|waiv(?:ed|er)
        |consent(?:ed)?|agreed)\b"""
)
_SILENT: Final = rx(
    r"""\b(?:fails?|failure|does\s+not|do\s+not|did\s+not|unless
        |no\s+(?:\w+\s+)?(?:objection|response|notice|written)|absence|without|if\s+not
        |not\s+(?:\w+\s+)?(?:notif\w+|reject\w*|object\w*|respond\w*|receiv\w+))\b"""
)
_WHAT: Final = {
    "accept": "acceptance",
    "approv": "approval",
    "waiv": "giving up the right",
    "consen": "consent",
    "agreed": "agreement",
}


def silence(contract: Contract) -> Iterator[Point]:
    """Find a few days of silence that count as a yes."""
    best: tuple[float, Sentence, re.Match[str], DurationValue | None] | None = None
    for sentence, match in contract.having(_DEEMED):
        if not _SILENT.search(sentence.text):
            continue
        near = [
            v
            for s, e, v in lengths(contract, sentence.start, sentence.end)
            if re.search(
                r"\b(?:within|after|period|than|for|of|in)\s*(?:\w+\s*){0,3}$",
                contract.text[max(sentence.start, s - 40) : s],
                re.I,
            )
            and 0 < days(v) <= 31
            and not re.match(r"['’]?s?\W+(?:\w+\W+){0,3}notice", contract.text[e : e + 30], re.I)
        ]
        if near and (best is None or days(near[0]) < best[0]):
            # With two lengths in one sentence, it is not clear which one counts.
            best = (days(near[0]), sentence, match, near[0] if len(set(near)) == 1 else None)
    if best is None:
        return
    size, sentence, match, value = best
    means = next(v for k, v in _WHAT.items() if match["what"].lower().startswith(k))
    yield Point(
        check="silence",
        group="time",
        title=f"Saying nothing for {said(value)} counts as {means}."
        if value
        else f"Missing a deadline counts as {means}.",
        why="Make sure that whoever receives such documents knows how little time there is.",
        quotes=(contract.quote_around(sentence, *match.span()),),
        weight=72 if size <= 10 else 60,
    )


_CLAIM: Final = rx(
    r"""\b(?:no|neither|not|any|every)\b[^.;]{0,200}?\b(?:action|claims?|suit|proceedings?
        |cause\s+of\s+action|arbitration)\b[^.;]{0,260}?
    \b(?:brought|bring|commenced?|asserted|filed|instituted|made|barred
        |begun)\b[^.;]{0,160}?\b(?:more\s+than|after|within|later\s+than|unless)\b"""
)
_CAUSE: Final = rx(
    r"\b(?:accru\w+|arose|aris\w+|occurr\w+|cause\s+of\s+action|event|discover\w*"
    r"|facts?|becomes?\s+known|knew)\b"
)


def claims_cut_off(contract: Contract) -> Iterator[Point]:
    """Find a time after which nobody can sue any more."""
    for sentence, match in contract.having(_CLAIM):
        if re.search(
            r"\b(?:insur\w+|indemnif\w+|warrant(?:y|ies)|tax|invoice|audit|representations?)\b",
            sentence.text,
            re.I,
        ):
            continue
        for start, end, value in lengths(contract, sentence.start + match.start(), sentence.end):
            near = contract.text[max(sentence.start, start - 30) : min(sentence.end, end + 120)]
            if not (90 <= days(value) <= 740 and _CAUSE.search(near)):
                continue
            if not re.search(
                r"\b(?:more\s+than|within|after|later\s+than)\b",
                contract.text[max(0, start - 30) : start],
                re.I,
            ):
                continue
            yield Point(
                check="claims_cut_off",
                group="time",
                title=f"Claims are lost after {said(value)}.",
                why="The law usually gives longer. Some places do not allow this.",
                quotes=(contract.quote_around(sentence, *match.span()),),
                weight=70,
            )
            return


# -- bans that go on after the end -------------------------------------------------------

_BAN: Final = rx(
    r"""\b(?:shall|will|may|agrees?|covenants?|undertakes?)\b[^.;]{0,300}?\b(?:not|neither
        |nor|refrain)\b[^;]{0,700}?\b(?P<what>compet(?:e|es|ing|itive|ition)|solicit(?:s|ed
        |ing)?|hire|employ|entice|induce)\b"""
)
_AFTERWARDS: Final = rx(
    r"""^\W*(?:\w+\W+){0,4}?(?:after|following|from|thereafter
        |subsequent\s+to)\b(?:\W+\w+){0,6}?\W+(?:terminat\w+|expir\w+|end|cessation
        |date\s+(?:of|on\s+which)|leaves?|ceases?|thereof|hereof)|^\W*thereafter\b"""
)


def bans_after_the_end(contract: Contract) -> Iterator[Point]:
    """Find a ban on competing or hiring that lasts a year or more after the end."""
    longest: tuple[float, Sentence, re.Match[str], DurationValue] | None = None
    for sentence, match in contract.having(_BAN):
        if re.search(r"\bprox(?:y|ies)\b|\bvot(?:e|ing)\b", sentence.text, re.I):
            continue
        for _, end, value in lengths(contract, sentence.start, sentence.end):
            if days(value) < 360 or not _AFTERWARDS.search(
                contract.text[end : min(sentence.end, end + 110)]
            ):
                continue
            if longest is None or days(value) > longest[0]:
                longest = (days(value), sentence, match, value)
    if longest is None:
        return
    size, sentence, match, value = longest
    who = contract.last_meant(sentence.start, sentence.start + match.start())
    if re.search(r"\byou\b", sentence.text[: match.end()], re.I):
        who = frozenset()
    elif not who:
        who = contract.first_meant(
            sentence.start + match.start(), sentence.start + match.start("what")
        )
    names = [contract.name(p) for p in sorted(who) if p != EVERYONE]
    whom = (
        names[0] if len(names) == 1 and EVERYONE not in who else "Each side" if who else "Someone"
    )
    compete = match["what"].lower().startswith("compet")
    act = "compete" if compete else "take on or approach certain people"
    yield Point(
        check="ban_after_end",
        group="time",
        title=f"{whom} may not {act} for {said(value)} after the end.",
        why="A ban like this outlives the contract. How far it can be enforced depends on the law.",
        quotes=(contract.quote_around(sentence, *match.span()),),
        sure=bool(who),
        weight=min(85, 62 + int(size // 365) * 4 + (6 if compete else 0)),
    )
