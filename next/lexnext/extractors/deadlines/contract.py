"""What the contract itself says about counting time.

Three things matter for a due date: how the contract defines a Business Day,
what happens when a due date falls on another day, and which dates its defined
terms stand for ("dated as of March 5, 2020 (the "Effective Date")").
"""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Final, Literal

from lexnext.core.values import DateValue
from lexnext.scanning import Scanner

from .calendars import BusinessCalendar, get_calendar, joint
from .dates import DateMention
from .places import match_places, names_state
from .scan import PeriodItem

type Roll = Literal["next", "previous", "modified_next"]
type RollScope = Literal["payment", "notice", "any"]


@dataclass(frozen=True, slots=True)
class BusinessDayRule:
    """A contract's definition of Business Day, matched to built-in calendars."""

    start: int
    end: int
    term: str
    calendars: tuple[str, ...]
    """Codes that ``get_calendar`` accepts. All of them must be open."""
    unknown_places: tuple[str, ...]
    """Places the definition names that have no built-in calendar."""
    weekend: tuple[int, ...] = (5, 6)
    """Weekdays that are never business days. Monday is 0."""
    notes: tuple[str, ...] = ()
    """What the calendar leaves out of the definition."""

    def calendar(self) -> BusinessCalendar:
        """Return the joint calendar of the places that are known."""
        known = joint(*(get_calendar(code) for code in self.calendars))
        return replace(known, weekend=frozenset(self.weekend))


@dataclass(frozen=True, slots=True)
class RollRule:
    """What happens to a date that is not a Business Day."""

    start: int
    end: int
    roll: Roll
    scope: RollScope
    subject: str | None = None
    """The one date the clause is about, such as "Closing Date". ``None`` for any due date."""
    sets_day: bool = False
    """Whether it also counts from an event: "on the first Business Day after receipt, if"."""


@dataclass(frozen=True, slots=True)
class DeemedReceipt:
    """A clause that sets when a notice counts as given: "five days after mailing"."""

    start: int
    end: int


@dataclass(frozen=True, slots=True)
class DefinedDate:
    """A defined term that stands for a calendar date."""

    start: int
    end: int
    term: str
    date: DateValue
    date_start: int
    date_end: int


@dataclass(frozen=True, slots=True)
class DefinedPeriod:
    """A defined term for a date that is counted from another: "Outside Date"."""

    term: str
    item: PeriodItem


@dataclass(frozen=True, slots=True)
class AgreementDate:
    """The date a contract gives for itself in its opening."""

    mention: DateMention
    effective: bool
    """Whether the contract has effect from that date: "dated as of", "effective on"."""
    made: bool = True
    """Whether the contract is dated or made then. "It becomes effective on 1 May" is not."""
    signed: bool = False
    """Whether it is only the last date beside a signature, because the contract gives no other."""


@dataclass(frozen=True, slots=True)
class ContractTime:
    """Everything the contract says about counting time."""

    business_days: tuple[BusinessDayRule, ...] = ()
    rolls: tuple[RollRule, ...] = ()
    defined_dates: tuple[DefinedDate, ...] = ()
    defined_periods: tuple[DefinedPeriod, ...] = ()
    deemed_receipts: tuple[DeemedReceipt, ...] = ()
    agreement_date: AgreementDate | None = None
    start_date: DateMention | None = None
    """The day a contract starts, when it gives no date of its own."""
    """The date the contract gives for itself in its opening."""

    def in_roll(self, position: int) -> bool:
        """Return whether a position is inside a roll clause, where no deadline is set."""
        return any(rule.start <= position < rule.end and not rule.sets_day for rule in self.rolls)


def names_term(term: str, words: str) -> bool:
    """Return whether the words are just the defined term: "the date of the Closing"."""
    return (
        re.fullmatch(
            rf"(?:the\s+)?(?:date\s+of\s+(?:the\s+)?)?{re.escape(term)}(?:\s+(?:hereof|of\s+this\s+\w+))?",
            words,
            re.IGNORECASE,
        )
        is not None
    )


_THIS_DATE: Final = re.compile(
    r"(?:the\s+)?(?:date\s+(?:hereof|of\s+(?:this\s+|the\s+)?agreement|"
    r"(?:first\s+)?(?:above|set\s+forth|written)[\w\s]*)"
    r"|(?:effective\s+date|date)\s+of\s+this\s+\w+|effective\s+date(?:\s+hereof)?)",
    re.IGNORECASE,
)


def names_this_date(words: str) -> bool:
    """Return whether the words mean the date of the contract: "the date hereof"."""
    return _THIS_DATE.fullmatch(words) is not None


_DEFINITION: Final = re.compile(
    r"[\"“”](?P<term>(?:business|working|banking|trading)\s+days?)[\"“”]\s*(?:\([^)]{0,80}\)\s*)?"
    r"(?:shall\s+mean|means?|refers?\s+to|is\s+defined\s+as|shall\s+refer\s+to|:)\s*",
    re.IGNORECASE,
)
# "each business day that the New York Stock Exchange is open for business ("Business Day")"
_DEFINED_AFTER: Final = re.compile(
    r"\b(?:each|any|a|every)\s+(?:business\s+)?day\s+(?:that|on\s+which|when|other\s+than)\b"
    r"(?P<words>(?:[^.;]|\.(?=\w)){5,350}?)\(\s*(?:each,?\s+)?(?:an?\s+|the\s+)?"
    r"[\"“](?P<term>(?i:business|working|banking|trading)\s+(?i:days?))[\"”]\s*\)",
)
_DEFINITION_END: Final = re.compile(
    r"\.(?=\s+[A-Z\"“(]|\s*$|\s*\n)|;(?!\s*(?:and\s+|or\s+)?\([a-z\d]{1,4}\))(?!\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s*(?:\([A-Z]|,|;|and\b))(?=\s+[A-Z\"“(]|\s*$|\s*\n)"
    r"|\n\s*\n|\n(?=\s*[\"“])"
)
_ABBREVIATED: Final = re.compile(r"\b(?:U\.S|U\.K|U\.S\.A|St|Inc|No|N\.A|[ap]\.m|D\.C)$")

_WEEKDAYS: Final = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY: Final = "|".join(_WEEKDAYS)
_OPEN_RANGE: Final = re.compile(
    rf"\b(?P<first>{_WEEKDAY})s?\s*(?:to|through|thru|-|–|until)\s*(?P<last>{_WEEKDAY})",
    re.IGNORECASE,
)
_INCLUDING: Final = re.compile(
    rf"\bincluding\s+(?:any\s+|a\s+)?(?P<days>(?:(?:{_WEEKDAY})s?(?:\s*,\s*|\s+and\s+|\s+or\s+)?)+)",
    re.IGNORECASE,
)
_NAMED_DAY: Final = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:January|February|March|April|June|July|August|September|October|"
    r"November|December)\b(?:\s+\d{1,2})?|\b(?:Christmas|New\s+Year|Easter|Thanksgiving)\b"
)

_BD: Final = r"(?:business|working|banking)\s+day"
_ROLL_IF: Final = re.compile(
    r"(?=[foiaberdgsm])"  # the first letters possible, which is quick to check
    r"(?:(?:falls?|falling|occurs?|due|is|are|be|ends?|expires?|day|received|delivered|given|sent|made)\s+(?:due\s+)?(?:on\s+)?(?:a\s+day\s+)?(?:(?:that|which)\s+)?"
    rf"(?:is\s+|on\s+)?(?:(?:not\s+(?:on\s+)?a|other\s+than\s+a|not\s+be\s+a)\s+{_BD}|a\s+non-{_BD})"
    r"|(?:on|is)\s+(?:a\s+)?(?:weekend|saturday)[^.;]{0,80}?(?:holiday|sunday|business\s+day))",
    re.IGNORECASE,
)
_OF_THAT: Final = r"\s+(?:immediately\s+|next\s+)?"
_FORWARD: Final = re.compile(
    rf"\b(?:next|following|succeeding|first)\s+(?:(?:succeeding|following|occurring|subsequent)\s+)?"
    rf"(?:day\s+(?:that|which)\s+is\s+an?\s+)?{_BD}(?!{_OF_THAT}(?:before|preceding|prior))"
    rf"|\b{_BD}{_OF_THAT}(?:following|after|succeeding|thereafter)\b",
    re.IGNORECASE,
)
_BACKWARD: Final = re.compile(
    rf"\b(?:preceding|previous|prior)\s+(?:day\s+(?:that|which)\s+is\s+an?\s+)?{_BD}"
    rf"|\b{_BD}{_OF_THAT}(?:before|preceding|prior)\b",
    re.IGNORECASE,
)
_NOT_THIS: Final = re.compile(r"\bnot\b(?!.*\bbut\b)[^,.;]*$", re.IGNORECASE | re.DOTALL)
_UNLESS_MONTH: Final = re.compile(
    r"\bunless\b[^.;]{0,80}\bmonth\b|\bexcept\s+(?:that\s+)?(?:if|where|when)\b[^.;]{0,80}\bmonth\b",
    re.IGNORECASE,
)
_CONVENTION: Final = Scanner(
    r"\b(?:modified\s+following)\s+(?:business\s+day\s+)?(?:convention|adjustment)|\bmodified\s+following\s+business\s+day\b",
    re.IGNORECASE,
)
_ROLL_END: Final = re.compile(r"[.;](?=\s|$)|\n\s*\n")
_CARRIES_ON: Final = re.compile(
    r"[.;]\s+(?:however|provided|but|except|if\s+(?:that|the\s+(?:next|following)))\b[^.;]{0,250}\bmonth\b",
    re.IGNORECASE,
)
_ROLL_SUBJECT: Final = re.compile(
    r"\b(?i:if|where|when|should|in\s+the\s+event(?:\s+that)?)\s+(?:the\s+|any\s+|such\s+|an?\s+)?"
    r"(?P<subject>[A-Z][\w-]+(?:\s+[A-Z][\w-]+){0,3})\s+(?:shall\s+|would\s+|will\s+|should\s+)?(?:otherwise\s+)?$"
)
_ANY_DUE_DATE: Final = re.compile(r"payment|due|performance|business|party", re.IGNORECASE)

_TERM_AFTER: Final = re.compile(
    r"\s*,?\s*(?:\((?:the|this|its|hereinafter|herein|collectively|such\s+date(?:\s+being)?|,|\s|called|referred|to|as|date)*\s*"
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40})[\"“”][^)]{0,40}\)?)"
)
_TERM_BEFORE: Final = re.compile(
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40}(?:Date|Deadline|Closing|Day))[\"“”]\s*"
    r"(?:(?:shall\s+)?(?:mean|be)s?|is|:)\s*(?:on\s+)?$"
)


_TERM_BEFORE_PERIOD: Final = re.compile(
    r"[\"“”](?P<term>[A-Z][\w’' -]{2,40})[\"“”]\s*(?:(?:shall\s+)?(?:mean|be)s?|is|:)\s*"
    r"(?:the\s+)?(?:(?:date|day)\s+)?(?:(?:that|which)\s+is\s+|falling\s+)?(?:the\s+)?$"
)
_NOT_A_DATE_TERM: Final = re.compile(r"Agreement|Contract|Party|Company|Buyer|Seller|Period|Term\b")
_NO_HOLIDAYS: Final = (
    "the definition matches no built-in holiday calendar, so only weekends are skipped"
)
_MAX_CLAUSE: Final = 350


# "This Supply Agreement is entered into as of June 2, 2009", near the top of the contract.
_AGREED_AS_OF: Final = re.compile(
    r"\b(?:dated|made|entered\s+into|executed|effective|is\s+between|restated|agreement|contract)\b"
    r"[^.;]{0,60}?\b(?:as\s+of|effective(?:\s+as\s+(?:of|from)|\s+on|\s+from)?|with\s+effect\s+from)"
    r"\s+(?:the\s+|this\s+)?$"
    r"|\b(?:made|entered\s+into)\s+as\s+(?:the\s+)?$"  # "entered into as May 5, 2014"
    r"|\b(?:become|becomes|is|be|are)\s+effective\s+(?:on|as\s+of|from)\s+(?:the\s+)?$",
    re.IGNORECASE,
)
# ("Birch Media"), effective as of June 1, 1998: after the names of the parties
_AFTER_NAMES: Final = re.compile(
    r"[)\"”]\s*,?\s*(?:(?P<effective>effective\s+(?:as\s+of|on)\s+(?:the\s+|this\s+)?)|(?:on\s+)?this\s+)$",
    re.IGNORECASE,
)
_PAPER: Final = (
    r"(?:agreement|contract|deed|lease|licen[cs]e|letter|amendment|note|guarantee|guaranty|indenture|"
    r"undertaking|charge|warrant|plan|debenture|mandate|instrument|release|waiver|assignment|addendum|"
    r"term\s+sheet|stipulation)"
)
# "THIS DEED is made on 17 December 2004", "Dated 10 June 2009", or a date on a line of its own.
_AGREED_ON: Final = re.compile(
    rf"\b{_PAPER}\b[^.;]{{0,140}}?\b(?:made|entered\s+into(?!\s+force)|executed|signed|dated)\b[^.;]{{0,30}}?"
    r"(?:\b(?:on|this|dated|made|into|from|reference)\s+)(?:the\s+|this\s+)?(?:\d{1,2}\s+day\s+of\s+)?$"
    rf"|\b{_PAPER}\b[^.;]{{0,140}}?\b(?:dated|made|executed)\s+(?:the\s+|this\s+)?$",
    re.IGNORECASE,
)
# "Dated 10 June 2009" where a line starts, or after the wide gap some layouts leave in its place.
_DATED_LINE: Final = re.compile(
    r"(?:^|\n|[^\S\n]{2})[^\S\n]*(?:Dated?|DATED?)\s*(?::|-|of)?\s*(?:the\s+|this\s+)?$"
)
# "Brussels, 17 November 2004", then "Sir," on a letter
_LETTER_FROM: Final = re.compile(r"(?:^|\n)[^\S\n]*[A-Z][\w-]+(?:\s[A-Z][\w-]+)?,?[^\S\n]+$")
_SALUTATION: Final = re.compile(r"\s{1,6}(?:By\s+\w+\s+)?(?:Dear\b|Sirs?\b|Madam\b|Gentlemen\b)")
_LINE_START: Final = re.compile(r"(?:^|\n)[^\S\n]*(?:the[^\S\n]+)?$", re.IGNORECASE)
_OWN: Final = re.compile(rf"\bthis\s+(?:[\w&-]+\s+){{0,6}}?{_PAPER}\b", re.IGNORECASE)
# "the Base Indenture dated", "to the Supply Agreement between A and B dated": another document.
_ANOTHER_NAMED: Final = re.compile(
    r"\b(?i:my|our|your|earlier|offer|side)\s+(?i:(?:\w+\s+)?letter)\s+(?:\w+\s+){0,3}?(?<!as\s)(?:dated|of)\s*(?:the\s*)?$|"
    rf"(?<!\bis\s)\ban?\s+(?i:{_PAPER})\b(?:\s+of\s+\w+){{0,2}}\s+dated\s*(?:the\s*)?$|"
    r"\b(?:varied|amended|supplemented|novated|modified)\s+(?:and\s+\w+\s+)?by\b[^.;]{0,60}\bdated\s*(?:the\s*)?$|"
    rf"\b(?:a|an)\s+(?:[a-z-]+\s+){{1,6}}{_PAPER}\b[^.;]{{0,30}}$|"
    rf"\b(?:the|to|in|under|a|an)\s+(?:[A-Z][\w&-]+\s+(?:(?:and|of|for)\s+)?){{1,5}}(?i:{_PAPER})\b(?:\s+of\s+[A-Z]\w+){{0,3}}(?:\s*\([^)]*\))?"
    r"(?:\s+(?:between|among|with)\b[^;]{0,90}?)?,?\s*(?:dated|entered\s+into|made)?"
    r"\s*(?:as\s+of|on)?\s*(?:the\s*)?$"
)
# 'Addendum to the Supply Agreement (this "Addendum"), dated as of': the contract itself
_OWN_NAMED: Final = re.compile(
    r"\(this\s+[\"“][^\"”()]{3,40}[\"”]\)\s*,?\s*(?:is\s+)?(?:dated|made|entered\s+into)\s+"
    r"(?P<effective>(?:effective\s+)?as\s+of\s+|effective\s+)?(?:the\s+|this\s+)?$",
    re.IGNORECASE,
)
# "(d) Lease: Agreement of Lease, dated", "By Agreement of Lease, dated as of": an older one
_ANOTHER_OLDER: Final = re.compile(
    rf"(?::|(?-i:\bBy))\s+(?:that\s+certain\s+)?(?:[\w-]+\s+){{0,4}}?{_PAPER}\b(?:\s+of\s+\w+)?\s*,?\s*dated"
    r"\s*(?:as\s+of)?\s*(?:the\s*)?$",
    re.IGNORECASE,
)
_THEN_BETWEEN: Final = re.compile(
    r"\s*,?\s*(?:\([^)]{3,40}\)\s*,?\s*)?(?:is\s+)?(?:by\s+and\s+)?(?:between|among)\b",
    re.IGNORECASE,
)
_LINE_END: Final = re.compile(r"[ \t]*(?:\r?\n|$)")
_TOP: Final = 1500
_AFTER_CONTENTS: Final = 40_000
"""A contents page can put "THIS AGREEMENT is dated" far from the start."""
_FORMAL: Final = re.compile(
    r"(?:^|\n)[^\S\n]*(?:THIS|This)\s+(?:[A-Z&-]+\s+){0,6}?"
    r"(?:AGREEMENT|CONTRACT|DEED|LEASE|LICEN[CS]E|GUARANTEE)\b[^.;]{0,120}$"
)
_ANOTHER_ONE: Final = re.compile(
    r"\b(?:defined\s+in|in\s+connection\s+with|schedules?\s+to|certain|reference\s+is\s+made|pursuant\s+to|under\s+the|referred\s+to|original|existing|"
    r"prior|previous(?:ly)?|incorporated\s+by|filed|whereas|"
    r"parties\s+to)\b",
    re.IGNORECASE,
)
_OPENING: Final = 3000
# "Executed this 29th day of August, 2019", at the end of a contract with no date at its start.
# "SIGNED for the Company under a resolution passed on 3 May 2031", "last updated on"
_RESOLVED: Final = re.compile(
    r"\b(?:resolution|passed|adopted|updated)\s{1,4}(?:dated|on|of)\s+(?:the\s+)?$", re.IGNORECASE
)
_SIGNED_ON: Final = re.compile(
    r"(?:(?:(?:^|\n)[^\S\n]*|[.\u201d\"]\s+)"
    r"(?-i:(?:Executed|Signed|Dated|Agreed|Made\s+and\s+executed)|EXECUTED|SIGNED|DATED|AGREED)\b"
    r"|(?-i:\bDONE\s+(?:at|in|AT|IN)|(?<=\n)Done\s+(?:at|in))\b"
    r"|\bin\s+witness\s+(?:whereof|of\s+which)\b)[^.;]{0,170}?"
    r"\b(?:this|on|of|dated|date|executed|signed)[\s:]+(?:the\s+|this\s+)?$"
    r"|[.\u201d\"]\s+(?-i:Dated|DATED)\s*:\s*$"
    rf"|(?:^|\n)[^\S\n]*This\s+{_PAPER}\s+(?:is\s+)?(?:dated|executed|signed)\s+(?:on\s+|as\s+of\s+)?(?:the\s+)?$"
    r"|\bhereby\s+execut\w+\s+this\s+\w+\s+as\s+of\s+(?:the\s+)?$",
    re.IGNORECASE,
)
# "made 3 May 2018 (the Effective Date)"
_CALLED_EFFECTIVE: Final = re.compile(
    r"\s*,?\s*\(\s*(?:the\s+)?[\"“]?(?:Effective|Commencement)\s*Date\b"
)
# "SUPPLY AGREEMENT 23/04/12", a heading on a line of its own
_TITLED: Final = re.compile(
    rf"(?:^|\n)[^\S\n]*(?:(?:Exhibit|EXHIBIT)\s+[\w.()-]{{1,12}}[^\S\n]+)?(?:Page\s+\d+(?:\s+of\s+\d+)?[^\S\n]+)?(?:[A-Z&-]+[^\S\n]+){{0,8}}(?i:{_PAPER})[^\S\n]*[-:,(\u2013]?[^\S\n]*$"
)
_TITLE_END: Final = re.compile(
    r"\)?[ \t]*(?:Page\s+\d+(?:\s+of\s+\d+)?[ \t]*|\d{1,3}[ \t]*)?(?:\r?\n|$)"
)
_THEN_NAMES: Final = re.compile(r"[ \t]+[A-Z][\w&.-]+[ \t]+[A-Z]")
_REPEATED: Final = 3
# "Date: 4/28/2017" beside a signature
_SIGNATURE: Final = re.compile(
    r"/s/|\b(?:By|BY|Name|NAME|Title|TITLE|Its|ITS|Signature|SIGNATURE)\s*:"
)
_BESIDE: Final = re.compile(r"\b(?:Date|DATE|Dated|DATED|Date\s+[Ss]igned)\s*[:.]?[\s_/-]*$")
# "8/20/14", and "Date" on the line under it
_DATE_UNDER: Final = re.compile(
    r"(?:[^\S\n]+[\d/.-]{6,10})?[^\S\n]*\n[^\S\n]*Date(?:[^\S\n]+Date)?[^\S\n]*(?:\n|$)"
)
_SIGNING: Final = 1500
"""How far a date may stand from the signature it belongs to."""


# An order under a master agreement has a date of its own.
_MASTER: Final = re.compile(r"\bmaster\s+(?:\w+\s+){0,3}agreement\b[^.;]{0,60}$", re.IGNORECASE)
_UNDER_A_MASTER: Final = re.compile(
    r"\b(?:call[\s-]?off|work\s+order|order\s+form|statement\s+of\s+work|task\s+order)\b",
    re.IGNORECASE,
)
# "Dated as of" gives the contract's own date. "Becomes effective on" gives only its start.
_MADE: Final = re.compile(
    r"\b(?:dated|made|entered\s+into|executed|is\s+between|restated(?!\s+effective))\b[^.;]{0,60}$",
    re.IGNORECASE,
)
_EXECUTING: Final = re.compile(r"\bexecut\w+\s+this\s+\w+\s+as\s+of\s+(?:the\s+)?$", re.IGNORECASE)
_STARTS_ON: Final = re.compile(
    rf"\b(?:this|the)\s+(?:(?!the\b|this\b)[\w-]+\s+){{0,3}}?(?:{_PAPER}|term|appointment|employment|tenancy)\s+"
    r"(?:(?:shall|will|is\s+to|is\s+deemed\s+to(?:\s+have)?)\s+)?(?:commence|start|begin|take\s+effect|run)(?:s|d)?\s+"
    r"(?:on|from|with\s+effect\s+from)(?:\s+and\s+including)?\s+(?:the\s+)?$"
    rf"|\b(?:this|the|these|present)\s+(?:(?!the\b|this\b)[\w-]+\s+){{0,3}}?(?:{_PAPER}|memorandum(?:\s+of\s+understanding)?|"
    r"directions|arrangement|franchise|indemnity|venture)\b[^.;]{0,60}?\s+"
    r"(?:(?:shall|will)\s+)?(?:(?:be\s+in|comes?\s+into|enters?\s+into)\s+(?:full\s+)?(?:force|effect|operation)(?:\s+and\s+effect)?|"
    r"(?:is|be)\s+effective|applies|apply|have\s+effect|has\s+effect)\s+"
    r"(?:commencing\s+)?(?:on|as\s+of|from|as\s+from|with\s+effect\s+from)\s+(?:the\s+)?$"
    rf"|\b(?:term|duration|period)\s+of\s+(?:this|the)\s+(?:[\w-]+\s+){{0,2}}?(?:{_PAPER}|franchise|venture|arrangement)\b[^.;]{{0,60}}?,?\s+"
    r"(?:commencing|beginning|starting|(?:will|shall)\s+(?:commence|begin|start)|is)\s+(?:on|from)?\s*(?:the\s+)?$"
    r"|\beffective\s+date\s+of\s+(?:this|the)\s+[\w\s]{2,30}?(?:shall\s+be|will\s+be|is)\s+(?:the\s+)?$"
    rf"|\b(?:this|the)\s+(?:[\w-]+\s+){{0,3}}?{_PAPER}\s+(?:is|shall\s+be|becomes?)\s+effective\s+on\s+the\s+day\s+of\s+$"
    rf"|(?:^|[.\n])\s*It\s+(?:shall|will)\s+(?:be\s+effective|commence|start|begin|take\s+effect)\s+(?:on|from|as\s+of|upon)\s+(?:the\s+)?$"
    rf"|\bterm\s+of\s+(?:this|the)\s+(?:[\w-]+\s+){{0,2}}?{_PAPER}\b[^.;]{{0,60}}?\b(?:shall|will)\s+(?:commence|begin|start)\s+upon\s+$"
    r"|[\"“](?:Effective|Commencement|Start)\s+Date[\"”]\s+(?:shall\s+)?(?:means?|be)\s+(?:the\s+)?(?:[\d:]{1,5}\s*[ap]\.?m\.?,?\s+(?:[\w']+\s+){0,4}on\s+)?$"
    r"|(?:^|\n|[^\S\n]{3})[^\S\n]*(?:\([a-z\d]\)\s*)?(?-i:Effective\s+Date|EFFECTIVE\s+DATE|Commencement\s+Date|Start\s+Date|Contract\s+[Ss]tart)\s*:\s*$",
    re.IGNORECASE,
)


# "This Agreement shall be effective from the date first above written"
_STARTS_WHEN_MADE: Final = re.compile(
    rf"\b(?:this|the)\s+(?:[\w-]+\s+){{0,3}}?{_PAPER}\s+(?:(?:shall|will)\s+)?(?:be(?:come)?\s+|is\s+|becomes\s+)?"
    r"(?:effective|commences?|begins?|takes?\s+effect|(?:enters?|comes?)\s+into\s+(?:force|effect))\s+(?:on|upon|from|as\s+of|as\s+from)\s+"
    r"(?:(?:its\s+)?(?:execution|signature|signing)\b|(?:the\s+)?date\s+(?:hereof|of\s+(?:its\s+|the\s+)?(?:execution|signature|signing|this\s+\w+)|"
    r"(?:first\s+)?(?:above|set\s+forth|stated|written)))"
    r"|\b(?:Effective|Commencement)\s+Date[\"”]?\s+(?:shall\s+)?(?:means?|be)\s+the\s+date\s+of\s+(?:this|the)\s+\w+\s*[;.,]",
    re.IGNORECASE,
)


def _start_date(text: str, dates: Sequence[DateMention]) -> DateMention | None:
    """Return the day the contract starts, as in "This Agreement commences on 1 May 2020"."""
    for mention in dates:
        if (
            mention.value is not None
            and plain_date(mention.value) is not None
            and _STARTS_ON.search(text, max(0, mention.start - 120), mention.start)
        ):
            return mention
    return None


def _agreement_date(text: str, dates: Sequence[DateMention]) -> AgreementDate | None:
    for mention in dates:
        if mention.start > _AFTER_CONTENTS:
            break
        if mention.value is None or plain_date(mention.value) is None:
            continue
        before = text[max(0, mention.start - 220) : mention.start]
        if mention.start > _OPENING and not _FORMAL.search(before):
            continue
        own = list(_OWN.finditer(before))
        near = before[own[-1].start() :] if own else before[-160:]
        if _MASTER.search(near) and _UNDER_A_MASTER.search(text, 0, _TOP):
            continue
        if mention.start < _TOP and (named := _OWN_NAMED.search(before)):
            return AgreementDate(mention, effective=named["effective"] is not None)
        if _ANOTHER_ONE.search(near) or _ANOTHER_NAMED.search(near) or _ANOTHER_OLDER.search(near):
            continue
        if _AGREED_AS_OF.search(near):
            made = (  # "effective as of 1 July 2005 between A and B" is the date it gives itself
                _MADE.search(near)
                or _EXECUTING.search(before)
                or (mention.start < _TOP and _THEN_BETWEEN.match(text, mention.end))
            )
            return AgreementDate(mention, effective=True, made=bool(made))
        if mention.start < _TOP and (names := _AFTER_NAMES.search(before)):
            return AgreementDate(mention, effective=names["effective"] is not None)
        top = mention.start < _TOP
        alone = (
            _LINE_START.search(before)
            and _LINE_END.match(text, mention.end)
            and re.search(r"[A-Za-z]{3}", text[mention.start : mention.end])
        )
        titled = _TITLED.search(before) and (
            _TITLE_END.match(text, mention.end)
            or (before.rstrip().isupper() and _THEN_NAMES.match(text, mention.end))
        )
        beside = _BESIDE.search(before) and _SIGNATURE.search(text, 0, mention.start)
        letter = _LETTER_FROM.search(before) and _SALUTATION.match(text, mention.end)
        if _AGREED_ON.search(near) or (
            top and (alone or titled or letter or (_DATED_LINE.search(before) and not beside))
        ):
            called = _CALLED_EFFECTIVE.match(text, mention.end) is not None
            return AgreementDate(mention, effective=called)
    for mention in dates:
        if mention.value is None or plain_date(mention.value) is None:
            continue
        before = text[max(0, mention.start - 220) : mention.start]
        if (
            _SIGNED_ON.search(before)
            and not _ANOTHER_NAMED.search(before)
            and not _RESOLVED.search(before)
        ):
            return AgreementDate(mention, effective=False)
        if (
            (title := _TITLED.search(before))
            and _TITLE_END.match(text, mention.end)
            and text.count(title[0].strip() + " " + text[mention.start : mention.end]) >= _REPEATED
        ):
            return AgreementDate(mention, effective=False)  # the heading of every page
    return _last_signed(text, dates)


def _last_signed(text: str, dates: Sequence[DateMention]) -> AgreementDate | None:
    """Return the last of the dates beside signatures. A contract is made when all have signed."""
    signed: list[tuple[date, DateMention]] = []
    for mention in dates:
        day = plain_date(mention.value) if mention.value else None
        if day is None or (signed and mention.start - signed[-1][1].end > _SIGNING):
            continue
        beside = _BESIDE.search(
            text, max(0, mention.start - 90), mention.start
        ) or _DATE_UNDER.match(text, mention.end)
        # the second column of a table: "7/14/11   7/18/11"
        second = signed and not text[signed[-1][1].end : mention.start].strip()
        if (beside or second) and _SIGNATURE.search(
            text, max(0, mention.start - _SIGNING), mention.start
        ):
            signed.append((day, mention))
    if not signed:
        return None
    return AgreementDate(max(signed, key=lambda s: s[0])[1], effective=False, signed=True)


def _definition_end(text: str, start: int) -> int:
    end = min(len(text), start + 900)
    for match in _DEFINITION_END.finditer(text, start, end):
        if not _ABBREVIATED.search(text, start, match.start()):
            end = match.start()
            break
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _weekend(words: str) -> tuple[int, ...]:
    """Return the weekdays the definition closes."""
    if span := _OPEN_RANGE.search(words):
        first, last = (_WEEKDAYS.index(span[name].lower()) for name in ("first", "last"))
        is_open = {(first + step) % 7 for step in range((last - first) % 7 + 1)}
        return tuple(day for day in range(7) if day not in is_open) if len(is_open) < 7 else ()
    added = {
        _WEEKDAYS.index(day.lower())
        for match in _INCLUDING.finditer(words)
        for day in re.findall(_WEEKDAY, match["days"], re.IGNORECASE)
    }
    outside = _INCLUDING.sub(" ", words)
    closed = {_WEEKDAYS.index(day.lower()) for day in re.findall(_WEEKDAY, outside, re.IGNORECASE)}
    if not closed or re.search(r"\bweekend", outside, re.IGNORECASE):
        closed |= {5, 6}
    return tuple(sorted(closed - added))


def _business_day_rule(text: str, match: re.Match[str]) -> BusinessDayRule | None:
    end = _definition_end(text, match.end())
    return _rule_from(match, end, text[match.end() : end])


def _rule_from(match: re.Match[str], end: int, words: str) -> BusinessDayRule | None:
    if not re.search(rf"\b(?:{_WEEKDAY}|weekend|holiday|bank|open)", words, re.IGNORECASE):
        return None  # "has the meaning given in the Credit Agreement"
    codes, unknown = match_places(words)
    notes = []
    if unknown:
        notes.append(f"holidays in {', '.join(unknown)} are not included")
    elif not codes and re.search(r"\b(?:holiday|bank|open|clos)", words, re.IGNORECASE):
        notes.append(_NO_HOLIDAYS)
    if names_state(words):
        notes.append("holidays that only one state keeps are not included")
    if codes and re.search(r"\bday\s+on\s+which\s+(?:the\s+)?[A-Z]\w+\s+is\s+open", words):
        notes.append("days on which a party is closed are not known")
    if _NAMED_DAY.search(words):
        notes.append("days the definition names by date are not read")
    weekend = _weekend(words)
    if 5 not in weekend:
        notes.append("Saturdays count as business days, as the definition is worded")
    term = " ".join(match["term"].split())
    return BusinessDayRule(
        match.start(), end, term, codes or ("WEEKENDS",), unknown, weekend, tuple(notes)
    )


def _first_direction(pattern: re.Pattern[str], clause: str) -> re.Match[str] | None:
    for match in pattern.finditer(clause):
        if not _NOT_THIS.search(clause[: match.start()]):
            return match
    return None


def _roll_rule(text: str, condition: re.Match[str]) -> RollRule | None:
    begin = condition.end()
    limit = min(len(text), begin + _MAX_CLAUSE)
    stop = _ROLL_END.search(text, begin, limit)
    end = stop.start() if stop else limit
    if stop and (more := _CARRIES_ON.match(text, stop.start())):
        after = _ROLL_END.search(text, more.end(), more.end() + _MAX_CLAUSE)
        end = after.start() if after else more.end()
    if (close := _open_close(text, begin, end)) is not None:
        end = close
    clause = text[begin:end]
    forward, backward = (_first_direction(p, clause) for p in (_FORWARD, _BACKWARD))
    first = min((m for m in (forward, backward) if m), key=lambda m: m.start(), default=None)
    if first is None:
        return _roll_said_first(text, condition)
    roll: Roll = "next" if first is forward else "previous"
    last = first.end()
    if first is forward:
        month = re.search(r"\bmonth\b", clause[first.start() :], re.IGNORECASE)
        unless = _UNLESS_MONTH.search(clause, first.end())
        if (backward and month) or unless:
            roll = "modified_next"
            last = max(m.end() for m in (first, backward, unless) if m)
    near = text[max(0, condition.start() - 200) : begin + last]
    subject = _ROLL_SUBJECT.search(text, max(0, condition.start() - 80), condition.start())
    name = " ".join(subject["subject"].split()) if subject else None
    if name and _ANY_DUE_DATE.search(name):
        name = None
    return RollRule(condition.start(), begin + last, roll, _roll_scope(near), name)


def _open_close(text: str, start: int, end: int) -> int | None:
    """Return the bracket that closes one opened before ``start``."""
    depth = 0
    for position in range(start, end):
        depth += {"(": 1, ")": -1}.get(text[position], 0)
        if depth < 0:
            return position
    return None


def _roll_said_first(text: str, condition: re.Match[str]) -> RollRule | None:
    """Read "on the next Business Day, if the day of delivery is not a Business Day"."""
    floor = max(0, condition.start() - 130)
    head = text[floor : condition.start()]
    cut = max(head.rfind(mark) for mark in ("(", ";", ". "))
    said = head[cut + 1 :]
    asks = re.search(r"\b(?:if|when|where)\b", said, re.IGNORECASE)
    if asks is None:
        return None
    forward, backward = (p.search(said[: asks.start()]) for p in (_FORWARD, _BACKWARD))
    first = forward or backward
    if first is None:
        return None
    start = floor + cut + 1 + first.start()
    near = text[max(0, start - 200) : condition.end()]
    roll: Roll = "next" if forward else "previous"
    return RollRule(start, condition.end(), roll, _roll_scope(near), sets_day=True)


def _roll_scope(near: str) -> RollScope:
    if re.search(
        r"\b(?:facsimile|fax\w*|e-?mail|sent|transmi\w+|deemed\s+(?:\w+\s+){0,3}(?:given|received|effective))\b",
        near,
        re.IGNORECASE,
    ):
        return "notice"
    if re.search(r"\bpa(?:y|yment|yments|yable|id)\b", near, re.IGNORECASE) and not re.search(
        r"\b(?:any|other)\s+(?:act|action|date|period|obligation|performance)\b",
        near,
        re.IGNORECASE,
    ):
        return "payment"
    return "any"


_DEEMED: Final = re.compile(
    r"\b(?:deemed|considered|effective|treated\s+as)\b[^;]{0,320}$", re.IGNORECASE
)
_SENDING: Final = re.compile(
    r"\b(?:mail\w*|post(?:ed|ing|mark\w*)?|deposit\w*|sen[dt]\w*|dispatch\w*|courier|service|transmi\w+)\b",
    re.IGNORECASE,
)


def _deemed_receipts(text: str, periods: Sequence[PeriodItem]) -> list[DeemedReceipt]:
    found = []
    for item in periods:
        link, start = item.link, item.quantity.start
        if link is None or link.trigger is None or link.relation != "after":
            continue
        near = text[max(0, start - 400) : start]
        if (
            _SENDING.search(text, *link.trigger)
            and _DEEMED.search(near)
            and re.search(r"\b(?:notice|communication)", near, re.IGNORECASE)
        ):
            found.append(DeemedReceipt(start, link.trigger[1]))
    return found


def _defined_periods(text: str, periods: Sequence[PeriodItem]) -> list[DefinedPeriod]:
    found = []
    for item in periods:
        if item.link is None or item.link.trigger is None or item.link.relation == "notice":
            continue
        start, end = item.quantity.start, max(item.quantity.end, item.link.trigger[1])
        named = _TERM_AFTER.match(text, end) or _TERM_BEFORE_PERIOD.search(
            text, max(0, start - 110), start
        )
        if named and not _NOT_A_DATE_TERM.search(named["term"]):
            found.append(DefinedPeriod(" ".join(named["term"].split()), item))
    return found


def read_contract_time(
    text: str, dates: tuple[DateMention, ...], periods: Sequence[PeriodItem] = ()
) -> ContractTime:
    """Read the contract's own rules about time.

    With ``periods``, terms such as "Outside Date" that are counted from another
    date are found too, and are not mistaken for that date.
    """
    definitions = [
        rule for match in _DEFINITION.finditer(text) if (rule := _business_day_rule(text, match))
    ]
    definitions += [
        rule
        for match in _DEFINED_AFTER.finditer(text)
        if (rule := _rule_from(match, match.end(), match["words"]))
    ]
    rolls = [roll for match in _ROLL_IF.finditer(text) if (roll := _roll_rule(text, match))]
    rolls += [
        RollRule(match.start(), match.end(), "modified_next", "any")
        for match in _CONVENTION.finditer(text)
    ]
    rolls.sort(key=lambda rule: rule.start)
    counted = _defined_periods(text, periods)
    # A date can be the end of more than one trigger. Keep the widest for each end.
    trigger_start: dict[int, int] = {}
    for item in periods:
        if item.link and item.link.trigger and item.link.relation != "notice":
            start, end = item.link.trigger
            trigger_start[end] = min(start, trigger_start.get(end, start))

    defined = []
    for mention in dates:
        value = mention.value
        if value is None or value.year is None or value.month is None or value.day is None:
            continue
        if trigger_start.get(mention.end, mention.end) <= mention.start:
            continue  # "90 days after March 2, 2026 (the "Outside Date")"
        after = _TERM_AFTER.match(text, mention.end)
        before = (
            None if after else _TERM_BEFORE.search(text, max(0, mention.start - 90), mention.start)
        )
        found = after or before
        if found is None or _NOT_A_DATE_TERM.search(found["term"]):
            continue
        start = min(mention.start, found.start())
        term = " ".join(found["term"].split())
        defined.append(
            DefinedDate(
                start,
                max(mention.end, found.end("term") + 1),
                term,
                value,
                mention.start,
                mention.end,
            )
        )
    own = _agreement_date(text, dates)
    starts = _start_date(text, dates)
    if own and own.made and not own.effective and not starts and _STARTS_WHEN_MADE.search(text):
        own = replace(own, effective=True)
    return ContractTime(
        tuple(definitions),
        tuple(rolls),
        tuple(defined),
        tuple(counted),
        tuple(_deemed_receipts(text, periods)),
        own,
        starts,
    )


def plain_date(value: DateValue) -> date | None:
    """Return a ``date``, or ``None`` when the text gives only part of one."""
    if value.year is None or value.month is None or value.day is None:
        return None
    return date(value.year, value.month, value.day)
