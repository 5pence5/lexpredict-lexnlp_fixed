# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Drafting faults that follow from the links.

A finding is a prompt for a person, not a verdict. Each check stays quiet when
the text gives it too little to go on: a reviewer who is sent after ten false
alarms will not read the eleventh.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import replace
from difflib import SequenceMatcher
from functools import cache
from itertools import pairwise

from lexnext.scanning import Scanner

from .definitions import Occurrences
from .doubts import Doubts, is_head_line
from .labels import number, readings
from .mentions import ATTACHMENTS, split_label
from .model import Clause, Definition, Finding, FindingKind, Import, Range, Reference, Severity, Use
from .outline import Outline
from .uses import Token, headings, in_ranges, key, singular, variants

_DETERMINERS = {
    "the", "any", "each", "all", "such", "an", "a", "every", "no", "its", "their", "this",
    "applicable", "relevant", "other", "of", "or", "and", "by", "to", "with", "for", "under",
    "in", "his", "her", "either", "both", "these", "those", "one", "additional", "from",
}  # fmt: skip
_JOINERS = {"of", "and", "or", "for", "to", "in", "the", "&"}
# Capitalised in ordinary legal English, so not evidence of a missing definition.
_ORDINARY = frozenset(
    [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "north",
        "south",
        "east",
        "west",
        "northern",
        "southern",
        "eastern",
        "western",
        "president",
        "vice",
        "secretary",
        "treasurer",
        "chairman",
        "chairperson",
        "chair",
        "chief",
        "executive",
        "officer",
        "director",
        "directors",
        "board",
        "manager",
        "counsel",
        "general",
        "attorney",
        "senior",
        "managing",
        "partner",
        "notary",
        "judge",
        "court",
        "courts",
        "tribunal",
        "supreme",
        "district",
        "circuit",
        "county",
        "city",
        "state",
        "states",
        "commonwealth",
        "province",
        "republic",
        "kingdom",
        "united",
        "america",
        "american",
        "england",
        "english",
        "wales",
        "scotland",
        "scottish",
        "ireland",
        "irish",
        "european",
        "union",
        "canada",
        "canadian",
        "french",
        "german",
        "chinese",
        "japanese",
        "federal",
        "national",
        "international",
        "internet",
        "web",
        "site",
        "website",
        "email",
        "e-mail",
        "mail",
        "express",
        "courier",
        "fax",
        "telephone",
        "act",
        "code",
        "law",
        "laws",
        "regulation",
        "regulations",
        "rule",
        "rules",
        "statute",
        "constitution",
        "congress",
        "parliament",
        "government",
        "governor",
        "minister",
        "ministry",
        "department",
        "commission",
        "commissioner",
        "bureau",
        "agency",
        "authority",
        "administration",
        "treasury",
        "revenue",
        "service",
        "internal",
        "section",
        "sections",
        "article",
        "articles",
        "clause",
        "clauses",
        "paragraph",
        "paragraphs",
        "schedule",
        "schedules",
        "exhibit",
        "exhibits",
        "annex",
        "annexes",
        "appendix",
        "appendices",
        "attachment",
        "attachments",
        "part",
        "parts",
        "item",
        "items",
        "recital",
        "recitals",
        "table",
        "chapter",
        "title",
        "page",
        "note",
        "form",
        "figure",
        "dollar",
        "dollars",
        "euro",
        "euros",
        "pound",
        "pounds",
        "sterling",
        "usd",
        "gbp",
        "eur",
        "mr",
        "mrs",
        "ms",
        "dr",
        "sir",
        "madam",
        "esq",
        "messrs",
        "inc",
        "llc",
        "ltd",
        "limited",
        "corp",
        "corporation",
        "company",
        "lp",
        "llp",
        "plc",
        "gmbh",
        "trust",
        "bank",
        "association",
        "university",
        "college",
        "institute",
        "street",
        "avenue",
        "road",
        "suite",
        "floor",
        "box",
        "drive",
        "building",
        "house",
        "park",
        "tower",
        "square",
        "lane",
        "boulevard",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "vi",
        "vii",
        "viii",
        "ix",
        "x",
        "whereas",
        "preamble",
        "witness",
        "witnesseth",
        "now",
        "therefore",
        "gaap",
        "english",
        "eastern",
        "standard",
        "time",
        "pacific",
        "central",
        "bankruptcy",
        "securities",
        "exchange",
        "civil",
        "procedure",
        "arbitration",
        "chamber",
        "commerce",
        "uniform",
        "new",
        "york",
        "delaware",
        "california",
        "texas",
        "london",
        "confidential",
        "treatment",
        "source",
        "kazakhstan",
        "russia",
        "india",
        "brazil",
        "mexico",
        "spain",
        "spanish",
        "italy",
        "italian",
        "germany",
        "france",
        "netherlands",
        "dutch",
        "belgium",
        "switzerland",
        "swiss",
        "austria",
        "sweden",
        "swedish",
        "norway",
        "denmark",
        "finland",
        "poland",
        "israel",
        "singapore",
        "australia",
        "australian",
        "zealand",
        "china",
        "korea",
        "korean",
        "taiwan",
        "hong",
        "kong",
        "philippines",
        "thailand",
        "vietnam",
        "indonesia",
        "malaysia",
        "argentina",
        "chile",
        "colombia",
        "peru",
        "venezuela",
        "turkey",
        "egypt",
        "africa",
        "african",
        "saudi",
        "arabia",
        "asia",
        "asian",
        "europe",
        "americas",
        "georgia",
        "florida",
        "nevada",
        "illinois",
        "ohio",
        "michigan",
        "pennsylvania",
        "virginia",
        "maryland",
        "massachusetts",
        "jersey",
        "carolina",
        "tennessee",
        "kentucky",
        "indiana",
        "wisconsin",
        "minnesota",
        "missouri",
        "colorado",
        "arizona",
        "utah",
        "oregon",
        "washington",
        "hawaii",
        "alaska",
        "alabama",
        "louisiana",
        "oklahoma",
        "kansas",
        "nebraska",
        "iowa",
        "connecticut",
        "vermont",
        "maine",
        "hampshire",
        "island",
        "dakota",
        "montana",
        "wyoming",
        "idaho",
        "mississippi",
        "arkansas",
        "francisco",
        "angeles",
        "chicago",
        "boston",
        "philadelphia",
        "atlanta",
        "dallas",
        "houston",
        "seattle",
        "miami",
        "tokyo",
        "paris",
        "luxembourg",
        "ireland",
        "agreement",
        "agreements",
        "party",
        "parties",
        "food",
        "drug",
        "patent",
        "trademark",
        "commonwealth",
        "memorandum",
        "report",
        "reports",
        "form",
        "forms",
        "welfare",
        "health",
        "labor",
        "labour",
        "plan",
        "christmas",
        "day",
        "good",
        "friday",
        "easter",
        "god",
    ]
)
_IMPORTS = Scanner(
    r"\b(?:capitali[sz]ed|defined)\s+(?:terms?|words?"
    r"|expressions?)\b[^.]{0,160}\b(?:not\s+(?:otherwise\s+|specifically\s+)?defined"
    r"|without\s+definition|used\s+(?:but\s+not|and\s+not))\b"
    r"|\bterms?\s+(?:defined|used)\s+in\s+the\s+[A-Z][^.]{0,120}\bsame\s+meanings?\b"
    r"|\bshall\s+have\s+the\s+(?:same\s+)?meanings?\s+(?:given|ascribed|assigned"
    r"|set\s+forth)[^.]{0,60}\bin\s+the\s+[A-Z][\w ]{2,60}Agreement",
    re.IGNORECASE,
)
_SELF_NAMES = re.compile(
    r"\b(?:agreement|contract|deed|lease|amendment|warrant|note|plan|party|parties|schedule"
    r"|exhibit)s?$",
    re.IGNORECASE,
)
_NAME_BEFORE = re.compile(
    r"\b(?:Inc|LLC|L\.L\.C|Ltd|Limited|Corp|Corporation|Company|Co|LP|L\.P|LLP|PLC|plc|GmbH"
    r"|S\.A|N\.V|B\.V|AG|AB|Trust|Bank|University|Association|S\.p\.A|Pty|Fund|individual"
    r"|corporation|company|partnership)\b[^;]{0,400}$"
)


class _Report:
    def __init__(self) -> None:
        self.items: list[Finding] = []

    def add(
        self,
        kind: FindingKind,
        severity: Severity,
        at: Range,
        message: str,
        related: Sequence[Range] = (),
        subject: str = "",
    ) -> None:
        self.items.append(
            Finding(
                id="",
                kind=kind,
                severity=severity,
                start=at[0],
                end=at[1],
                message=message,
                related=tuple(related),
                subject=subject,
            )
        )


def _visible(text: str, at: Range) -> Range:
    """Give a clause that Word numbers, so that its label is not in the text, its first line."""
    if at[0] < at[1]:
        return at
    line = re.compile(r"\s*(\S[^\r\n]*)").match(text, at[0])
    return line.span(1) if line else at


def find_faults(
    text: str,
    outline: Outline,
    words: Sequence[Token],
    definitions: Sequence[Definition],
    uses: Sequence[Use],
    references: Sequence[Reference],
    imports: Sequence[Import] = (),
) -> list[Finding]:
    """Run every check and return the findings in document order."""
    report = _Report()
    doubts = Doubts(text, words)
    _definitions(report, text, outline, definitions, uses, references, doubts)
    _undefined(report, text, outline, doubts, words, definitions, uses, references, imports)
    _outside_scope(report, text, outline, definitions, uses)
    _references(report, text, outline, references, definitions, doubts)
    _attachments(report, outline, references, doubts)
    _numbers(report, outline)
    report.items.sort(key=lambda f: (f.start, f.end, f.kind))
    support = _Support(text, outline, definitions)
    out: list[Finding] = []
    shown: set[tuple[str, str]] = set()
    for f in report.items:
        likely = (f.kind, f.subject) not in shown and support.likely(f)
        if likely and f.subject:
            shown.add((f.kind, f.subject))  # one slip that is repeated is shown once
        start, end = _visible(text, (f.start, f.end))
        related = tuple(_visible(text, at) for at in f.related)
        out.append(replace(f, start=start, end=end, related=related, likely=likely))
    return out


_REDACTED = re.compile(r"\[\s*\*[\s*]*\]|\*{3,}")
_LEADS_IN = re.compile(
    r"\b(?:in|on|as|to|by|see|per|under|with|of|and|or|the|this|attached|hereto|follow(?:s|ing))"
    r"\s*[,(:]?\s*(?:(?:exhibits?|schedules?|annex(?:es|ure)?|appendi(?:x|ces)|attachments?)\s+)?$",
    re.IGNORECASE,
)
_REFERS_BACK = re.compile(
    r"\bavoidance\s+of\s+doubt\b|\bas\s+defined\b|\breferences?\s+(?:herein\s+)?to\b"
    r"|\balso\s+(?:referred|known|called)\b|\bsee\s+(?:the\s+)?definition\b|\bincluding\s*[“\"]"
    r"|\bsubject\s+to\s+(?:section|clause|article)\b|\bshall\s+(?:also\s+)?(?:include|refer)\b",
    re.IGNORECASE,
)


_AMENDS = re.compile(
    r"\b(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:amended|deleted|replaced"
    r"|restated)\b",
    re.IGNORECASE,
)
_SIGNED = re.compile(r"\bIN\s+WITNESS\s+WHEREOF\b|\bSIGNED\s+(?:by|for)\b")
_PAPER = re.compile(
    r"\b(?:agreement|contract|amendment|lease|part(?:y|ies)|note|plan)\b", re.IGNORECASE
)


# A law, or an agreement other than this one, that a nearby number may belong to.
_LAW = re.compile(
    r"\b[A-Z][\w’'-]*\s+(?:(?:of|for|and|the)\s+)?(?:\([\w\s]{1,40}\)\s+)?"
    r"(?:Acts?|Code|Regulations?|Order|Rules|Statutes?|Directive|By-?laws|Constitution)\b"
    r"|\b(?i:regulations?|code)\s+\w+\s*$"
)
_OTHER_PAPER = re.compile(
    r"\b(?:the|such|that|your|its|their|an?)\s+(?:[A-Z][\w’'-]+\s+){1,5}"
    r"(?:Agreement|Lease|Plan|Deed|Contract|Indenture|Policy|Licen[cs]e)\b"
)
# The rest of a line in a table of contents, up to the page and the next entry
_CONTENTS = re.compile(
    r"[.:]?[ \t]*[A-Z][^;:]{2,110}?[\s.]+(?:\d{1,3}|[ivx]{1,5})\s+(?:section|article|clause|\d+\.)",
    re.IGNORECASE,
)
_CONDITION = re.compile(
    r"\b(?:if|where|when|unless|in\s+(?:the|any)\s+(?:case|event|absence)"
    r"|for\s+(?:the\s+)?purposes?\s+of|with\s+respect\s+to|in\s+relation\s+to|then|(?:in|for)\s+this\s+\w+"
    r"|for\s+(?:these|such)\s+purposes|not\s+include)\b[^;“\"]{0,120}[“\"\s]*$",
    re.IGNORECASE,
)
# "shall mean those payments described in Section 6.2", "shall be deemed to include them"
_NOT_ANEW = re.compile(
    r"^[”\"\s]*(?:(?:(?:shall|will)\s+)?be\s+(?:deemed|construed|determined)\b"
    r"|(?:shall\s+)?(?:means?|refers?)\b[^.]*?\b(?:(?:described|specified|listed)\s+in"
    r"|set\s+(?:forth|out)\s+in|successors?)\b)",
    re.IGNORECASE,
)
_QUALIFIED = re.compile(
    r"[”\"\s]*,?\s*(?:(?:as|when)\s+used\s+with\s+respect|for\s+(?:the\s+)?purposes?|with\s+respect"
    r"|in\s+relation|in\s+respect|where|if|when)\b",
    re.IGNORECASE,
)
_CHOICE = re.compile(
    r"(?:^|[\]\s])(?:OR|AND/OR|\[?(?:EITHER|ALTERNATIVE|OPTION)\b.{0,20})(?=[\s\[]*$)", re.M
)
_TO_FILL = re.compile(
    r"_{4,}|\[\s*(?:[●•*]|insert\b|name\b|date\b|amount\b|address\b|\.{2,}|…|_+|delete\b)|\.{8,}|…{3,}",
    re.IGNORECASE,
)


# "ATTACHMENT #2" or "EXHBIT A" on a line of its own
_LABEL_LINE = re.compile(
    r"^[ \t]*(?P<word>[A-Za-z]{5,11})[ \t]*(?:#|[Nn][Oo]\.)?[ \t]*"
    r"(?P<name>[A-Za-z\d.-]{1,6})[ \t]*$",
    re.MULTILINE,
)
_TITLE_AFTER = re.compile(r"\s*[(–—-]\s*[“\"]?([A-Z][^()“”\"\n]{4,80}?)[”\"]?\s*\)")
_TITLE_BEFORE = re.compile(
    r"\b((?:[A-Z][\w’'-]+\s+(?:(?:of|and|for)\s+)?){1,6}[A-Z][\w’'-]+)[,\s]+(?:is\s+)?"
    r"(?:attached|annexed|appended)\s+(?:hereto\s+)?(?:as|in|at)\s+(?:\w+\s+)?$"
)
# Forms filed with the American tax office and the SEC, not schedules of a contract
_FILED_FORM = re.compile(r"schedule (?:k-1|1[34][a-g](?:-\d+)?)")


class _Support:
    """Decides which findings the text supports well enough to show without being asked.

    The rules come from reading some 220 findings on real contracts. Most of the
    wrong ones came from a misread layout, a form or an amendment that belongs to
    another document, a redaction, or an ordinary name. So a likely finding is
    about the body of the contract and has no such explanation in the text.
    """

    def __init__(self, text: str, outline: Outline, definitions: Sequence[Definition]) -> None:
        self.text = text
        self.outline = outline
        self.low = " ".join(text.lower().split())
        self.definitions = {d.start: d for d in definitions}
        self.amends = (
            len(_AMENDS.findall(text)) > 2
            or re.search(r"\bamendment\b", text[:600], re.I) is not None
        )
        signed = _SIGNED.search(text, len(text) // 3)
        self.end = signed.start() if signed else len(text)
        self.whole = signed is not None  # not cut off somewhere
        count = len(re.findall(r"\w+", self.low))
        self.english = count < 200 or len(re.findall(r"\b(?:the|of|and)\b", self.low)) > count / 25
        self.numbers = {c.number for c in outline.clauses if c.number}
        self.last = max((c.number[0] for c in outline.clauses if c.number), default=0)
        self.form = len(_TO_FILL.findall(text)) > 5
        self.lines = {" ".join(line.lower().split()).strip(" .:") for line in text.splitlines()}
        self.labels = {
            c.full.lower() for c in outline.clauses if c.kind == "attachment" and c.parent is None
        }

    def likely(self, f: Finding) -> bool:
        """Whether a person should see this finding by default."""
        if f.severity == "info" or self.amends or f.start > self.end or not self.english:
            return False
        if any(_CONTENTS.match(self.text, at) for at in (f.end, *(end for _, end in f.related))):
            return False
        if self.outline.container(self.outline.at(f.start)) is not None:
            return False
        for start, _ in f.related[:2]:
            clause = self.outline.at(start)
            if clause and _REDACTED.search(self.text, clause.start, min(clause.end, start + 3000)):
                return False
        check = getattr(self, f"_{f.kind}", None)
        return check is None or bool(check(f))

    def _opens_line(self, words: str) -> bool:
        """Whether some line starts with these words, as the heading of the thing would."""
        return (
            re.search(
                rf"(?:^|\s{{2}})[ \t]*{re.escape(words)}\b(?!\s*[,;)]|[ \t]+(?:of|and|or|is)\b)",
                self.text,
                re.IGNORECASE | re.MULTILINE,
            )
            is not None
        )

    def _titled(self, f: Finding) -> bool:
        """Whether a line has its title alone, or its label misspelt or with a "#"."""
        word, _, name = f.subject.partition(" ")
        for m in _LABEL_LINE.finditer(self.text):
            if (
                m["name"].lower() == name.lower()
                and SequenceMatcher(None, m["word"].lower(), word.lower()).ratio() > 0.75
            ):
                return True
        title = _TITLE_AFTER.match(self.text, f.end) or _TITLE_BEFORE.search(
            self.text[max(0, f.start - 120) : f.start]
        )
        return title is not None and " ".join(title[1].lower().split()) in self.lines

    def _of_another(self, f: Finding, *, papers: bool) -> bool:
        """Whether a law or another agreement was named just before, which has such a number."""
        before = self.text[max(0, f.start - 500) : f.start]
        return _LAW.search(before) is not None or (
            papers and _OTHER_PAPER.search(before, max(0, len(before) - 250)) is not None
        )

    def _missing_attachment(self, f: Finding) -> bool:
        name = f.subject.lower()
        if _FILED_FORM.fullmatch(name) or self._titled(f):
            return False
        if any(re.fullmatch(rf"{re.escape(name)}[-. ]?[a-z\d]", x) for x in self.labels):
            return False  # Schedule 3 is here in parts, 3a and 3b
        if re.fullmatch(r"\w+ \d{2,}", name) and name[:-1] in self.labels:
            return False  # "Schedule 4" with the mark of a footnote behind it
        return not self._of_another(f, papers=False) and (
            _LEADS_IN.search(self.text[max(0, f.start - 40) : f.start]) is not None
            and "list of attachments" not in f.message
            and not self._opens_line(f.subject)
        )

    def _used_outside_scope(self, _: Finding) -> bool:
        """Not until enough of them have been read."""
        return False

    def _undefined_term(self, _: Finding) -> bool:
        """Never: of some 40 that were read, most were names or were defined in an unusual way."""
        return False

    def _blank_reference(self, f: Finding) -> bool:
        """Blanks are what a form is for, and "Soc. Sec. #" is one of its lines."""
        return not self.form and not re.search(r"\bSoc\.?\s*$", self.text[: f.start][-12:])

    def _unused_term(self, _: Finding) -> bool:
        """Never: it is often right, but readers found it useful in 2 cases of 14."""
        return False

    def _duplicate_definition(self, f: Finding) -> bool:
        """At least one says "means", neither points back, and the wordings differ."""
        both = [self.definitions.get(at) for at in (f.start, f.related[0][0])]
        if any(d is None or d.kind not in {"means", "inline"} for d in both):
            return False
        a, b = (d for d in both if d is not None)
        if "inline" in {a.kind, b.kind} and min(a.start, b.start) < 3000:
            return False  # a party, or the subject, that the opening named in passing
        if any(_NOT_ANEW.search(self.text[d.end : d.end + 260].split(";")[0]) for d in (a, b)):
            return False
        if self.text[a.start : a.end] != self.text[b.start : b.end] and (
            self.text[a.start : a.end].islower() or self.text[b.start : b.end].islower()
        ):
            return False  # "gas" in general, and "Gas" that meets the specification
        if a.kind == b.kind == "inline" or _PAPER.search(f.subject):
            return False
        if any(
            not re.search(r"[“\"]", self.text[d.start - 2 : d.end + 2])
            and re.search(r"\w[ \t]*$", self.text[: d.start][-24:])
            for d in (a, b)
        ):
            return False  # "The existence of a Disability means that ..."
        if any(
            _CONDITION.search(self.text[max(0, d.start - 160) : d.start])
            or _QUALIFIED.match(self.text, d.end)
            for d in (a, b)
        ):
            return False  # each holds for a case of its own
        if any(_REFERS_BACK.search(self.text[max(0, d.start - 90) : d.end + 90]) for d in (a, b)):
            return False
        one, two = (set(re.findall(r"\w+", self.text[slice(*d.body)].lower())) for d in (a, b))
        return len(one & two) < 0.6 * min(len(one), len(two))

    def _wrong_self_reference(self, f: Finding) -> bool:
        """Only next to the clause it names, where a number was most likely left unchanged."""
        here = self.outline.at(f.start)
        while here is not None and here.marks:
            here = self.outline.by_id.get(here.parent or "")
        cited = self.outline.at(f.related[0][0])
        return (
            here is not None
            and cited is not None
            and not re.match(r"\.(?:[A-Z0-9]|\s+[A-Z]{4})", self.text[f.end : f.end + 9])
            and here.confidence >= 0.8
            and len(here.number) == len(cited.number) > 0
            and here.number[:-1] == cited.number[:-1]
            and here.number[-1] - cited.number[-1] == 1
            and here.heading is not None
        )

    def _misplaced_definition(self, f: Finding) -> bool:
        target = self.outline.at(f.related[0][0])
        if ". " in f.subject or target is None or target.marks or target.confidence < 0.8:
            return False
        named = re.search(r"(\w+)\W+defined\s+in\s+\w*\s*$", self.text[: f.start][-60:])
        if named and not named[1].isupper() and named[1].lower() not in f.subject.lower():
            return False  # "the delinquency date defined in Section 5" is another term
        return "does not appear there" in f.message and not re.search(
            r"\bdefined\s+as\b|\bas\s+(?:such\s+term\s+is\s+)?defined\s+(?:in|under)\b"
            r"|\bexcept\b|\bappears?\s+in\b",
            self.text[max(0, f.start - 100) : f.start],
        )

    def _duplicate_number(self, f: Finding) -> bool:
        """Both must open with a title or a sentence, not with the rest of a broken line."""
        between = self.text[f.related[0][1] : f.start]
        if self.form or _CHOICE.search(between) or between.rstrip().endswith("]"):
            return False  # a form offers both, and one is to be deleted
        ends = [f.end, *(end for _, end in f.related)]
        shapes = {re.sub(r"\w+", "9", self.text[a:b]) for a, b in [(f.start, f.end), *f.related]}
        if len(shapes) > 1:
            return False  # "10" at a page break and "10." at a clause
        if re.fullmatch(r"\d+", self.text[f.start : f.end]):
            return False  # it may be a page number
        return all(
            re.match(r"[\s.:)]*[\"“(]?[A-Z][\w’'-]*[\s,.:]+\S+", self.text[e : e + 60])
            and not re.match(r"[\s.:)]*(?:\w{1,3}[.)]\s*){2}", self.text[e : e + 20])
            for e in ends
        )

    def _not_ours(self, f: Finding) -> bool:
        """Whether the number belongs to a law or a heading, or was lost from its own clause."""
        after = self.text[f.end : f.end + 120]
        head = number(split_label(f.subject)[0]) or (0,)
        return (
            re.search(
                rf"\b(?:section|article|clause)\s+{re.escape(split_label(f.subject)[0] or '-')}"
                r"[.:]\s+(?-i:[A-Z])",
                self.text,
                re.IGNORECASE,
            )
            is not None  # its heading is there, and was not read as one
            or re.match(r"\.\s*[A-Z][\w ]+\.\s*[A-Z]|\s+[A-Z][a-z]+\b|\.\d", after) is not None
            or re.match(r"\s+(?:officers?|insiders?|filers?|reporting)\b", after) is not None
            or re.search(r"\bthis\s+\w+\s*$", self.text[: f.start][-24:]) is not None
            or head[0] > 2 * self.last
            or re.search(
                rf"\b{re.escape(f.subject)}(?:\([^)]{{1,4}}\))*,?\s+of\s+the\s+(?:[A-Z][\w.]*\s+){{0,5}}"
                r"(?:Code|Act)\b",
                self.text,
            )
            is not None
        )

    def _broken_reference(self, f: Finding) -> bool:
        return (
            f.severity == "error"
            and "does not exist" in f.message
            and not self._opens_line(f.subject)
            and not self._of_another(f, papers=True)
            and not self._not_ours(f)
            and (self.whole or number(split_label(f.subject)[0]) in self.numbers)
            and not re.match(
                r"\s*(?i:of|to|in)\s+(?:(?i:the|an?|its|their|such|your)\s+)?[A-Z]",
                self.text[f.end : f.end + 24],
            )
        )

    def _reference_title_mismatch(self, f: Finding) -> bool:
        if f.severity == "error":
            return True
        before = self.text[max(0, f.start - 110) : f.start]
        if re.search(r"\bobligations?\b|\brights\b|\bsurviv", before, re.I) or re.search(
            r"\bsurviv", self.text[f.end : f.end + 120].split(".")[0], re.I
        ):
            return False  # what outlives the end is in the cited clause, not the end itself
        return "cited for termination" in f.message and not re.search(
            r"\b(?:notice|date|time|day|effective|prior|before|after|upon|following)\b",
            before,
            re.I,
        )


def _where(outline: Outline, pos: int) -> str:
    clause = outline.at(pos)
    if clause is None:
        return "the opening text"
    if clause.kind in {"attachment", "article", "part"}:
        return clause.full
    box = outline.container(clause)
    return f"clause {clause.full}" + (f" of {box.full}" if box else "")


def _no_repeat(doubts: Doubts, earlier: Definition, d: Definition) -> bool:
    """Tell whether a second meaning only looks like one."""
    if "bracket-unquoted" in {d.rule, earlier.rule}:
        return True  # an abbreviation spelled out again, or a name at a signature
    if d.kind == "includes" or not re.search(r"[A-Za-z]", d.term):
        return True  # it adds to the first one, or is something to fill in
    # Two agreements in one file have terms of their own
    return doubts.in_other_papers(earlier.start, d.start)


def _definitions(
    report: _Report,
    text: str,
    outline: Outline,
    definitions: Sequence[Definition],
    uses: Sequence[Use],
    references: Sequence[Reference],
    doubts: Doubts,
) -> None:
    used: Counter[str] = Counter()
    by_id = {d.id: d for d in definitions}
    by_term: dict[tuple[str, ...], list[Definition]] = defaultdict(list)
    for d in definitions:
        by_term[key(d.term)].append(d)
    for use in uses:
        mine = by_id[use.definition]
        if mine.kind == "inline" or not mine.body[0] <= use.start < mine.body[1]:
            used[mine.term] += 1

    @cache
    def squashed(at: Range) -> str:
        return _squash(text[at[0] : min(at[1], at[0] + 600)])

    for group in by_term.values():
        real = [d for d in group if d.kind != "pointer"]
        for i, d in enumerate(real):
            if re.match(
                r"[\"”'’\s]*(?:also\b|\(?as\s+an?\s+(?:noun|verb)|(?:shall|will)\s+also\b)",
                text[d.end : d.end + 30],
                re.I,
            ):
                continue
            if re.search(
                r"\bas\s+an?\s+(?:noun|verb|adjective)\b[^.;]{0,20}$",
                text[max(0, d.start - 50) : d.start],
                re.I,
            ):
                continue
            for earlier in real[max(0, i - 40) : i]:
                if not _no_repeat(doubts, earlier, d) and _clash(text, outline, earlier, d):
                    same = squashed(earlier.body) == squashed(d.body)
                    # "If A is sued, A is the "Lead Party". If B is sued, B is."
                    same = same or "includes" in {d.kind, earlier.kind}
                    cases = d.rule == earlier.rule == "called" and _close(outline, d, earlier)
                    report.add(
                        "duplicate_definition",
                        "info" if same or cases else "warning",
                        (d.start, d.end),
                        f'"{d.term}" is defined in {_where(outline, d.start)}'
                        f" and also in {_where(outline, earlier.start)}"
                        + (" in the same words." if same else ", in different words."),
                        [(earlier.start, earlier.end)],
                        d.term,
                    )
                    break
    written = set(re.findall(r"\w+", text))
    counter = Occurrences(text)
    seen: set[str] = set()
    for d in definitions:
        if d.term in seen:
            continue
        seen.add(d.term)
        if (
            used[d.term]
            or any(used[definitions[int(x[1:]) - 1].term] for x in d.aliases)
            or _SELF_NAMES.search(d.term)
            or not d.term[:1].isupper()
            or d.rule in {"borrowed", "bracket-unquoted"}  # only an abbreviation, or a code
            or doubts.is_used(d)
        ):
            continue
        if d.kind == "inline" and _NAME_BEFORE.search(text[d.body[0] : d.start]) and d.start < 6000:
            continue  # a party that is only named once is not a drafting fault
        short = re.search(r"\b([A-Z]{2,6})\s*\([\s\"“]*$", text[max(0, d.start - 14) : d.start])
        if short and _initials(short[1], d.term):
            continue  # IVK ("Installed Volume Kit") only spells the letters out
        if any(form in by_term and form != key(d.term) for form in variants(d.term)):
            continue
        choice = re.split(r"\s+or\s+|\s*/\s*", d.term)  # "Calendar Year or Year"
        if len(choice) > 1 and any(counter.count(part) > 1 for part in choice if part):
            continue
        if any(form in written for form in _derived(d.term)) or any(
            counter.count(form) for form in _respelled(d.term)
        ):
            continue
        small = d.term.lower() if " " in d.term else ""
        if small and (counter.count(small) or counter.count(singular(small))):
            continue  # "the repair yard", for the Repair Yard
        report.add(
            "unused_term",
            "warning",
            (d.start, d.end),
            f'"{d.term}" is defined in {_where(outline, d.start)} but never used.',
            subject=d.term,
        )

    _pointers(report, text, outline, definitions, uses, references)
    _circles(report, definitions, uses)


def _pointers(
    report: _Report,
    text: str,
    outline: Outline,
    definitions: Sequence[Definition],
    uses: Sequence[Use],
    references: Sequence[Reference],
) -> None:
    """Check that "has the meaning in Section 3" finds a definition there."""
    refs = {r.id: r for r in references}
    by_id = {d.id: d for d in definitions}
    by_term: dict[tuple[str, ...], list[Definition]] = defaultdict(list)
    for d in definitions:
        by_term[key(d.term)].append(d)
    for d in definitions:
        ref = refs.get(d.source or "")
        if (
            d.kind != "pointer"
            or ref is None
            or ref.scope != "internal"
            or ref.status != "resolved"
            or not ref.targets
        ):
            continue
        others = [o for o in by_term[key(d.term)] if o is not d and o.kind != "pointer"]
        names = {by_id[x].term for x in d.aliases}  # "Market" or "Marketing"
        others += [o for name in names for o in by_term[key(name)] if o.kind != "pointer"]
        forms = variants(d.term)
        others += [
            o
            for form in sorted(forms - {key(d.term)})
            for o in by_term.get(form, ())
            if o.kind != "pointer"
        ]
        target = outline.by_id[ref.targets[0]]
        if any(
            target.start <= o.start < target.end or _same_place(outline, target, o.start)
            for o in others
        ):
            continue
        if _squash(d.term) in _squash(text[target.start : target.end]):
            continue
        if (
            any(
                target.start <= u.start < target.end
                and u.definition in {d.id, *(o.id for o in others)}
                for u in uses
            )
            and not others
        ):
            continue  # described there without a formal definition
        if others:
            report.add(
                "misplaced_definition",
                "warning",
                (ref.start, ref.end),
                f'"{d.term}" is said to be defined in {ref.label}, but its definition is in'
                f" {_where(outline, others[0].start)}.",
                [(others[0].start, others[0].end)],
                d.term,
            )
        elif target.end - target.start > 40:
            report.add(
                "misplaced_definition",
                "warning",
                (ref.start, ref.end),
                f'"{d.term}" is said to be defined in {ref.label},'
                " but the term does not appear there.",
                [(target.start, target.label_end)],
                d.term,
            )


_IRREGULAR = {"Child": "Children", "Person": "People", "Man": "Men", "Woman": "Women"}


def _derived(term: str) -> set[str]:
    """Return "Processed", "Controlling" and the like for a term that is one word."""
    if len(term) < 4 or not term.isalpha():
        return set()
    stems = {term, term.removesuffix("e"), term + term[-1]}
    if term.endswith("y"):
        stems.add(term[:-1] + "i")
    out = {stem + tail for stem in stems for tail in ("ed", "ing", "er", "ers", "or", "ors")}
    return out | {_IRREGULAR[term]} if term in _IRREGULAR else out


def _respelled(term: str) -> set[str]:
    """Return the term with its hyphens as spaces, and with each space as a hyphen."""
    out = {term.replace("-", " ")} if "-" in term else set()
    out |= {term[: m.start()] + "-" + term[m.end() :] for m in re.finditer(" ", term)}
    return out


def _close(outline: Outline, a: Definition, b: Definition) -> bool:
    """Whether two definitions stand in the same numbered clause."""
    tops = [
        next((c.id for c in outline.chain(outline.at(d.start)) if c.number and not c.marks), None)
        for d in (a, b)
    ]
    return tops[0] == tops[1]


def _same_place(outline: Outline, target: Clause, pos: int) -> bool:
    """Whether ``pos`` is in the clause just above ``target``, or in one with the same number."""
    here = outline.at(pos)
    return here is not None and (
        here.id == target.parent
        or (here.kind == "article" and here.number[:1] == target.number[:1])
        or any(c.number and c.number == target.number for c in outline.chain(here))
    )


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def _clash(text: str, outline: Outline, a: Definition, b: Definition) -> bool:
    """Whether two definitions of one term apply to the same text."""
    if a.scope is not None or b.scope is not None:
        return a.scope == b.scope
    if (
        a.kind == b.kind == "inline"
        and _NAME_BEFORE.search(text, max(b.body[0], b.start - 200), b.start)
        and _NAME_BEFORE.search(text, max(a.body[0], a.start - 200), a.start)
    ):
        return False  # a party introduced again above its signature
    box_a, box_b = outline.container(outline.at(a.start)), outline.container(outline.at(b.start))
    if (box_a.id if box_a else None) != (box_b.id if box_b else None):
        return False  # forms attached to a contract have their own definitions
    return a.body != b.body


def _circles(report: _Report, definitions: Sequence[Definition], uses: Sequence[Use]) -> None:
    """Two terms that each rest on the other and on nothing else."""
    inner: dict[str, set[str]] = defaultdict(set)
    spans = sorted(
        (d.body[0], d.body[1], d.id, d.term)
        for d in definitions
        if d.kind in {"means", "row"} and d.body[1] - d.body[0] < 220
    )
    i = 0
    for low, high, id_, _ in spans:
        while i < len(uses) and uses[i].start < low:
            i += 1
        k = i
        while k < len(uses) and uses[k].start < high:
            if uses[k].definition != id_ and not uses[k].embedded:
                inner[id_].add(uses[k].definition)
            k += 1
    where = {d.id: d for d in definitions}
    for a, targets in inner.items():
        for b in sorted(targets, key=lambda x: where[x].start):
            if a < b and a in inner.get(b, set()) and where[a].term != where[b].term:
                one, two = where[a], where[b]
                if not one.term[:1].isupper() or one.id in two.aliases:
                    continue
                report.add(
                    "circular_definition",
                    "info",
                    (one.start, one.end),
                    f'"{one.term}" and "{two.term}" are each defined by the other.'
                    " Check that one of them stands on its own.",
                    [(two.start, two.end)],
                    one.term,
                )


def _capitalised_runs(text: str, words: Sequence[Token]) -> Iterator[Sequence[Token]]:
    """Yield names such as "Event of Default" that follow "the", "any" and the like."""
    openers = _DETERMINERS - {"this"}
    i = 1
    while i < len(words):
        token = words[i]
        if not token.word[:1].isupper():
            i += 1
            continue
        before = words[i - 1]
        if before.word.lower() not in openers or text[before.end : token.start].strip(" \xa0\n"):
            i += 1
            continue
        j = i
        while j + 1 < len(words):
            gap = text[words[j].end : words[j + 1].start]
            if gap.strip(" \xa0") or not gap:
                break
            if _capital(words[j + 1].word):
                j += 1
            elif (
                words[j + 1].word in {"of", "for", "to"}
                and j + 2 < len(words)
                and _capital(words[j + 2].word)
                and text[words[j + 1].end : words[j + 2].start] == " "
            ):
                j += 2
            else:
                break
        run = words[i : j + 1]
        if run[0].word.lower() in _DETERMINERS:  # The Wall Street Journal
            run = run[1:]
        if run:
            yield run
        i = j + 1


# "IPRs (as defined below)", or a line of the contents
_ELSEWHERE = re.compile(
    r"[\"”]?\s*\((?:each\s+)?(?:as\s+)?defined\b|[^\n.;]{0,40}?\s\d{1,3}\s+\d{1,2}\.\d",
    re.IGNORECASE,
)


def _outside_scope(
    report: _Report,
    text: str,
    outline: Outline,
    definitions: Sequence[Definition],
    uses: Sequence[Use],
) -> None:
    """Report a term defined "for the purposes of this Section" and used in another section."""
    titles = headings(outline.clauses)
    by_term: dict[tuple[str, ...], list[Definition]] = defaultdict(list)
    for d in definitions:
        by_term[key(d.term)].append(d)
    limited = {
        d.id: {x.scope for x in group}
        for group in by_term.values()
        for d in group
        if all(x.scope is not None for x in group) and d.term[:1].isupper()
    }
    whole = {c.number for c in outline.clauses if len(c.number) == 1 and not c.marks} | {()}
    places: dict[str, list[Use]] = defaultdict(list)
    for u in uses:
        if (
            u.definition in limited
            and u.clause is not None
            and not u.embedded
            and not in_ranges(titles, u.start)
            and not _loud(text, (u.start, u.end))
            and not _ELSEWHERE.match(text, u.end)
        ):
            chain = outline.chain(outline.at(u.start))
            # "In this Section 2" where nothing is numbered 2, only 2.1 and 2.2.
            tops = {outline.by_id[x].number[:1] for x in limited[u.definition] if x} - whole
            if not {c.id for c in chain} & limited[u.definition] and not any(
                c.number[:1] in tops for c in chain if c.number
            ):
                places[u.definition].append(u)
    where = {d.id: d for d in definitions}
    leaks = Counter(where[x].scope for x in places)
    for id_, found in places.items():
        d = where[id_]
        if leaks[d.scope] > 2:
            continue  # that clause defines terms for the whole contract, whatever it says
        limit = outline.by_id[d.scope or ""]
        report.add(
            "used_outside_scope",
            "warning",
            (found[0].start, found[0].end),
            f'"{d.term}" is defined only for {limit.full} but is also used'
            f" in {_where(outline, found[0].start)}.",
            [(d.start, d.end), *((u.start, u.end) for u in found[1:])],
            d.term,
        )


def _undefined(
    report: _Report,
    text: str,
    outline: Outline,
    doubts: Doubts,
    words: Sequence[Token],
    definitions: Sequence[Definition],
    uses: Sequence[Use],
    references: Sequence[Reference],
    imports: Sequence[Import],
) -> None:
    if len(definitions) < 3:
        return  # this contract does not work with defined terms
    titles = headings(outline.clauses)
    titled = {_squash(text[a:b]) for a, b in titles}
    covered = sorted((u.start, u.end) for u in uses)
    solid = sorted((u.start, u.end) for u in uses if not u.embedded)
    marks = sorted({r.mention for r in references} | {(d.start, d.end) for d in definitions})
    names = _names(text, definitions)
    seen: dict[tuple[str, ...], list[Range]] = defaultdict(list)
    for run in _capitalised_runs(text, words):
        at = (run[0].start, run[-1].end)
        phrase = tuple(t.word for t in run)
        if (
            len(phrase) > 5
            or any(ch.isdigit() for w in phrase for ch in w)
            or in_ranges(solid, at[0])
            or in_ranges(solid, at[1] - 1)
            or all(in_ranges(covered, w.start) for w in run if w.word not in _JOINERS)
            or " ".join(phrase) in _PUBLIC
            or in_ranges(marks, at[0])
            or in_ranges(titles, at[0])
            or _loud(text, at)
        ):
            continue
        low = [w.lower() for w in phrase if w not in _JOINERS]
        if all(singular(w).lower() in _ORDINARY or w in _ORDINARY for w in low) or low[-1] in {
            "act",
            "code",
            "law",
            "rules",
            "regulations",
            "court",
            "commission",
            "inc",
            "llc",
        }:
            continue
        if any(w.isupper() for w in phrase) or any(w in names for w in phrase):
            continue
        if re.match(
            r"\s*(?:,\s*)?(?:Inc|LLC|Ltd|Corp|L\.P|LLP|Act\b|Code\b)|\s*\(\s*(?:the\s+)?[\"“]",
            text[at[1] : at[1] + 14],
        ):
            continue
        if re.match(
            r"(?:,?\s+(?:and\s+|of\s+)?[A-Z]\w+){1,7}\s+(?:Act|Office|Law|Code)\b",
            text[at[1] : at[1] + 90],
        ):
            continue
        if _squash(text[slice(*at)]) in titled and re.match(
            r"\s*(?:section|clause|article|provisions?)\b", text[at[1] : at[1] + 14], re.I
        ):
            continue
        base = (*phrase[:-1], singular(phrase[-1]))
        seen[base].append(at)
    # Definitions kept in a schedule that is not here explain every undefined term.
    other = f"the {imports[0].instrument}" if imports else "the other document"
    imported = bool(imports or _IMPORTS.search(text)) or any(
        r.status in {"missing", "listed"}
        and r.title
        and re.search(r"definition|interpretation", text[slice(*r.title)], re.I)
        for r in references
    )
    lower_forms = {tuple(w.lower() for w in key(d.term)): d for d in definitions}
    plain = Counter(t.word for t in words)
    given = _named_elsewhere(text)
    for phrase, places in seen.items():
        near = lower_forms.get(tuple(w.lower() for w in phrase))
        if len(places) < (2 if near or doubts.sounds_defined(phrase) else 3):
            continue  # too few to be more than a name or a heading
        if len(phrase) == 1 and plain[phrase[0].lower()] + plain[phrase[0].lower() + "s"] > 3 * len(
            places
        ):
            continue  # the same word is mostly written without a capital
        name = text[slice(*places[0])]
        if (
            _squash(name) in titled
            or " ".join(name.split()) in given
            or _BODY.search(name)
            or any(_LONGER.match(text, end) for _, end in places)
            or doubts.is_named(phrase)
            or doubts.is_a_name(phrase, places)
        ):
            continue
        extra = f' A similar term, "{near.term}", is.' if near else ""
        report.add(
            "undefined_term",
            "info" if imported or len(places) < 3 else "warning",
            places[0],
            f'"{" ".join(name.split())}" is used {len(places)} times like a defined term'
            f" but is not defined here.{extra}"
            + (
                f" It may come from {other}, which this one takes definitions from."
                if imported
                else ""
            ),
            places[1:],
            " ".join(phrase),
        )


_PUBLIC = frozenset(
    {
        "Confidential Treatment Requested",  # stamped on filed contracts
        "Confidential Treatment",
        "Land Registry",
        "Companies House",
        "Royal Mail",
        "Information Commissioner",
        "Incoterms",
        "Internal Revenue Service",
        "Federal Reserve",
        "Supreme Court",
        "High Court",
        "European Union",
        "United Nations",
    }
)


def _named_elsewhere(text: str) -> set[str]:
    """Names that stand in quotation marks, in brackets after a name, or open a table row."""
    return {
        " ".join((m["quoted"] or m["bracket"] or m["row"]).split()) for m in _GIVEN.finditer(text)
    }


_GIVEN = re.compile(
    r"[\"“”‘’'](?P<quoted>[A-Z][^\"“”‘’'\n]{1,60})[\"“”‘’']"
    r"|(?<=\w\s)\((?:the\s)?(?P<bracket>[A-Z][^()\n]{1,60})\)"
    r"|^(?P<row>[A-Z][^\t\n]{1,60})\t",
    re.MULTILINE,
)
_LONGER = re.compile(r"\s(?:on|for)\s[A-Z][\w-]+\s[A-Z]")  # "the Working Party on Rural Lakes"
_BODY = re.compile(
    r"\b(?:Council|Ministry|Department|Authority|University|Institute|Association|Agency|Board"
    r"|Committee|Commission|Bank|Office|Union|Federation|Society|Government)$"
)


def _capital(word: str) -> bool:
    return word[:1].isupper()


def _loud(text: str, at: Range) -> bool:
    near = "".join(filter(str.isalpha, text[max(0, at[0] - 50) : at[1] + 50]))
    return sum(map(str.isupper, near)) > 0.6 * max(1, len(near))


def _names(text: str, definitions: Sequence[Definition]) -> set[str]:
    """Words that belong to company, product or personal names."""
    out: set[str] = set()
    for m in re.finditer(
        r"((?:[A-Z][\w&’'-]*[ \xa0,]+){1,6})(?:Inc|LLC|L\.L\.C|Ltd|Limited|Corp|Corporation"
        r"|Company|LP|L\.P|LLP|PLC|plc|GmbH|S\.A|N\.V|B\.V|AG|University|Bank|Institute)\b",
        text,
    ):
        out.update(w for w in re.findall(r"[\w&’'-]+", m[1]) if w.lower() not in _ORDINARY)
    spelled = {w for d in definitions for w in key(d.term)}
    return {w for w in out if w not in spelled}


def _references(
    report: _Report,
    text: str,
    outline: Outline,
    references: Sequence[Reference],
    definitions: Sequence[Definition],
    doubts: Doubts,
) -> None:
    numbered = [c for c in outline.clauses if c.number and not c.marks]
    defined = {d.start for d in definitions}
    by_ref = {r.id: r for r in references}
    # An amendment cites the contract it changes as often as itself.
    amending = (
        bool(re.search(r"\bamendment\b|\bsupplement(?:al)?\b", text[:800], re.I))
        and len(numbered) < 40
    )
    tops = Counter(c.number[0] for c in numbered if outline.container(c) is None)
    for r in references:
        at = r.mention if r.status == "blank" else (r.start, r.end)
        word = r.keyword.capitalize()
        if r.status == "blank":
            report.add(
                "blank_reference",
                "error",
                at,
                f"This {r.keyword} reference has not been filled in.",
                subject=text[slice(*at)],
            )
            continue
        if r.scope != "internal" or r.target_definition:
            continue
        if r.keyword in ATTACHMENTS or (
            r.within and by_ref[r.within].status in {"missing", "listed", "external"}
        ):
            continue
        if r.status == "missing" and r.label:
            head = split_label(r.label)[0]
            if head and len(tops) < 3:
                continue  # too little numbering was read to say that one is missing
            if (not head and not any(c.marks for c in outline.clauses)) or r.keyword == "recital":
                continue
            if is_head_line(text, (r.start, r.end)) or doubts.of_another(r.start, r.end):
                continue
            if doubts.is_headed(r.keyword, r.label if head else r.label.strip("()")):
                continue
            if not head and any(doubts.has_item(m) for m in split_label(r.label)[1]):
                continue
            beyond = bool(head) and _beyond(outline, number(head) or ())
            report.add(
                "broken_reference",
                "info" if amending or not beyond else "error",
                at,
                f"{_cite(r)} does not exist in this document."
                if head
                else f"No {r.keyword} {r.label} was found near this reference.",
                subject=r.label,
            )
        elif r.status == "partial" and r.targets:
            base = outline.by_id[r.targets[0]]
            if number(r.label) == base.number:
                continue  # the number is there, but a PDF tore it off its text
            kids = [c for c in outline.children.get(base.id, []) if c.marks or c.number]
            if doubts.of_another(r.start, r.end) or doubts.is_headed(r.keyword, r.label):
                continue
            if _torn_off(text, outline, base, kids, r.label, doubts):
                continue
            listed = ", ".join(c.label for c in kids[:8])
            report.add(
                "broken_reference",
                _doubt(kids, split_label(r.label)[1], base) if not amending else "info",
                at,
                f"{word} {base.full} exists, but {r.label} does not."
                + (f" It has {listed}." if kids else " It has no numbered parts."),
                [(base.start, base.label_end)],
                r.label,
            )
        if r.this and r.status == "resolved" and r.label and r.targets:
            _self(report, text, outline, r)
        if (
            r.title
            and r.title[0] + 1 not in defined
            and r.title[0] not in defined
            and r.status == "resolved"
            and r.targets
        ):
            _title(report, text, outline, r)
        elif not amending and r.status == "resolved" and len(r.targets) == 1:
            _termination(report, text, outline, r)


def _torn_off(
    text: str, outline: Outline, base: Clause, kids: Sequence[Clause], label: str, doubts: Doubts
) -> bool:
    """Whether the part is there after all, but was not read as part of its clause."""
    head, marks = split_label(label)
    if not marks:
        cut = re.search(r"\.([A-Za-z])$", head)
        marks = (cut[1],) if cut else ()
    missing = [m for i, m in enumerate(marks) if base.marks[: i + 1] != tuple(marks[: i + 1])]
    if any(doubts.has_item(m, base.start, base.end) for m in missing[:1]):
        return True
    if kids:
        return False
    after = next(
        (c.start for c in outline.clauses if c.start > base.start and c.number and not c.marks),
        len(text),
    )
    if any(doubts.has_item(m, base.start, max(after, base.end)) for m in missing[:1]):
        return True
    return len(text[base.start : base.end].split()) < _WORDS_OF_A_HEADING


_WORDS_OF_A_HEADING = 12


_TERMINATES = re.compile(
    r"\bterminat(?:es?|ed|ion|ing)\b(?:(?!\b(?:are|is|was|were|be|been|shall|will|may|must)\b)[^.;:()]){0,40}\b(?:under|pursuant\s+to|in\s+accordance\s+with"
    r"|as\s+(?:provided|set\s+(?:out|forth))\s+in)\s+(?:the\s+(?:provisions"
    r"|terms)\s+of\s+)?\w*\s*$",
    re.IGNORECASE,
)


def _termination(report: _Report, text: str, outline: Outline, r: Reference) -> None:
    """Check that "terminated under Section 19" does not cite, say, the warranties.

    It is reported only when the cited clause never speaks of an end, and
    exactly one other clause has Termination as its heading.
    """
    if not _TERMINATES.search(text[max(0, r.mention[0] - 110) : r.start]):
        return
    target = outline.by_id[r.targets[0]]
    if target.heading is None or re.search(
        r"terminat|cancel|expir|\bend(?:s|ed)?\b|rescind|cease|withdraw|default|breach",
        text[target.start : target.end],
        re.I,
    ):
        return
    named = [
        c
        for c in outline.clauses
        if c.heading
        and c.kind in {"clause", "article"}
        and re.search(r"\bterminat", text[slice(*c.heading)], re.I)
        and outline.container(c) is outline.container(target)
    ]
    tops = [c for c in named if c.parent not in {n.id for n in named}]
    if len(tops) == 1 and tops[0] not in outline.chain(target):
        report.add(
            "reference_title_mismatch",
            "warning",
            (r.start, r.end),
            f"{_cite(r)} is cited for termination, but it is about"
            f' "{" ".join(text[slice(*target.heading)].split())}".'
            f" Termination is in {tops[0].full}.",
            [(target.start, target.label_end), (tops[0].start, tops[0].label_end)],
            r.label,
        )


def _cite(r: Reference) -> str:
    word = r.keyword.capitalize()
    return r.label if r.label.startswith(word) else f"{word} {r.label}"


def _beyond(outline: Outline, n: tuple[int, ...]) -> bool:
    """Whether the number lies past the end of its series.

    A number inside the series that was not found is more likely to have been
    misread here than left out by the drafter.
    """
    if not n:
        return False
    for depth in range(1, len(n) + 1):
        series = {
            c.number[depth - 1]
            for c in outline.clauses
            if not c.marks and len(c.number) >= depth and c.number[: depth - 1] == n[: depth - 1]
        }
        if n[depth - 1] not in series:
            return (
                len(series) > 1 and n[depth - 1] > max(series) and len(series) >= 0.8 * max(series)
            )
    return False


def _doubt(kids: Sequence[Clause], marks: Sequence[str], base: Clause) -> Severity:
    """How sure it is that a sub-clause is missing, rather than not recognised."""
    want = next(
        (m for i, m in enumerate(marks) if base.marks[: i + 1] != tuple(marks[: i + 1])), ""
    )
    styles = {style for style, _ in readings(want)}
    labels = [c.label for c in kids]
    alike = [c for c in kids if c.marks and styles & {style for style, _ in readings(c.marks[-1])}]
    asked = dict(readings(want))
    if any(value > asked.get(style, 99) for c in alike for style, value in readings(c.marks[-1])):
        return "info"  # it has (c) and (e), so (d) was probably misread
    if len(alike) > 1 and len(set(labels)) == len(labels):
        return "error"
    return "warning" if not kids else "info"


def _self(report: _Report, text: str, outline: Outline, r: Reference) -> None:
    """Check that "this Section 6.2" stands in Section 6.2."""
    target = outline.by_id[r.targets[-1]]
    if target.start <= r.start < target.end:
        return
    here = outline.at(r.start)
    chain = [c for c in outline.chain(here) if c.number and not c.marks]
    said = number(split_label(r.label)[0]) or target.number
    if not target.marks and any(c.number[: len(said)] == said for c in chain):
        return
    if not chain or target.confidence < 0.8 or r.confidence < 0.7:
        return
    report.add(
        "wrong_self_reference",
        "warning",
        (r.start, r.end),
        f'"This {" ".join(text[r.mention[0] : r.end].split())}" is written in'
        f" {_where(outline, r.start)}, not in {r.label}.",
        [(target.start, target.label_end)],
        r.label,
    )


_STOP = {
    "and",
    "or",
    "of",
    "the",
    "to",
    "for",
    "in",
    "by",
    "with",
    "on",
    "a",
    "an",
    "clause",
    "section",
    "provision",
    "general",
    "certain",
}


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2}


def _initials(a: str, b: str) -> bool:
    """Whether one is the acronym of the other: EULA, End User Licence Agreement."""
    short, long = sorted((a, b), key=len)
    return (
        re.sub(r"\W", "", short).upper()
        == "".join(w[0] for w in re.findall(r"[A-Za-z]+", long) if w.lower() not in _STOP).upper()
    )


def _title(report: _Report, text: str, outline: Outline, r: Reference) -> None:
    """Check that "clause 23 (Termination)" is about termination."""
    if r.title is None or len(r.targets) != 1:
        return
    given = text[slice(*r.title)].strip('"“”. ')
    chain = outline.chain(outline.by_id[r.targets[-1]])
    target = chain[0]
    if target.heading is None or len(given.split()) > 10:
        return
    want = _stems(given)
    if not want or re.match(r"(?:the|as|or|and|each|a|an|to|if|in)\b", given, re.I):
        return
    if any(
        c.heading
        and (want & _stems(text[slice(*c.heading)]) or _initials(given, text[slice(*c.heading)]))
        for c in chain
    ):
        return
    better = [
        c
        for c in outline.clauses
        if c.heading
        and _stems(text[slice(*c.heading)]) == want
        and c.kind in {"clause", "article", "attachment"}
    ]
    if any(c.number == target.number and c.marks == target.marks for c in better):
        return  # there are two clauses with this number, and the other one was meant
    hint = f" {better[0].full} has that heading." if len(better) == 1 else ""
    report.add(
        "reference_title_mismatch",
        "error" if better else "warning",
        r.title,
        f'{r.keyword.capitalize()} {r.label} is called "{given}" here,'
        f' but its heading is "{text[slice(*target.heading)]}".{hint}',
        [target.heading, *([better[0].heading] if len(better) == 1 and better[0].heading else [])],
        r.label,
    )


def _attachments(
    report: _Report, outline: Outline, references: Sequence[Reference], doubts: Doubts
) -> None:
    missing: dict[str, list[Reference]] = defaultdict(list)
    self_names: dict[str, set[str]] = defaultdict(set)
    cited: set[str] = set()
    for r in references:
        cited.update(r.targets)
        if r.keyword in ATTACHMENTS and r.scope == "internal" and r.status in {"missing", "listed"}:
            missing[r.label].append(r)
            if r.this:
                self_names[r.keyword].add(r.label)
    for label, group in missing.items():
        first = group[0]
        if (
            len(group) > 1
            and self_names[first.keyword] == {label}
            and all(
                r.this
                and r.status == "missing"
                and outline.container(outline.by_id.get(r.clause or "")) is None
                for r in group
            )
        ):
            # A stand-alone schedule can repeatedly call itself "this Schedule 5.1"
            # without printing a title. Leave the targets open, as for a single file.
            continue
        ours = [r for r in group if not doubts.of_another(r.start, r.end)]
        if not ours or (
            all(r.status == "missing" for r in ours)
            and doubts.is_headed(first.keyword, label, attached=True)
        ):
            continue
        first = ours[0]
        report.add(
            "missing_attachment",
            "warning",
            (first.start, first.end),
            f"{label} is referred to but is not included in this document."
            + (" It appears in a list of attachments." if first.status == "listed" else ""),
            [(r.start, r.end) for r in ours[1:]],
            label,
        )
    for c in outline.clauses:
        if (
            c.kind == "attachment"
            and c.parent is None
            and c.id not in cited
            and any(ch.isalnum() for ch in c.full.split(" ", 1)[-1])
            and " " in c.full
        ):
            inside = {d.id for d in outline.clauses if c.start <= d.start < c.end}
            if not inside & cited:
                report.add(
                    "unreferenced_attachment",
                    "info",
                    (c.start, c.label_end),
                    f"{c.full} is attached but nothing refers to it.",
                    subject=c.full,
                )


def _numbers(report: _Report, outline: Outline) -> None:
    """Report a number given to two neighbouring clauses."""
    for kids in outline.children.values():
        for a, b in pairwise(kids):
            if (
                a.number
                and a.number != (1,)  # a second "1." starts a new list
                and a.number == b.number
                and a.full == b.full  # "12.1A" follows "12.1"
                and a.marks == b.marks
                and a.kind == b.kind
                and not a.marks
            ):
                report.add(
                    "duplicate_number",
                    "warning",
                    (b.start, b.label_end),
                    f"Two clauses in a row are numbered {b.full}.",
                    [(a.start, a.label_end)],
                    b.full,
                )
