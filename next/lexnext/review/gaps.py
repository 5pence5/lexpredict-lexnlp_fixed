# ruff: noqa: RUF001
"""Checks for what is missing: blanks, attachments, and clauses that such a contract usually has."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from lexnext.core.model import Span

from .contract import Contract, rx
from .liability import ANY_LIMIT
from .model import Point, Quote

# -- blanks ---------------------------------------------------------------------------

_BLANK: Final = rx(
    r"""_{3,}(?:\s+_{2,})*|\[[●•■▪_\s]*\]|\[\s*(?:insert
        |enter|name|date|amount|address|figure|number|tbd|to\s+be\s+(?:\w+))\b[^\][]{0,80}\]
        |(?<=[:(\[|])\s*to\s+be\s+determined\b"""
)
_SIGNING: Final = rx(
    r"""\b(?:in\s+witness|by|name|title|signed|signature|sign|witness|date|dated|attest|its
        |print(?:ed)?|authori[sz]ed|notary|sworn|commission\s+expires|per|tel|phone|fax
        |e-?mail|attn|attention|seal|telephone|facsimile|mobile|zip|day\s+of|(?:common
        |corporate|company)\s+seal|approved\s+by|please\s+print)\b\W*$"""
)
_LABEL: Final = rx(
    r"\b(?:date|name|title|by|its|tel(?:ephone)?|phone|fax|facsimile|e-?mail|address)\s*:\s*$"
)
_FORM_LINE: Final = rx(
    r"\bsignatures?\b|\bplease\s+print\b|\bcommon\s+seal\b|\bprinted\s+name\b"
    r"|\btitle/position\b|\bwitness\s+name\b|(?<!\w)/s/"
)
_REDACTED: Final = re.compile(r"\[\s*\*(?:\s*\*)*\s*\]|\*{3,}")
_END_MATTER: Final = rx(
    r"\bduly\s+authori[sz]ed\s+representatives?\b|\bin\s+witness\s+whereof\b"
    r"|\bexecuted\s+(?:by\s+the\s+parties|as\s+(?:a\s+deed|of))"
    r"|\bauthori[sz]ed\s+signator|^\s*signed\s+(?:for|by)\b"
)


def blanks(contract: Contract) -> Iterator[Point]:
    """Find places that nobody filled in."""
    text = contract.text
    # "[ ] Yes [ ] No" are boxes to tick.
    boxes = re.search(r"\[[\s_]*[xX][\s_]*\]|\[[\s_]*\]\s*(?:Yes|No)\b", text) is not None
    redacted = boxes or _REDACTED.search(text) is not None
    found = []
    for match in _BLANK.finditer(text):
        lead = text[max(0, match.start() - 300) : match.start()].rpartition("\n")[2]
        after = text[match.end() : match.end() + 300].partition("\n")[0]
        if _SIGNING.search(lead) and not re.search(r"[a-z]{3,}\s+[a-z]{2,}\s+[a-z]{2,}\s+", lead):
            continue
        if _LABEL.search(lead) or (
            re.search(r"\b\d{1,3}\s*$", lead) and re.search(r"_\s+_", match[0])
        ):
            continue  # a signature, or a line for initials beside a page number
        if re.match(r"[\w$£€.,/-]+_{2,}", after) or re.search(r"_{2,}[\w$£€.,/-]+$", lead):
            continue  # "____30____" is filled in
        if re.match(r"\s*\*", after) or re.search(
            r"\b(?:removed|redacted|omitted)\b", match[0], re.I
        ):
            continue  # a footnote rule, or words taken out for publication
        if _FORM_LINE.search(text, max(0, match.start() - 60), match.end() + 60):
            continue
        box = re.fullmatch(r"\[[\s_]{0,3}\]", match[0]) is not None
        if box and (
            boxes or re.search(r"\b(?:check|tick)\s+(?:one|box|the)\b", lead + after, re.I)
        ):
            continue
        if match[0].startswith("[") and not re.search(r"[A-Za-z_]", match[0]) and redacted:
            continue  # a box, or words taken out for publication
        if len(re.findall(r"[A-Za-z]{2,}", lead + after)) < 5:
            continue  # a ruled line, a table or a signature
        if box and lead.rfind("“") > lead.rfind("”"):
            continue  # a word left out of a quotation
        if _END_MATTER.search(text[max(0, match.start() - 500) : match.start()]):
            continue
        found.append(match)
    if not found:
        return
    outside = [m for m in found if not contract.attachment_at(m.start())]
    found = outside or found
    many = len(found) > 12
    shown: list[Quote] = []
    for match in found:
        sentence = contract.sentence_at(match.start())
        if sentence is None:
            continue
        begin = max(sentence.start, match.start() - 90)
        if begin > sentence.start:
            begin = text.find(" ", begin) + 1
        end = min(sentence.end, match.end() + 70)
        if end < sentence.end:
            end = max(match.end(), text.rfind(" ", match.end(), end))
        if not shown or begin > shown[-1].end:
            shown.append(contract.quote(begin, end))
        if len(shown) == 5:
            break
    if not shown:
        return
    count = f"{len(found)} places are" if len(found) > 1 else "One place is"
    yield Point(
        check="blanks",
        group="gap",
        title=f"{count} still blank."
        + (" It may be an unfilled form." if many else "")
        + ("" if outside else " All are in the attachments, which may be forms for later use."),
        why="Fill them in or strike them out before anyone signs.",
        quotes=tuple(shown),
        sure=bool(outside),
        weight=75,
    )


# -- drafting faults ---------------------------------------------------------------------

_FAULTS: Final[dict[str, tuple[str, int]]] = {
    "broken_reference": ("It refers to a clause that does not exist.", 64),
    "blank_reference": ("A clause number was left blank.", 66),
    "wrong_self_reference": ("A clause gets its own number wrong.", 40),
    "reference_title_mismatch": ("A reference gives one clause’s number and another’s title.", 58),
    "duplicate_definition": ("One term has two meanings.", 70),
    "duplicate_number": ("Two clauses have the same number.", 45),
    "circular_definition": ("A definition refers back to itself.", 50),
}


def drafting(contract: Contract) -> Iterator[Point]:
    """Pass on the drafting faults that the terms extractor is fairly sure of."""
    missing = []
    kind = kind_of(contract)
    for item in contract.result.of_kind("finding.drafting"):
        fault = getattr(item.value, "fault", "")
        if not getattr(item.value, "likely", False) and not (
            fault == "missing_attachment" and _said_attached(contract, item.value)
        ):
            continue
        if fault == "broken_reference" and kind is not None and kind.name == "amendment":
            continue  # its numbers belong to the contract it changes
        if _no_fault(contract, fault, item.start, item.evidence):
            continue
        if fault == "missing_attachment":
            missing.append(item)
        elif fault in _FAULTS:
            title, weight = _FAULTS[fault]
            quotes = [_line(contract, item.start, item.end)]
            quotes += [_line(contract, s.start, s.end) for s in item.evidence[:1]]
            if fault == "duplicate_number":  # the bare numbers would say nothing
                quotes = [
                    contract.quote(q.start, min(len(contract.text), q.start + 120)) for q in quotes
                ]
            yield Point(
                check=fault,
                group="contradiction" if fault == "duplicate_definition" else "gap",
                title=title,
                why=str(getattr(item.value, "message", "")),
                quotes=tuple(dict.fromkeys(quotes)),
                weight=weight,
            )
    if missing:
        missing = [m for m in missing if not _is_this_text(contract, m.text)]
    if missing:
        names = list(dict.fromkeys(str(getattr(m.value, "subject", "") or m.text) for m in missing))
        listed = ", ".join(names[:6]) + (" and others" if len(names) > 6 else "")
        yield Point(
            check="missing_attachment",
            group="gap",
            title=f"Not in this text: {listed}.",
            why="The contract relies on it. Ask for it if it was not sent. It may hold terms.",
            quotes=tuple(_line(contract, m.start, m.end) for m in missing[:3]),
            weight=55,
        )


_OF_A_RULE: Final = rx(
    r"[^.;]{0,20}(?:\.\d+[^.;]{0,30})?\bof\s+(?:Regulation\s+\w|(?:the\s+)?\d+\s+[CU]\.)"
)
_OF_A_BOOK: Final = re.compile(
    r"""(?:[A-Z][a-z]+\s+)?[\w.]*\w(?:(?:,|\s+and|\s+or)\s+[\w.]*\w){0,4}\s+of\s+
        (?!(?:Attachment|Schedule|Exhibit|Annex|Appendix|Agreement|Contract|Part|Section)\b)
        [A-Z][a-z]+\s+[A-Z][a-z]+""",
    re.X,
)
""""Annexes 4.10 and 4.11 of Managing Public Money": another publication."""


def _no_fault(contract: Contract, fault: str, start: int, evidence: Sequence[Span]) -> bool:
    """Tell a finding that is right about the words and still no fault."""
    text = contract.text
    if fault == "broken_reference":  # "sections 215.2(e)(1) and (m) of Regulation O"
        return _OF_A_RULE.match(text, start) is not None
    if fault == "blank_reference":  # "Appendix ___: Form of Release" is the heading of a form
        return re.match(r"\w+\s*_+\s*:", text[start : start + 60]) is not None
    if fault == "missing_attachment":
        if _OF_A_BOOK.match(text, start):
            return True
        if re.match(
            r"(?:\w+\s+)?\w+\s+(?:to|of)\s+the\s+(?!Agreement\b|Contract\b)[A-Z]",
            text[start : start + 60],
        ):
            return True  # "Exhibit A to the Debenture" belongs to another document
        return re.match(r"[\w.]*-\d", text[start : start + 12]) is not None  # "Schedule K-1"
    if fault == "duplicate_number":  # "7. A. Representations" and "7. B. Covenants"
        # "2. Processing 1. Details" and "7. Authority. 9. Insolvency" are lists within lists, or
        # columns that were read across.
        return any(
            re.match(r"\s*(?:section\s+)?[\d.]+\s+[A-Z][.)]\s", text[s : s + 30], re.I)
            or re.match(r"\s*\d+\.\s+(?:[A-Z][\w&’'-]*\.?\s+){1,5}\d+\.\s", text[s : s + 100])
            for s in (start, *(e.start for e in evidence))
        )
    if fault == "duplicate_definition":
        lines = [_line(contract, s, s + 1).text for s in (start, *(e.start for e in evidence))]
        years = [set(re.findall(r"\bAct\s+of\s+(\d{4})\b", line)) for line in lines]
        # The same statute twice, or a rule that lets a term grow with the shares.
        return bool(years and set.intersection(*years)) or any(
            re.search(r"\bdeemed\s+(?:to\s+(?:refer|include|mean)|(?:an?\s+)?[“\"])", line)
            for line in lines
        )
    return False


def _said_attached(contract: Contract, value: object) -> bool:
    """Tell whether any mention says "attached as Exhibit A". The finding looks at the first.

    A name in capitals or at the start of a line may be the attachment itself.
    """
    name = str(getattr(value, "subject", ""))
    if not name:
        return False
    words = r"\s+".join(map(re.escape, name.split()))
    attached = rf"\b(?:attached|annexed)(?:\s+hereto)?(?:\s+(?:as|at|in|to))?\s+{words}\b"
    capitals = r"\s+".join(map(re.escape, name.upper().split()))
    title = rf"(?m:^)[^\w\n]*(?i:{words})\b|\b{capitals}\b"
    if re.search(title, contract.text):
        return False
    return re.search(attached, contract.text, re.I) is not None


def _is_this_text(contract: Contract, name: str) -> bool:
    """Tell a schedule that was sent alone, and so starts "This Schedule 5 sets out"."""
    words = r"\s+".join(map(re.escape, name.split()))
    return re.search(rf"\bthis\s+{words}\b", contract.text[:5000], re.I) is not None


def _line(contract: Contract, start: int, end: int) -> Quote:
    sentence = contract.sentence_at(start)
    if sentence is None:
        return contract.quote(start, end)
    return contract.quote_around(sentence, start - sentence.start, end - sentence.start)


# -- clauses that are usually there ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Usual:
    """A clause that a sort of contract usually has."""

    name: str
    types: tuple[str, ...]
    words: re.Pattern[str]
    """If any of these is in the text, nothing is said to be missing."""
    why: str
    weight: int


_USUAL: Final[dict[str, Usual]] = {
    u.name: u
    for u in (
        Usual(
            "governing law",
            ("governing_law",),
            rx(
                r"\bgovern(?:ed|ing|s)\b[^.]{0,200}\blaws?\b"
                r"|\blaws?\s+of\b[^.]{0,120}\b(?:govern|apply|appl(?:y|ies)"
                r"|constru\w+)|\b(?:constru|interpret"
                r"|enforce)\w+\b[^.]{0,200}\blaws?\b|\bproper\s+law\b"
                r"|\bapplicable\s+law\s+(?:is|shall|:)"
                r"|\blaws?\b[^.]{0,60}\bshall\s+(?:govern|apply)"
            ),
            "Without it, a court must first work out which country’s or state’s law applies.",
            58,
        ),
        Usual(
            "limit on liability",
            ("limitation_of_liability",),
            ANY_LIMIT,
            "Without a limit, one mistake can cost far more than the contract is worth.",
            66,
        ),
        Usual(
            "way to end it",
            ("termination", "term", "events_of_default"),
            rx(
                r"\bterminat\w+|\bcancel(?:s|led|ed|lation)?\b|\bexpir\w+"
                r"|\bwithdraw\w*|\brescind\w*|\bat\s+will\b|\bshall\s+(?:continue"
                r"|remain)\s+in\b|\bresign\w*|\bcome\s+to\s+an\s+end"
            ),
            "It does not say how or when anyone can leave.",
            64,
        ),
        Usual(
            "duty to keep information secret",
            ("confidentiality",),
            rx(
                r"\bconfiden\w+|\bnon-?disclos\w+|\bproprietary\s+information"
                r"|\btrade\s+secrets?|\bnot\s+(?:\w+\s+){0,3}disclose"
            ),
            "Either side may be free to pass on what it learns.",
            48,
        ),
    )
}


@dataclass(frozen=True, slots=True)
class Kind:
    """A sort of contract, how its title shows, and what it usually has."""

    name: str
    title: re.Pattern[str]
    usual: tuple[str, ...]


_TRADE: Final = (
    "governing law",
    "limit on liability",
    "way to end it",
)
KINDS: Final = (
    Kind(
        "amendment",
        rx(
            r"\b(?:amend\w*|amending|addendum|supplement\w*|variation|novation|waiver"
            r"|extension|renewal|side\s+letter|joinder|termination\s+agreement)\b"
        ),
        (),
    ),
    Kind(
        "part of another contract",
        rx(
            r"\b(?:statement\s+of\s+work|work\s+order|purchase\s+order|order\s+form"
            r"|schedule|exhibit\s+[a-z]\s+to|annex)\b"
        ),
        (),
    ),
    Kind(
        "confidentiality agreement",
        rx(r"\b(?:non-?disclosure|confidentiality|NDA)\b"),
        ("governing law",),
    ),
    Kind(
        "award of shares",
        rx(
            r"""\b(?:restricted|performance|phantom)\s+(?:stock|share|unit)s?\b|\bstock\s+(?:option
                |unit|appreciation|award)|\bshare\s+award|\baward\s+(?:agreement|certificate)
                |\boption\s+agreement|\bincentive\s+(?:stock|plan)|\bwarrants?\b"""
        ),
        (),
    ),
    Kind(
        "employment contract",
        rx(r"\b(?:employment|service\s+agreement\s+with|executive|severance|directors?[’']?s?)\b"),
        ("governing law", "way to end it"),
    ),
    Kind(
        "loan or guarantee",
        rx(
            r"\b(?:loan|credit|promissory|note|guarant(?:y|ee)|security|pledge"
            r"|mortgage|indenture|bond)\b"
        ),
        ("governing law",),
    ),
    Kind("lease", rx(r"\b(?:lease|tenancy|sublease)\b"), ("governing law",)),
    Kind(
        "sale of a company or assets",
        rx(
            r"\b(?:merger|share\s+(?:purchase|sale)|(?:stock|securities|unit|interests?)\s+purchase|asset\s+purchase"
            r"|purchase\s+and\s+sale|subscription|acquisition)\b"
        ),
        ("governing law",),
    ),
    Kind(
        "venture between owners",
        rx(
            r"\b(?:joint\s+venture|partnership|shareholders?|stockholders?"
            r"|operating\s+agreement|joint\s+filing|cooperation|voting)\b"
        ),
        ("governing law",),
    ),
    Kind("settlement", rx(r"\b(?:settlement|release|consent\s+decree|compromise)\b"), ()),
    Kind(
        "commercial contract",
        rx(
            r"""\b(?:services?|consult\w+|hosting|outsourc\w+|development|manufactur\w+
                |supply|software|support|collaboration|maintenance|technology)\b"""
        ),
        (*_TRADE, "duty to keep information secret"),
    ),
    Kind(
        "commercial contract",
        rx(
            r"\b(?:services?|supply|distribut\w+|resell\w+|licen[cs]\w+|manufactur\w+"
            r"|consult\w+|hosting|maintenance|outsourc\w+|development|marketing"
            r"|sponsor\w+|endorsement|promotion|agency|franchise|affiliate"
            r"|co-?branding|content|collaboration|transportation|support|software"
            r"|advertising|purchase|sales?|strategic\s+alliance|alliance|web\s?site)\b"
        ),
        _TRADE,
    ),
)


def kind_of(contract: Contract) -> Kind | None:
    """Return what sort of contract the title says this is."""
    for line in _titles(contract.text):
        for kind in KINDS:
            if kind.title.search(line):
                job = kind.name == "commercial contract" and _A_JOB.search(contract.text[:3000])
                return next(k for k in KINDS if k.name == "employment contract") if job else kind
    return None


_A_JOB: Final = rx(r"\(\s*(?:the\s+)?[“\"](?:the\s+)?(?:executive|employee)[”\"]")


_TITLE: Final = rx(
    r"\b(?:agreement|contract|lease|licen[cs]e|deed|note|guaranty|guarantee|terms"
    r"|undertaking|option|award|warrant|amendment|addendum|memorandum|statement\s+of\s+work|order)\b"
)


def _looks_like_a_title(line: str) -> bool:
    """Tell a title from a line of running text that has the word "Agreement" in it."""
    long = re.findall(r"[^\W\d_]{4,}", line)
    small = sum(word[0].islower() for word in long)
    if line[0].islower() or line[-1] in ",;":
        return False
    return small == 0 or (len(long) <= 5 and line[0].isupper() and line[-1].isalpha())


def _titles(text: str) -> Iterator[str]:
    lines = [" ".join(line.split()) for line in text[:3000].splitlines()]
    lines = [line for line in lines if re.search(r"[A-Za-z]{3}", line)][:25]
    for before, line, after in zip(["", *lines], lines, [*lines[1:], ""], strict=False):
        if (
            _TITLE.search(line)
            and len(line) <= 90
            and _looks_like_a_title(line)
            and not re.search(r"\b(?:this|dated|between)\b.{20}", line, re.I)
        ):
            alone = len(line.split()) <= 2
            near = [part if alone and len(part) < 60 else "" for part in (before, after)]
            yield f"{near[0]} {line} {near[1]}"
    opening = re.search(
        r"\b[Tt](?:his|HIS)\s+((?:[A-Z][\w-]*\s+){0,8}(?:A(?:greement|GREEMENT)"
        r"|C(?:ontract|ONTRACT)|L(?:ease|EASE)|D(?:eed|EED)))",
        text[:6000],
    )
    if opening:
        yield " ".join(opening[1].split())


_ELSEWHERE: Final = rx(
    r"""\b(?:terms?|provisions?|conditions)\s+(?:and\s+\w+\s+)?of\s+(?:the|that\s+certain
        |such)\s+(?:\w+\s+){0,4}?(?:master|framework|general|standard|principal|main
        |underlying)\b
    |\b(?:incorporated|incorporates)\b[^.]{0,60}\bby\s+reference\b[^.]{0,100}\b(?:terms
        |agreement)\b|\bgeneral\s+terms\s+and\s+conditions\b|\bmaster\s+(?:\w+\s+)?agreement\b"""
)
_SHORTEST: Final = 6000


def usual_clauses(contract: Contract, kind: Kind | None) -> tuple[list[Point], list[str]]:
    """Return the usual clauses that were not found, and why others were not looked for."""
    if kind is None:
        return [], ["Usual clauses: the title does not show what sort of contract this is."]
    if not kind.usual:
        return [], [f"Usual clauses: not expected in this sort of document ({kind.name})."]
    if len(contract.text) < _SHORTEST:
        return [], ["Usual clauses: the text is too short to expect them."]
    if _ELSEWHERE.search(contract.text):
        return [], ["Usual clauses: some terms stand in another document."]
    types = {
        e.kind.removeprefix("clause.")
        for e in contract.result.of_kind("clause")
        if e.kind != "clause.unknown"
    }
    out = []
    article = "An" if kind.name[0] in "aeiou" else "A"
    for name in kind.usual:
        usual = _USUAL[name]
        by_type, by_words = types & set(usual.types), usual.words.search(contract.text)
        if by_words:
            continue
        out.append(
            Point(
                check="missing_clause",
                group="gap",
                title=f"No {usual.name} was found.",
                why=f"{article} {kind.name} usually has one. {usual.why}",
                sure=not by_type,
                weight=usual.weight,
            )
        )
    return out, []
