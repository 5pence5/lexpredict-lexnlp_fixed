# SPDX-License-Identifier: MIT
"""Checking the names that were read, once the whole contract has been seen.

Most wrong lists hold one name too many: a job title, a heading or an address. This
takes headings off the front of names and drops what cannot be a party.
"""

from __future__ import annotations

import re

from .introduction import Draft, clean
from .legal_forms import FORM_RE, GOVERNMENT_RE, strip_form
from .names import has_form, looks_organisational
from .places import PLACE

# Words before a name that belong to the sentence or the heading.
_LEAD = re.compile(
    r"(?:(?:and|to|for|by|from|with|of|that)\s+(?=[A-Z])"
    rf"|[A-Z]{{1,2}}\d[\dA-Z]?\s\d[A-Z]{{2}},?\s+(?:(?i:{PLACE}),?\s+)?and\s+"
    r"|RECITALS?:?\s+(?:[A-Z1]\.\s+)?"
    r"|(?:EXHIBIT|Exhibit)\s+\d[\w.()\-]*\s+"
    r"|(?:(?:FIRST|SECOND|JUNIOR|SENIOR)\s+LIEN\s+)?"
    r"(?:COLLATERAL|ADMINISTRATIVE|ESCROW|PAYING)\s+AGENT:?\s+(?=[A-Z])"
    r"|(?:INC\.?|LLC|L\.?P\.?|CORP\.?|LTD\.?)\s+(?=[A-Z]))+"
)
_TITLES = (
    r"(?:chairman|chairwoman|chair|chmn|president|vice|senior|executive|chief|officer|ceo|cfo|coo|"
    r"director|managing|manager|secretary|treasurer|general|counsel|partner|member|board|authori[sz]ed|"
    r"signatory|assistant|associate|financial|operating|legal|compliance|corporate|founder|sole|co)"
)
_JOB_LEAD = re.compile(rf"(?i:(?:{_TITLES}|portfolio)\s+(?:and\s+|of\s+the\s+)?){{2,}}(?=[A-Z])")
_JUNK = re.compile(
    rf"(?i)(?:(?:{_TITLES}|controller)(?:[\s,&/\-]+(?:amp;\s*)?(?:and\s+|of\s+the\s+)?|$))+$"
    r"|(?:on\s+)?behalf\s+of\b"
    r"|(?:please|pursuant|total|clawback|guarantees|registrant|whereas|sincerely|regards|"
    r"notwithstanding)\b(?!\s+(?:inc|llc|corp|ltd|limited|holdings|group|energy))"
    r"|(?:initial\s+purchasers|(?:the\s+)?(?:financial\s+institutions?|entities|persons|companies|parties)\s+(?:listed|party|named|set)|introduction$|job\s+title|statement\s+of|and\s+jurisdiction|"
    r"the\s+(?:company|bank)$|"
    r"the$|"
    r"will\s+be\s|to\s+be\s|shall\s|code\s+of\s|the\s+termination|general\s+release|fixture\s+filing|"
    r"deed\s+of\s+trust|table\s+of\s+contents|signature\s+page)"
    r"|(?:rights|shares|units|options|awards?)\s+(?:not|non)\b"
    r"|(?:inc|llc|corp|ltd|l\.?p|co)\.?,?\s+as$|notice\s+of\b|(?:stock\s+)?purchase\s+rights?$"
    r"|(?:where|when|if|unless|upon)\s+the\s|.*\b(?:fax|facsimile|telephone|telecopier)\b|(?:survey\s+)?works$"
    r"|preliminary\s+statements?$|recitals?\d*$|guidance(?:\s+notes?)?$|situated$|registered\s+number$|(?:work|purchase)\s+orders?$"
    r"|purchase\s+of\s|(?:[\w]+\s+){0,3}act$|(?:[\w]+\s+){0,4}(?:user\s+)?licen[cs]e$|(?:health|safety)$|government\s+and\s"
    r"|under\s+the\b|collectively\b|announcement\b|termination\s+of\b|(?:services?|add)$"
    r"|(?:compensation\s+|audit\s+)?committee\b|s\.?\s?\u00e0\s?r\.?\s?l\.?$"
    r"|(?:covered|eligible|participating|existing|each|such|several)\s+(?:employees?|persons?|participants?|purchasers?|lenders?|holders?)$"
    r"|articles\s+of\s+association|.*\.—"
    r"|.*['\u2019]s\s+(?:social|series|common|preferred|board|obligations|successors)\b"
    r"|(?:[\w\-]+\s+){0,4}(?:agreement|amendment|indenture|supplement|certificate|address|proxy)$"
    rf"|{PLACE}\s+(?:limited\s+liability\s+company|(?:limited\s+|general\s+)?partnership|"
    r"corporation|limited\s+partnership|banking\s+corporation)$"
    r"|(?:(?:one|two|three|four|five|\d+)\s+[\w\s]{2,25}\s(?:center|centre|plaza|square|place|park|"
    r"tower|towers|street|avenue)$)"
    r"|(?!.*\b(?:trust|fund|series)\b)[\w\s]{2,30}\s+[a-z]{2}\d[\w\-]*$"
)
# "New Hyde Park, New York 11042"
_IN_ADDRESS = re.compile(rf",?\s{{1,20}}(?:{PLACE}|[A-Z]{{2}})\s{{1,20}}\d{{5}}\b")
_LAW_FIRM = re.compile(
    r"(?i)(?:\bcop(?:y|ies)\b[^.;]{0,60}\bto\b|\breturn\s+to\b|\bprepared\s+by\b)[\s\S]{0,60}$"
)
# A place that only completes a description: "resident in the State of Florida".
_WITHIN = re.compile(
    r"(?i)(?:\b(?:in|of|under)\s+(?:the\s+)?|\bstate\s+of\s+[\w\s]{3,20},\s*|\blaws\b[^.;()]{0,60})$"
)


def _is_junk(text: str, draft: Draft) -> bool:
    name = draft.name or ""
    before = re.sub(r"\s+", " ", text[max(0, draft.start - 400) : draft.start])[-120:]
    if not has_form(name) and _IN_ADDRESS.match(text, draft.end):
        return True
    if GOVERNMENT_RE.match(name) or re.match(r"(?i)united\s+states\s+of\s+america$", name):
        return bool(_WITHIN.search(before)) and not has_form(name)
    if _JUNK.match(name) and not re.match(rf"(?i){_TITLES}\b.*\b(?:inc|llc|ltd)\b", name):
        return True
    if FORM_RE.fullmatch(name):
        return True
    return looks_organisational(name) and bool(_LAW_FIRM.search(before)) and not draft.aliases


# "SHARE UNIT PROGRAM ALDER CORPORATION": the title of the document runs into the name.
_TITLED = re.compile(r"\b(?i:agreement|program|plan|lease|guaranty|guarantee|deed|contract)\s+\S")


def _ends_with(name: str, other: str) -> bool:
    return len(name) > len(other) and name.lower().endswith(" " + other.lower())


def _is_tail(text: str, draft: Draft, names: list[str]) -> bool:
    """Tell whether a name is the end of another party's name, printed over two lines."""
    longer = [n for n in names if draft.name and _ends_with(n, draft.name)]
    printed = clean(text[max(0, draft.start - 80) : draft.end]).lower() if longer else ""
    return any(printed.endswith(n.lower()) for n in longer)


def _is_two(name: str, names: list[str]) -> bool:
    """Tell whether a name is two others, read across the columns of a signature page."""
    low = name.lower()
    return any(
        low == f"{a} {b}".lower()
        for a in names
        if low.startswith(f"{a} ".lower())
        for b in names
        if a != b
    )


def _incorporated(name: str) -> bool:
    return bool(re.search(r"(?i)\b(?:inc(?:orporated)?|corp(?:oration)?|co(?:mpany)?)\.?$", name))


def tidy(text: str, drafts: list[Draft]) -> list[Draft]:
    """Return ``drafts`` with clean names, without those that cannot be parties."""
    out: list[Draft] = []
    for draft in drafts:
        if draft.name:
            lead = _LEAD.match(draft.name) or (
                _JOB_LEAD.match(draft.name) if draft.source == "signature" else None
            )
            rest = draft.name[lead.end() :] if lead else ""
            if lead and len(rest) > 3 and looks_organisational(rest):
                at = text.find(rest.split()[0], draft.start, draft.end)
                if at >= 0:
                    draft.name, draft.start = clean(text[at : draft.end]), at
            if not draft.sure and _is_junk(text, draft):
                continue
            # The signature block may print "Corp." for the "Inc." of the opening.
            if draft.source == "signature" and any(
                d.name
                and d.source == "introduction"
                and _incorporated(d.name)
                and _incorporated(draft.name)
                and strip_form(d.name).lower() == strip_form(draft.name).lower()
                for d in out
            ):
                continue
        out.append(draft)
    names = [d.name for d in out if d.name]
    return [
        d
        for d in out
        if not (d.name and _TITLED.search(d.name) and any(_ends_with(d.name, n) for n in names))
        and not (d.source == "signature" and _is_two(d.name or "", names))
        and not _is_tail(text, d, names)
    ]
