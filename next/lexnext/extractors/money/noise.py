"""Tell figures that only look like money or shares from real ones.

Contracts hold many numbers beside letters that also stand for a currency: a room, a docket, a
drawing, a post office box. Scans leave signs that mean nothing. Laws are cited as "417/2015",
which is not a fraction. The rules here look at the shape of the text right around a figure.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["is_cited_number", "is_debris", "is_label", "is_printed_matter", "repaired"]

_LETTERS: Final = str.maketrans("OoIl", "0011")
# "£1O,500", "Rs. 7,00,00O/-", "l8%": letters that a scanner put in place of digits.
_DAMAGED = re.compile(
    r"(?:(?<=[$£€₹])|(?<=[$£€₹] )|(?<=\bRs\.)|(?<=\bRs\. )|(?<=\bRs )|(?<=\b[A-Z]{3} ))"
    r"(?=[OoIl.,]{0,8}\d)(?=[\d.,]{0,20}[OoIl])[\dOoIl][\dOoIl.,]{0,20}(?<![.,])(?![^\W\d_])"
    r"|(?<![\w.,/-])[Il](?=\d ?(?:\([a-z]{3,10}\) ?)?(?:%|per ?cent\b))"
    r"|(?<![\w.,/-])(?=[OoIl.]{0,4}\d)(?=[\d.]{0,6}[OoIl])[\dOoIl][\dOoIl.]{0,6}(?=[ ]?%)"
)


_LAKHS = re.compile(r"(?<=\d)1(?=acs?\b)|(?<=\d )1(?=akhs?\b)")  # "Rs. 6120.451acs"


def repaired(text: str) -> tuple[str, list[int]]:
    """Return the text with misread digits put right, and where. No position moves."""
    places: list[int] = []

    def mend(found: re.Match[str]) -> str:
        places.append(found.start())
        return found[0].translate(_LETTERS)

    text = _DAMAGED.sub(mend, text)
    if "1ac" in text or "1akh" in text:
        text = _LAKHS.sub("l", text)
    return text, places


_CITED = re.compile(
    r"(?:\b(?:no|nos|nr|regulations?|directives?|decisions?|resolutions?|cases?|acts?|decrees?|"
    r"orders?|laws?|circulars?|rules?|treat(?:y|ies)|reg)\b\.?|\((?:EU|EC|EEC|Euratom)\))"
    r"[ \t]*(?:\((?:EU|EC|EEC|Euratom)\)[ \t]*)?(?:nos?\.?[ \t]*)?$",
    re.IGNORECASE,
)


def is_cited_number(text: str, start: int, below: str) -> bool:
    """Tell "Regulation 417/2015" from a fraction. ``below`` is what follows the stroke."""
    if len(below) == 4 and below[:2] in {"19", "20"}:
        return True
    return bool(_CITED.search(text, max(0, start - 45), start))


_LABELLED = re.compile(
    r"\b(?:P\.?\s?O\.?\s?Box|box|room|suite|flat|floor|gate|platform|drawings?|dwg|docket|case|"
    r"model|type|grade|size|parcel|plot|route|highway|ref(?:erence)?|serial|file|form|version|catalogue|part)"
    r"(?:\s+(?:no|nos|number)\b\.?)?[ \t:#]*$",
    re.IGNORECASE,
)
_POSTCODE = re.compile(r"\b[A-Z]{1,2}\d[\dA-Z]? \d[A-Z]{2}\b")  # "DM7 2BP"
_DOCKET = re.compile(r"(?<![\d,.])\d{2,4}-\d{1,6}$")


def is_label(text: str, start: int, end: int) -> bool:
    """Tell "Room 12 USD Hall", "drawing SEK 4502" and "No. 2016-014 RM" from money."""
    if text[start] in "$£€¥₹" or not any(c.isalpha() for c in text[start:end]):
        return False
    if _LABELLED.search(text, max(0, start - 40), start):
        return True
    code = _POSTCODE.search(text, max(0, start - 5), end + 5)
    if code and code.start() < end and code.end() > start and text[start:end].isascii():
        return True
    digits = re.match(r"\d+", text[start:end])
    joined = _DOCKET.search(text, max(0, start - 6), start + digits.end()) if digits else None
    return joined is not None and joined.start() < start


_ODD = re.compile(r"[~&{}\\^#]|\*[&$]")
_DAY = re.compile(r"\W{0,3}(?:day\b|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)")
_SIGN = re.compile(r"[$£€¢%¤]")


def is_debris(text: str, start: int, end: int) -> bool:
    """Tell what a scanner made of a stamp, a map or a signature from an amount."""
    before, after = text[max(0, start - 3) : start], text[end : end + 3]
    written = text[start:end]
    if "¤" in before or "¤" in after or "¤" in written:
        return True  # the outline of a road sign on a map
    if written[-1] == "%":
        return after[:1] in {"~", "%"}
    if not _SIGN.search(written):
        return False
    joined = re.search(r"[^\W\d_]{4}$", text[max(0, start - 4) : start])
    if written[0] in "$£€" and written[1:2].isspace() and joined:
        return True  # "SUPPLIER DUTIE$"
    if written[-1] in "£€" and re.match(r"[a-z]", after):
        return True  # "1£ea.se"
    if written[-1] == "¢" and _DAY.match(text, end):
        return True  # "this 14¢" day of June"
    if len(_ODD.findall(text, max(0, start - 25), end + 25)) > 3:
        return True
    if written[0] == "." and re.search(r"[^\W\d_][.,]?$", before):
        return True  # "I.6¢"
    if written[0].isdigit() and re.search(r"[^\W\d_]$", before) and written[-1] in "$£€¢":
        return True  # "t4£."
    if re.fullmatch(r"\$\s?\.\d", written) and after[:1] == ".":
        return True  # "$.0. 1998", the Statutes of Ontario
    run = text[max(0, start - 40) : start].rpartition(" ")[2].split("\n")[-1].split("\t")[-1]
    run += written + re.split(r"\s", text[end : end + 40], maxsplit=1)[0]
    return len(re.findall(r"\d[$£€]\d", run)) > 0 and len(_SIGN.findall(run)) > 2


_STAMP = re.compile(
    r"\bstamp\s+papers?\b|\bnon[ -]?judicial\b|\btowards\s+stamp\s+duty\b", re.IGNORECASE
)
_COVER = re.compile(
    r"\bcrown\s+copyright\b|©|\bISBN\b|\bISSN\b|\bbooksellers?\b|\bbookshop\b|\bCmn?d?\.? \d{2,4}\b"
    r"|\bstationery\s+office\b",
    re.IGNORECASE,
)
_RECYCLED = re.compile(r"[ \t]+(?:recycled|post-consumer|recovered)\b", re.IGNORECASE)
_NEAR_TOP = 3000
_LINE = 400


def is_printed_matter(text: str, start: int, end: int) -> bool:
    """Tell the value of stamp paper or the price on a cover, which no party owes the other."""
    if text[end - 1] == "%":
        asked = re.search(r"\b(?:shall|must|least|minimum)\b", text[max(0, start - 80) : start])
        return not asked and bool(_RECYCLED.match(text, end))
    line = text.rfind("\n", max(0, start - _LINE), start) + 1 or max(0, start - _LINE)
    stop = text.find("\n", end, end + _LINE)
    stop = min(len(text), end + _LINE) if stop < 0 else stop
    if _STAMP.search(text, max(line, start - 60), min(stop, end + 60)):
        return True
    alone = not re.search(r"[^\W\d_]{3}", text[line:start] + text[end:stop])
    if _STAMP.search(text, max(0, start - 150), end + 150) and (alone or text[line:stop].isupper()):
        return True
    if start > _NEAR_TOP and len(text) - end > _NEAR_TOP:
        return False
    if start == line and "gazette" in text[max(0, start - 150) : start].casefold():
        return True
    rest = _COVER.sub("", text[line:start] + text[end:stop])
    alone = not re.search(r"[^\W\d_]{3}", rest.replace(" net", ""))
    return alone and bool(_COVER.search(text, max(0, start - 150), end + 60))
