# SPDX-License-Identifier: MIT
"""Tell from the titles that an amendment is about another agreement.

Deals come with many papers of one date between the same parties. An amendment
to the security agreement must not change the credit agreement, though both have
a Section 6. Two titles clash only if both say what they are and share no word.
"""

from __future__ import annotations

import re

_KIND = (
    r"(?:AGREEMENT|GUARANTY|GUARANTEE|LEASE|PLAN|INDENTURE|CONTRACT|NOTE|LICEN[CS]E|DEED"
    r"|DECLARATION)S?"
)
_WORDS = r"(?:[A-Z][A-Z&,'\u2019/-]*\s+)"
_OWN = re.compile(rf"(?m)^[^\S\n]*((?:[A-Z][A-Z&,'\u2019/-]*[ ]+)*{_KIND})\b[^\S\n]*(?:\(.*)?$")
_AMENDED = re.compile(
    rf"\bAMENDMENT\b[^a-z]{{0,40}}?\bTO\s+({_WORDS}{{0,14}}{_KIND})\b(?!\s+[a-z])"
)
_SAYS_NOTHING = frozenset(
    re.findall(
        r"\w+",
        "THE AND OF TO FOR A AN BY THIS CERTAIN AMENDED RESTATED AMENDMENT RESTATEMENT "
        "MODIFICATION SUPPLEMENT EXTENSION RENEWAL FIRST SECOND THIRD FOURTH FIFTH SIXTH SEVENTH "
        "EIGHTH NINTH TENTH FORM AGREEMENT CONTRACT LETTER DEFINITIVE EXECUTION VERSION COPY "
        "EXHIBIT ORIGINAL MASTER SENIOR SECURED NO",
    )
)
_TOP = 2500
_OPENING = 6000


def own_title(text: str) -> str | None:
    """Return the title at the head of a document, if it stands in capitals on a line."""
    found = _OWN.search(text, 0, _TOP)
    return found[1] if found else None


def amended_title(text: str) -> str | None:
    """Return X from the title "FIRST AMENDMENT TO X"."""
    found = _AMENDED.search(text, 0, _TOP)
    return " ".join(found[1].split()) if found else None


def clash(contract: str, other: str | None) -> str | None:
    """Return the title of ``contract`` if it cannot be the agreement called ``other``."""
    own = own_title(contract)
    if own is None or other is None:
        return None
    ours, theirs = _telling(own), _telling(other)
    if not ours or not theirs or ours & theirs:
        return None
    # "this Loan Agreement" in the text goes before what stands over it
    words = r"\s+".join(re.escape(w) for w in other.split()[-2:])
    if re.search(rf"(?i)\bthis\s+(?:\w+\s+){{0,5}}?{words}\b", contract[:_OPENING]):
        return None
    return " ".join(own.split())


def _telling(title: str) -> set[str]:
    words = (re.sub(r"(?:EE|Y|S)$", "", w) for w in re.findall(r"[A-Z]+", title))
    return {w for w in words if w not in _SAYS_NOTHING and w + "S" not in _SAYS_NOTHING}
