"""Finds abbreviations that a document gives to something that is no law.

In "the Amateur Pentathlon Association ("APA")" APA is a party, "a floor area ratio (FAR)" is no
procurement rule, and ""CSRD" means the drainage report" is no directive.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Final

__all__ = ["other_meanings"]

_TERM: Final = re.compile(
    r"[(\u201c\"]\s*(?:the\s+)?[\u201c\"]?(?P<name>Code|[A-Z]{3,6})[\u201d\"]?\s*(?P<close>[)\u201d\"])"
)
_MEANS: Final = re.compile(r"\s*(?:shall\s+)?(?:means?|refers\s+to|is)\s+(?P<what>[^.;\n]{3,120})")
_LAW_WORDS: Final = re.compile(
    r"\b(?:Acts?|Code|Laws?|Statutes?|U\.?\s?S\.?\s?C|Directive|Regulations?|Rules?|Ordinance|Decree|Treaty|Convention"
    r"|Directiva|Diretiva|Reglamento|Regulamento|R\u00e8glement|C\u00f3digo|Codice|Ley|Lei|Loi|Legge|Verordnung|Richtlinie|Gesetz\w*"
    r"|Verordening|Richtlijn|Wet|EU|E\.U\.|Union|[0-9]{2,4}/[0-9]{1,4})\b"
)
_CONDUCT: Final = re.compile(
    r"\bCode\s+(?:of|for|on)\b|\b(?:[Cc]onduct|[Pp]ractice|[Ee]thics)\s+Code\b"
)
_BEFORE: Final = 90


def _spells(what: str, name: str) -> bool:
    """Say whether the last words begin with the letters of the abbreviation."""
    capitals = "".join(w[0] for w in re.findall(r"[A-Z][a-z]\w*", what))
    small = "".join(w[0] for w in re.findall(r"\b[A-Za-z][a-z]+", what)).upper()
    return capitals.endswith(name) or small.endswith(name)


@lru_cache(maxsize=4)
def other_meanings(text: str) -> frozenset[str]:
    """Return the abbreviations, and "Code", that the text defines as something other than a law."""
    found: set[str] = set()
    for m in _TERM.finditer(text):
        name = m["name"]
        if m["close"] == ")":
            what = text[max(0, m.start() - _BEFORE) : m.start()]
            if name != "Code" and not _spells(what, name):
                continue
            what = what[-(12 * len(name) + 30) :]
        elif means := _MEANS.match(text, m.end()):
            what = means["what"]
        else:
            continue
        if not _LAW_WORDS.search(what) or (name == "Code" and _CONDUCT.search(what)):
            found.add(name)
    return frozenset(found)
