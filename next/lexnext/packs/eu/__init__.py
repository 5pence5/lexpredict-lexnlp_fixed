"""European law pack: EU law in every language of the pack, and the law of each country.

>>> find_references("Art. 6 Abs. 1 DSGVO", "de")[0].value.id
'celex:32016R0679#article_6/paragraph_1'
"""

from __future__ import annotations

from typing import Final

from .entities import Company, Identifier
from .entities import companies as _companies
from .entities import identifiers as _identifiers
from .references import Mention
from .references import references as _references
from .rules import languages

__all__ = [
    "PACK",
    "Company",
    "Identifier",
    "Mention",
    "find_companies",
    "find_identifiers",
    "find_references",
    "languages",
]

PACK: Final = {
    "code": "eu",
    "version": "1.0.0",
    "jurisdictions": ("eu", "at", "be", "ch", "de", "es", "fr", "int", "it", "nl", "pt"),
    "languages": languages(),
}


def find_references(text: str, language: str = "en") -> list[Mention]:
    """List the laws and cases that a text refers to."""
    return _references(language).find(text)


def find_identifiers(text: str, language: str | None = None) -> list[Identifier]:
    """List company, tax and bank numbers, using a language's own words when it is given."""
    found = list(_identifiers().find(text))
    if language is not None:
        taken = {(i.start, i.end) for i in found}
        found += [i for i in _identifiers(language).find(text) if (i.start, i.end) not in taken]
    return sorted(found, key=lambda i: (i.start, i.end, i.value.scheme))


def find_companies(text: str, language: str) -> list[Company]:
    """List the companies that a text names with their legal form."""
    return _companies(language).find(text)
