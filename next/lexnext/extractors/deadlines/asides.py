"""Finding words that are no terms: drafting notes, sample entries and quoted past statements."""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal


@dataclass(frozen=True, slots=True)
class Aside:
    """A passage whose times bind nobody."""

    start: int
    end: int
    why: Literal["note", "example", "past"]


# "[Drafting note: insert the terms here. Delete within 10 days if not needed.]"
_NOTE: Final = re.compile(
    r"\[\s*(?:(?:drafting|guidance|explanatory|editor['’]?s|drafter['’]?s|practice|internal|template)\s+"
    r"(?:notes?|guidance|comments?)|notes?\s+(?:to|for)\s+(?:the\s+)?(?:draft\w*|user|reader|bidders?|author)|"
    r"guidance|instructions?)\b[^\[\]]{0,1500}\]",
    re.IGNORECASE,
)
# In May 2011 the manager wrote to the agent: "You must pay him within 3 days."
_SAID: Final = re.compile(
    r"\b(?:wrote|said|told|stated|replied|answered|e-?mailed|testified|recalled|asserted|remarked)\b"
    r"[^\"“”.;\n]{0,80}[\"“](?P<said>[^\"“”]{1,1200})[\"”]"
)
_EXAMPLE: Final = re.compile(
    r"^[^\S\n]*(?:(?:schedule|annex|appendix|exhibit|attachment|form)\s+\w{1,4}\s*[:.–-]?\s*)?"
    r"(?:(?:worked|completed|illustrative|sample|specimen)\s+(?:examples?|entr(?:y|ies)|form)|"
    r"examples?(?:\s+(?:of|only)\b[^\n.;:]{0,60}|\s+\d{1,2})?|sample|specimen)[^\S\n]*:?[^\S\n]*$",
    re.IGNORECASE | re.MULTILINE,
)
# Where the example is over: a blank line and then text, a numbered clause, the next schedule.
_EXAMPLE_ENDS: Final = re.compile(
    r"\n[^\S\n]*(?=\n\s*\S)|\n(?=[^\S\n]*(?:\d{1,2}(?:\.\d{1,2})*\.?[^\S\n]+[A-Z][a-z]|"
    r"(?i:schedule|annex|appendix|exhibit|attachment|article|clause|section|part)\s+\w{1,4}\b))"
)
_LONGEST_EXAMPLE: Final = 1500


def find_asides(text: str) -> list[Aside]:
    """Return passages that only explain, show or recall, in order."""
    found = [Aside(*m.span(), "note") for m in _NOTE.finditer(text)]
    found += [Aside(*m.span("said"), "past") for m in _SAID.finditer(text)]
    for heading in _EXAMPLE.finditer(text):
        first = heading.end()
        while text[first : first + 1].isspace():
            first += 1
        stop = min(len(text), first + _LONGEST_EXAMPLE)
        ends = _EXAMPLE_ENDS.search(text, first, stop)
        found.append(Aside(heading.start(), ends.start() if ends else stop, "example"))
    return sorted(found, key=lambda a: a.start)


def aside_at(asides: list[Aside], position: int) -> Aside | None:
    """Return the passage that holds this position."""
    return next((a for a in asides if a.start <= position < a.end), None)
