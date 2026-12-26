# SPDX-License-Identifier: MIT
"""Tell a breach of a whole clause from a failure to perform one act named in it."""

from __future__ import annotations

import re
from typing import Final

from .words import IS_BROKEN

# "This clause 3" already says which clause. Leave numbered references alone.
LOCAL: Final = re.compile(r"\bthis\s+(?:clause|section|paragraph)\b(?!\s*(?:\d|\([a-z0-9]))", re.I)
COLLECTIVE: Final = re.compile(
    r"\b(?:covenants|obligations|undertakings|duties|provisions|requirements)\b", re.I
)
# All the words between the failure and the reference must be generic.
# "Fail to perform the obligations arising under the terms of ..." qualifies.
# "Fail to perform the reporting obligations under ..." does not.
_WHOLE: Final = re.compile(
    r"\b(?:breach(?:es|ed|ing)?|breaks?|violat(?:e[sd]?|ion)|contraven(?:e[sd]?|tion)"
    r"|non-?(?:observance|compliance|performance)"
    r"|(?:fail(?:s|ed|ure|ing)?\s+to|(?:do|does|did|has|have)\s+not)\s+"
    r"(?:comply|complied|perform(?:ed)?|observ(?:e|ed)|meet|met|fulfil(?:l|led)?))"
    r"(?:\s+(?:the|all|any|each|every|of|in|to|its|their|a|an|and|or|with|this|arising|under"
    r"|non-?observance|obligations?|dut(?:y|ies)|covenants?|undertakings?|requirements?"
    r"|provisions?|terms?|conditions?|set|out|forth|contained|imposed|by)){0,16}\s*$",
    re.I,
)
_NARROW: Final = re.compile(
    r"\s*(?:relating\s+to|concerning|as\s+to|in\s+respect\s+of|regarding|to\s+the\s+extent)\b",
    re.I,
)


def whole(before: str, after: str) -> bool:
    """Return whether the failure names the clause without selecting a particular duty."""
    if _NARROW.match(after):
        return False
    return bool(_WHOLE.search(before) or IS_BROKEN.match(after))
