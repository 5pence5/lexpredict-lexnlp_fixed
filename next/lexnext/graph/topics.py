# SPDX-License-Identifier: MIT
"""Everyday words for the things contracts say, as groups of rough synonyms.

Written for this package. Each line is one idea; a question that uses one word of
a line can find a duty that uses another.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Final

from .words import content, stem

_GROUPS: Final = """
pay settle bill invoice sum payment
bill invoice
price charge fee cost rate
end terminate terminates finish cancel quit expire exit walk leave
late slow slip delay overdue miss
confidential secret leak disclose divulge private confidence
cap ceiling limit most maximum exceed liability liable
fix repair correct mend remedy replace
bug fault defect error problem crack flaw
tell notify inform notice hear acknowledge alert
hand transfer assign novate
subcontract delegate outsource
insurance cover policy insured
install deploy setup
increase raise rise up uplift higher
refund reimburse credit money compensate
deliver ship delivery send supply arrive
inspect check test examine audit review
return back give
keep retain hold store
record log document file
use access
copy duplicate
report statement account update
lose loss damage harm
buy purchase order
sell resell
stop suspend halt pause
poach hire solicit recruit employ
announce publicity press public
destroy delete erase shred
borrow loan lend advance draw
rent lease premises building
tenant occupier
landlord owner
certificate cert
interest
staff personnel people team employee worker
penalty damages fine punish
work job task service
start begin commence
claim demand
allow permit let
stay remain
promise warrant guarantee warranty
visit enter attend
data information
breach break violate
logins login account credential
divide split share allocate apportion
defence defense defend
licence license licensing licences
end termination terminate expiry expiration ending cease
undertake perform carry
meet bear cover cost
modify modification alter alteration change amend
sign execute signed
permission consent approval authorisation authorization
dispute challenge disagree contest question wrong
"""


# These forms fall through the short-stem rule (e.g. "filed" would leave
# only "fil") or lose different endings. Use them to look for passages only.
# Linking a duty to a remedy needs stronger evidence. "Fixed" may describe
# a price, "rating" a score, and "using" often just introduces the means.
_INFLECTIONS: Final = """
apply applying
body bodies
box boxes
buy buying
carry carrying
cite cited citing
comply complying
copy copies
cure cured curing
deliver delivered
deny denies
duty duties
exceed exceeded
file filed filing
fix fixes fixing
hire hired hiring
identify identifying
indemnify indemnifying
justify justifying
levy levies
lose losing
make making
modify modifying
move moved moving
name named naming
notify notifying
qualify qualifying
rely relies
reply replying
satisfy satisfying
save saved saving
specify specifying
supply supplying
take taking
tax taxes taxed taxing
transfer transferred
use used
vary varies
verify verifying
vote voted voting
wire wired wiring
"""


def _build(lines: str) -> dict[str, frozenset[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for line in lines.strip().splitlines():
        ideas = {stem(word) for word in line.split()}
        for idea in ideas:
            groups[idea] |= ideas - {idea}
    return {k: frozenset(v) for k, v in groups.items()}


NEAR: Final = _build(_GROUPS)
FORMS: Final = _build(_INFLECTIONS)
RELATED: Final = NEAR | {word: forms | NEAR.get(word, frozenset()) for word, forms in FORMS.items()}


def widen(words: set[str]) -> dict[str, frozenset[str]]:
    """Each word with the words that can stand in for it."""
    return {w: NEAR.get(w, frozenset()) for w in words}


__all__ = ["FORMS", "NEAR", "RELATED", "content", "widen"]
