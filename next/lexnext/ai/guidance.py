"""What counts as an answer to the questions that people ask of almost every contract.

A small model finds a clause that touches the subject and takes it for the answer: an
insurance sum for a limit on liability, a right to end after a breach for a right to end at
will. These notes say what is meant and what only looks like it. The checks see them too.
Questions that are not recognised get no note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Final


@dataclass(frozen=True, slots=True)
class _Note:
    """What is meant by one kind of question."""

    give: str
    """What the whole answer has to say, for the model that answers."""
    enough: str
    """What one clause or statement has to say, for the checks, which see only a part."""
    unlike: str
    """What is often taken for it."""


_NOTES: Final = {
    "parties": _Note(
        "every party that makes this document, by its full name, and what the document calls it. "
        "If a name is an empty space, give the space",
        "the name of a party to this document, or what a party is called",
        "people who only sign for a party, advisers, earlier owners, parties to other documents, "
        "or instructions on how to fill in the names",
    ),
    "date": _Note(
        "the date that this document bears or was signed on. If there is none, or an empty space, "
        "give the space, and the day or event on which it starts",
        "the date that this document bears, the date it was signed, the day or event on which it "
        "starts or takes effect, or an empty space for one of these",
        "the date of a law, of another document, of the form that was used, or of an event",
    ),
    "law": _Note(
        "the law that governs this document, and the courts, arbitration, tribunal, mediation or "
        "expert that deals with disputes",
        "the law that governs this document, or a court, arbitration, tribunal, mediation or "
        "expert that deals with disputes",
        "laws that somebody must obey, or the law under which a company was formed",
    ),
    "late": _Note(
        "interest or a charge for paying too late. Give the rate, and what a named rate means if "
        "the pieces say so",
        "interest or a charge for paying too late, or what its rate is",
        "the ordinary interest on a loan or deposit",
    ),
    "cap": _Note(
        "a limit, stated as an amount or a way to work one out, on what a party can have to pay "
        "for loss, damage or breach under this document. Give every such limit and what it is for",
        "a limit, stated as an amount or a way to work one out, on what a party can have to pay "
        "for loss, damage or breach under this document",
        "an indemnity without a limit, an insurance sum, a kind of loss that is excluded, the "
        "size of a loan, or a limit on prices or spending",
    ),
    "notice": _Note(
        "a right to end this document although nobody has done anything wrong. Give everyone who "
        "has it, and how much notice each must give",
        "that somebody can end this document although nobody has done anything wrong, with or "
        "without a period of notice",
        "ending it because of a breach, a default, insolvency or another event, or ending "
        "something else, such as an appointment or one service",
    ),
    "term": _Note(
        "how long this document itself lasts, or the date or event at which it ends by itself. "
        "For a loan or note, the day by which it must be paid off",
        "how long this document itself lasts, when it ends by itself, that it has no fixed end, "
        "or for a loan or note, the day by which it must be paid off",
        "ending it early, how long one duty, plan, repair period or appointment lasts, or what "
        "goes on after the end",
    ),
    "pay": _Note(
        "when the main payments under this document must be made, such as the price, rent, salary, "
        "fees or grant. Give each main payment. If the time is an empty space, give the space",
        "when a payment under this document must be made",
        "how an amount is worked out",
    ),
    "breach": _Note(
        "everything that follows for whoever fails to do it: what they must pay or do, what the "
        "others may do, what rights are lost, and whether the document can be ended",
        "anything that follows from it: what must be paid or done, what the others may do, what "
        "is lost, or what does not take effect",
        "the duty itself again",
    ),
    "where": _Note(
        "the number and the heading of each clause, schedule or annex that deals with it. The "
        "numbers stand at the start of clauses and in lines such as (in: ...)",
        "a clause, schedule or annex that deals with it, even if it says nothing about its number",
        "what the clause says, a definition or a passing mention",
    ),
    "barred": _Note(
        "every single thing that is not allowed, also what is allowed only with consent, with its "
        "exceptions. Give each as its own statement",
        "one thing that is not allowed, or is allowed only with consent",
        "what somebody must do",
    ),
}
_MOST: Final = 2
_ONE_DUTY: Final = re.compile(r"\W*(?:who|what)\s+must\b(?!.*\bnot\b)", re.IGNORECASE)
"""Asks for one duty. Other words in the question only say which."""
_WHICH_CLAUSE: Final = re.compile(
    r"\b(?:which|where|what(?=\s+(?:\w+\s+)?(?:clause|section|article|paragraph|provision)))\b"
    r"[^.?!]{0,40}\b(?:clause|section|article|paragraph|provision)s?\b(?!\s+\(?\d)",
    re.IGNORECASE,
)
_LAW_AND_COURTS: Final = re.compile(
    r"\W*(?:which|what|whose)\b[^?]*\blaws?\b[^?]*\band\b[^?]*"
    r"\b(?:courts?|arbitrat\w+|tribunal|disputes?|jurisdiction|venue|heard|sue)\b",
    re.IGNORECASE,
)
_EITHER: Final = "Which law governs this document, or who decides disputes about it?"
"""Few contracts say both in one clause, and a check that sees one clause then says no."""
_NOT_EARLY: Final = re.compile(
    r"\b(?:without|excluding|except|ignoring|apart\s+from|not\s+counting)\s+(?:\w+\s+)?early\b",
    re.IGNORECASE,
)


_SPREAD: Final = frozenset({"breach", "barred"})
"""Answers to these often stand in several clauses, far apart."""


@dataclass(frozen=True, slots=True)
class Guidance:
    """How to handle one question."""

    counts: str = ""
    """What an answer has to say, or nothing for a question that is not recognised."""
    enough: str = ""
    """What one part of an answer has to say."""
    asks: str = ""
    """What the checks are asked in place of the question, when its parts stand apart."""
    place: bool = False
    """Whether it asks where something stands and not what it says."""
    spread: bool = False
    """Whether to read on for more of the answer when there is one."""
    beside: bool = False
    """Whether the rest of the answer is likely to stand in the same clause."""
    names: bool = False
    """Whether the answer is made of names."""


def guidance_for(question: str) -> Guidance:
    """Return what is known about a question of this sort."""
    if _ONE_DUTY.match(question):
        return Guidance()
    if _WHICH_CLAUSE.search(question):
        return _guidance(["where"], place=True)
    # Loaded late, because most uses of this package need no question patterns.
    from lexnext.graph.wants import BARRED, BREACH, DEFINED, WANTS  # noqa: PLC0415

    names = [w.name for w in WANTS if w.asked.search(question) and not w.unless.search(question)]
    if "term" in names and _NOT_EARLY.search(question):
        names = [name for name in names if name != "notice"]
    if not names and not DEFINED.search(question):
        if BREACH.search(question):
            names = ["breach"]
        elif BARRED.search(question) and question.lstrip().lower().startswith("what"):
            names = ["barred"]
    names = names[:_MOST]
    found = _guidance(names, spread=not _SPREAD.isdisjoint(names))
    both = names == ["law"] and _LAW_AND_COURTS.match(question)
    return replace(
        found,
        asks=_EITHER if both else "",
        beside="breach" in names,
        names="parties" in names,
    )


def _guidance(names: list[str], *, place: bool = False, spread: bool = False) -> Guidance:
    notes = [_NOTES[name] for name in names]
    return Guidance(
        "; or ".join(f"{note.give}. Not {note.unlike}" for note in notes),
        "; or ".join(f"{note.enough}. Not {note.unlike}" for note in notes),
        place=place,
        spread=spread,
    )
