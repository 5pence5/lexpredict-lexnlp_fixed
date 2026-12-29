# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Working out what each citation points at."""

from __future__ import annotations

import bisect
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import zip_longest
from operator import attrgetter

from .labels import letters, number
from .mentions import ATTACHMENTS, Item, Mention, find_mentions, split_label
from .model import Clause, Range, ReferenceRelation, ReferenceScope, ReferenceStatus
from .outline import AGREED, Outline

_G = r"[\s\xa0]+"
_O = r"[\s\xa0]*"
_SELF_AFTER = re.compile(
    rf"{_O},?{_O}(?:here(?:of|to|in|under|with)\b|(?:above|below)\b|(?:of|to|in|under"
    rf"|and{_G}of){_G}(?:this|the{_G}present){_G}"
    r"(?:[A-Z][\w’'-]*[\s\xa0]+){0,6}(?:agreement|contract|deed|lease|licen[cs]e|guarantee"
    r"|amendment|addendum|schedule|exhibit|annex|appendix|plan|warrant|note|letter|order|terms"
    r"|section|article|clause|paragraph|part|attachment|confirmation|document|policy|indenture)\b)",
    re.IGNORECASE,
)
_ATTACHED = re.compile(
    rf"{_O},?{_O}(?:is{_G})?(?:attached|annexed|appended|hereto)\b", re.IGNORECASE
)
_MAIN_AFTER = re.compile(
    rf"{_O},?{_O}(?:hereof\b|of{_G}this{_G}(?:[A-Z][\w’'-]*[\s\xa0]+){{0,6}}"
    r"(?:agreement|contract|deed|lease|licen[cs]e|guarantee|indenture|terms|policy)\b)",
    re.IGNORECASE,
)
# A full stop ends a name, unless it belongs to "U.S.", "Inc." or the like, and
# so does "Section 4", which cites something new.
_CITES = (
    r"(?!(?:Section|Article|Clause|Paragraph|Schedule|Exhibit|Annex|Appendix|Part)s?"
    r"[\s\xa0]+[\dIVXA-Z(]\S{0,6}(?![\w]))"
)
_NAME_WORD = (
    r"(?:(?:[A-Z]\.){2,}|(?:Inc|Ltd|Co|Corp|No|St)\.(?=[\s\xa0,)]*[A-Z\d,)])"
    r"|[A-Z0-9(][\w’'&\-/)]*(?:\.[\w’'&\-/)]+)*)"
)
_NAME_GAP = r"(?:[ \t\xa0]+|[ \t\xa0]*\r?\n[ \t\xa0]*(?!\d|[A-Z]\b))"
_NAME = (
    rf"{_CITES}(?!\(){_NAME_WORD}"
    rf"(?:{_NAME_GAP}(?:(?:of|and|for|the|on|in|to"
    rf"|&){_NAME_GAP}){{0,2}}{_CITES}{_NAME_WORD}){{0,10}}"
)
_OTHER_AFTER = re.compile(
    rf"(?:{_O}\([^()\n]{{1,80}}\))?{_O}"
    rf"(?:,{_O}as{_G}(?:so{_G})?(?:amended|modified|supplemented|restated)[^,.;\n]{{0,40}},)?,?{_O}"
    rf"(?P<how>of|to|in|under|and{_G}of){_G}(?P<which>(?:(?:the|that|such|said|each|an?|any|its"
    rf"|their|certain|applicable|your|our|original|existing|previous|prior|earlier|underlying"
    rf"|other|another){_G}){{0,3}})"
    rf"(?P<name>(?:(?:19|20)\d\d{_G})?{_NAME}|[A-Z]{{2,5}}[- ]?\d{{3,6}}\b"
    rf"|agreement|contract|lease|act|code|statute|deed"
    rf"|by-?laws|charter|articles{_G}of{_G}(?:association|incorporation)|constitution)"
)
_ANOTHER = re.compile(
    r"\b(?:an?|its|their|original|existing|previous|prior|earlier|underlying|other|another|that)\b"
)
_MADE_WITH = re.compile(rf"{_G}(?:dated|made|entered|between|by{_G}and{_G}between)\b")
_OWNER = re.compile(rf"^(?:{_NAME})[’']s?{_G}(?P<rest>{_NAME})$")
_LAW = re.compile(
    r"\b(?:Act|Acts|Code|Law|Laws|Statutes?|Regulations?|Rules?|Constitution|Directive"
    r"|Ordinance|Treaty|Convention|C\.?F\.?R|U\.?S\.?C|GDPR|CPR|UCC|ERISA|ITAR|EAR|FAR|DFARS"
    r"|Incoterms|INCOTERMS|GAAP|Order)\b"
)
_INSTRUMENT = re.compile(
    r"\b(?:Agreement|Contract|Lease|Licen[cs]e|Deed|Indenture|Plan|Policy|Note|Warrant"
    r"|Guarantee|Guaranty|Mortgage|Statement|Certificate|Charter|Articles|By-?laws|Bylaws"
    r"|Memorandum|Addendum|Amendment|Terms|Conditions|Declaration|Order|Protocol|Schedule"
    r"|Definitions|Letter|Report|Form|Document|Instrument|Procedure|Ruling)s?(?:\s+(?:of|for|with|on|to|between|dated|No)\b.*"
    r"|\s*[(\d].*|\s+[A-Z]\w*\d\S*)?$",
    re.IGNORECASE | re.DOTALL,
)
_HOLDER = re.compile(rf"{_G}(?:holders?|years?|periods?|dates?|terms?|amounts?)\b", re.IGNORECASE)
# "Article 2 GDPR", "section 5 LPA 1925", "Section 2, Companies Act 2006"
_ACT_AFTER = re.compile(
    rf"{_O},?{_O}(?P<name>(?:UK{_G}|EU{_G})?GDPR\b|[A-Z]{{2,6}}{_G}(?:19|20)\d\d\b"
    rf"|(?:[A-Z][\w’'-]*{_G}(?:(?:of|and|the|\([^()\n]{{1,40}}\)){_G}){{0,2}}){{1,8}}"
    rf"(?:Act|Regulations|Order|Rules){_G}(?:19|20)\d\d\b)"
)
_LAW_BEFORE = re.compile(
    r"(?:\b(?:Treas\.\s+Reg\.(?:\s+Section)?|Reg\.|U\.\s?S\.\s?C\.|U\.?S\.?C\.?|C\.\s?F\.\s?R\."
    r"|C\.?F\.?R\.?|USC|CFR|Code|Act"
    r"|Act of \d{4}|Statutes?|Stat\.|Law|Laws|Regulations?|Rev\.|Ann\.|Title \d+|GDPR|FAR|DFARS"
    r"|Regulation S-K|S-K)|\bAct,?\s+\d{4})[\s,]*(?:at\s+|\()?$"
)
# An amendment: "Section 9.5 is hereby amended", "Section 2 of the Plan shall be restated"
# "after paragraph 5 insert", "Omit paragraph (4)", "words deleted from Clause 3.19.2"
_EDITED_AFTER = re.compile(
    rf"[^.;\n]{{0,60}}?{_G}(?:(?:insert|substitute|add|omit)\b(?!{_G}(?:to|for){_G}the)"
    rf"|by{_G}(?:deleting|inserting|substituting|omitting|adding|replacing)\b)",
    re.IGNORECASE,
)
_ITEM_BEFORE = re.compile(r"(?:\n|^)[ \t\xa0]*\([a-z\d]{1,4}\)[ \t\xa0]*$")  # "(2) Clause 8 -"
# "The principal Agreement is hereby varied as follows", perhaps after long recitals
_VARIES = re.compile(
    rf"\b(?:[Aa]greement|[Ll]ease|[Dd]eed|[Cc]ontract){_G}(?:is|are|shall{_G}be){_G}"
    rf"(?:hereby{_G})?(?:varied|amended|modified)(?:{_G}[^.;:\n—–]{{1,40}})?{_G}as{_G}follows\b"
)
_EDITED_BEFORE = re.compile(
    rf"(?:\b(?:omit|(?:deleted|removed|omitted){_G}from|insert(?:ed|ing){_G}(?:in|into|after|before)"
    rf"|existing){_G}(?:the{_G})?|\b(?:insert|substitute|before|after|for)[\s—:-]*[“\"][^”\"\n]{{0,40}})$",
    re.IGNORECASE,
)
_FORM_BEFORE = re.compile(rf"\bDocument{_G}[A-Z]\d{{2,4}}(?:[-–—]\d{{4}})?,?{_G}$")
_AMENDING = re.compile(
    r"\b(?:amend(?:s|ment|ing)|deed of variation|variation of lease|supplemental)\b", re.IGNORECASE
)
_ORDERS = re.compile(
    rf"\b(?:insert|substitute|omit){_O}(?:[-—–:]|[“\"])|\b(?:is|are){_G}amended{_G}as{_G}follows\b",
    re.IGNORECASE,
)
# "Clause 25 is amended by inserting after", "(b) by deleting subclause (6)"
_EDITS = re.compile(
    rf"\bamended{_G}by{_G}\w+ing\b|[\n;—–-][ \t\xa0]*+(?:\(\w{{1,3}}\)[ \t\xa0]*+)?"
    r"[Bb]y[ \t\xa0]+(?:deleting|inserting|substituting|omitting|adding|replacing)\b"
)
_CHANGED = re.compile(
    rf"[^.;\n]{{0,60}}?\b(?:is|are|shall{_G}be){_G}(?:hereby{_G})?(?:further{_G})?"
    r"(?:amended|deleted|replaced|restated|modified)\b",
    re.IGNORECASE,
)
_LAW_AFTER = re.compile(
    r"[\s\xa0]*(?:,[\s\xa0]*)?(?:\([^()]{1,30}\)[\s\xa0]*)?(?:et\.?[\s\xa0]+seq"
    r"|of[\s\xa0]+Title[\s\xa0]+\d|U\.?S\.?C|C\.?F\.?R)",
    re.IGNORECASE,
)
_NUMBERED = frozenset({"article", "section", "clause", "paragraph"})
# "Part C.2 of the Project" is a piece of work.
_WORKS = re.compile(
    r"\s+of\s+(?:the|each|such)\s+(?:Project|Programme|Program|Works?|Building|Property|Premises|Land|Site)\b"
)
# "SECTION 9: Consultation Plans 51", a line of a table of contents
_CONTENTS_LINE = re.compile(
    r"[ \t\xa0]*[:.–—-]?[ \t\xa0]+[A-Z][^\n.;]{2,80}?[ \t.]+\d{1,3}[ \t\r]*(?:\n|$)"
)
# "the Rowing Standards (§§ 3.2, 4.1)"
_NAME_OPENS = re.compile(r"(?<![\w’'-])[A-Z][\w’'-]*+\s+[A-Z][\w’'-]*+\s*\(\s*$")
_CHANGES = re.compile(
    r"(?<![\w’'-])(?P<name>(?:[A-Z][\w’'-]{0,30}+\s+){1,5}(?:Conditions|Terms|Provisions|Rules|Regulations))\b[^\n]{0,250}?"
    r"\b(?:changes|modifications|amendments|exceptions|alterations|qualifications)\b[^\n:]{0,60}:",
)
_OF_NAMED = re.compile(
    r"(?:\s*(?:,|and|or|to|through)\s*[\d.()a-z]{1,12})*\s+of\s+(?:the|its|such|said)\s+"
    r"(?P<name>[A-Z][\w’'-]*(?:\s+(?:and|of|for)?\s*[A-Z][\w’'-]*)*)"
)
_RELATIONS: tuple[tuple[ReferenceRelation, re.Pattern[str]], ...] = (
    (
        "notwithstanding",
        re.compile(
            r"\b(?:notwithstanding|despite|in spite of|irrespective of"
            r"|regardless of)\b[^.;:]{0,80}$",
            re.I,
        ),
    ),
    (
        "subject_to",
        re.compile(
            r"\b(?:subject(?:\s+(?:always|only|in\s+all\s+cases))?\s+to"
            r"|except\s+as\s+(?:otherwise\s+)?(?:provided|set\s+(?:forth|out)|specified"
            r"|permitted|stated)\s+(?:in|by|under)|save\s+as\s+(?:provided|set\s+out)\s+in"
            r"|without\s+prejudice\s+to|without\s+limiting)\b[^.;:]{0,60}$",
            re.I,
        ),
    ),
    (
        "breach_of",
        re.compile(
            r"\b(?:breach(?:es|ed)?|violat(?:ion|ions|e|es|ed)|default|failure\s+to\s+comply"
            r"|contravention|non-?compliance)\b(?:\s+(?:of|under|with|by\s+\w+))[^.;:]{0,50}$"
            r"|\b(?:breach|violat|contraven)(?:es|ed|e|ing)?\s+(?:any\s+(?:part\s+)?of\s+"
            r"|the\s+)?$",
            re.I,
        ),
    ),
    (
        "defined_in",
        re.compile(
            r"\b(?:defined|meanings?\s+(?:\w+\s+){0,6}(?:in|by|to\s+(?:it|such\s+term"
            r"|that\s+term|them|the\s+term|this\s+term)\s+in))\b[^.;:]{0,30}$",
            re.I,
        ),
    ),
)


# One of these is in everything the patterns above can match.
_HINTS = (
    *("withstand", "despite", "spite", "respect", "regard", "subject", "except", "save", "without"),
    *("breach", "violat", "default", "fail", "contraven", "complian", "defin", "meaning"),
)

# A new verb or cross-reference cue can end the scope of a previous
# "subject to". A comma or "and" by itself also occurs in lists of clauses.
_JOIN = re.compile(r",\s*|\b(?:and|but|or)\s+", re.I)
_NEW_ACT = re.compile(r"\b(?:shall|must|may|will|agrees?|undertakes?)\b", re.I)
_NEW_POINT = re.compile(
    r"\b(?:as\s+per|in\s+accordance\s+with|according\s+to"
    r"|(?:listed|identified|set\s+(?:forth|out)|described|specified|shown|provided|laid\s+down)"
    r"\s+(?:in|by|under))\s+(?:the\s+)?(?:attached\s+)?"
    r"(?=$|(?:clauses?|sections?|articles?|paragraphs?|schedules?|annex(?:es)?|exhibits?)\b)",
    re.I,
)


@dataclass(slots=True)
class Resolution:
    """What a label turned out to name."""

    status: ReferenceStatus
    clauses: list[Clause]
    confidence: float = 1.0


@dataclass(slots=True)
class Resolved:
    """A reference before it has an id."""

    start: int
    end: int
    mention: Range
    keyword: str
    label: str
    scope: ReferenceScope
    status: ReferenceStatus
    targets: tuple[str, ...] = ()
    term: Range | None = None  # "Plants" in "clause (i) of the definition of Plants"
    clause: str | None = None
    relation: ReferenceRelation = "refers_to"
    this: bool = False
    title: Range | None = None
    instrument: str = ""
    within: int | None = (
        None  # index of the reference to the container, "Schedule 2" in "paragraph 3 of Schedule 2"
    )
    confidence: float = 1.0


class Resolver:
    """Finds the clause a label names. Build one per outline and reuse it."""

    agreed = 0  # where the recitals end, if words such as "now, therefore" say so

    def __init__(self, outline: Outline) -> None:
        self.outline = outline
        self.amends = _amends(outline.text)
        # Share untitled lookups in one clause. A title can distinguish two clauses
        # with the same number, even in consecutive citations in the same sentence.
        self.known: dict[tuple[str, str, str | None, bool], Resolution] = {}
        # Numbers that a PDF tore off their text say where nothing is.
        self.hollow = _hollow(outline.clauses)
        # The schedule to a standard master agreement cites the sections of that agreement.
        self.form = bool(_MASTER.search(outline.text, 0, 6000))
        self.articles = any(c.kind == "article" for c in outline.clauses)
        self.boxes: dict[str | None, dict[tuple[int, ...], list[Clause]]] = {}
        self.attachments: dict[str, list[Clause]] = {}
        self.parts: list[Clause] = []
        self.lettered: dict[str, Clause] = {}  # "Section B"
        self.added: dict[
            tuple[str | None, str], Clause
        ] = {}  # "2A" and "17b", by attachment and number
        self.box_of: dict[str, str | None] = {}
        for clause in outline.clauses:
            box = outline.container(clause)
            self.box_of[clause.id] = box.id if box else None
            if clause.kind == "attachment":
                self.attachments.setdefault(_key(clause.full), []).append(clause)
            elif clause.kind == "part":
                self.parts.append(clause)
            elif clause.kind == "article" and clause.full.startswith("Section "):
                self.lettered[clause.full[-1]] = clause
            elif clause.number and not clause.marks and re.search(r"\d[A-Za-z]", clause.full):
                self.added.setdefault((self.box_of[clause.id], clause.full), clause)
            elif clause.number and not clause.marks:
                self.boxes.setdefault(self.box_of[clause.id], {}).setdefault(
                    clause.number, []
                ).append(clause)

    # --- attachments ---------------------------------------------------------

    def attachment(self, keyword: str, label: str, at: int = 0) -> Resolution:
        """Find "Schedule 2", also when it is printed as "SCHEDULE II"."""
        want = _key(f"{keyword} {label}")
        found = self.attachments.get(want, [])
        if not found and not label:
            found = [
                c for k, group in self.attachments.items() if k.startswith(keyword) for c in group
            ]
        if not found:
            # "Exhibit 2" for an attachment printed as "EXHIBIT II".
            value = number(label) or number(label.upper())
            for key, group in self.attachments.items():
                word, _, ident = key.partition(" ")
                if word == keyword and value is not None and number(ident.upper()) == value:
                    found = group
        if not found and len(alone := self.attachments.get(keyword, [])) == 1:
            found = alone  # "Annex A", printed as "ANNEX"
        if not found and "(" in label:
            head, marks = split_label(label)
            base = self.attachment(keyword, head, at)
            if base.clauses:
                return self._descend(base.clauses, marks)
        if found:
            here = {c.id for c in self.outline.chain(self.outline.at(at))}
            near = [c for c in found if c.parent is not None and c.parent in here]
            if not label:
                near = [c for c in found if c.id in here] or near
            return Resolution(
                "resolved", [_largest(near or found)], 1.0 if len(found) == 1 else 0.8
            )
        if any(_key(name) == want for name, _ in self.outline.listed):
            return Resolution("listed", [], 0.9)
        return Resolution("missing", [])

    # --- numbered clauses ----------------------------------------------------

    def numbered(
        self,
        keyword: str,
        label: str,
        at: int,
        box: Clause | None,
        *,
        only: bool = False,
        main: bool = False,
        title: str = "",
    ) -> Resolution:
        """Find "5.1(b)" as seen from position ``at``; look in ``box`` first.

        ``main`` says that it belongs to the body, whatever attachment cites it.
        ``title`` is what the citation calls it, in "clause 9 (Confidentiality)".
        """
        head, marks = split_label(label)
        if not head:
            result = self.bracketed(marks, at, box if only else None)
            if keyword == "recital" and not result.clauses:  # "recital (D)", cited from a clause
                first = next((c for c in self.outline.clauses if c.marks[-1:] == marks[:1]), None)
                if first is not None:
                    return Resolution("resolved", [first], 0.8)
            return result
        if re.fullmatch(r"[\d.]*\d[A-Za-z][\d.]*", head) and (
            added := self.added.get((box.id if box and (only or not main) else None, head))
            or (None if only else self.added.get((None, head)))
        ):
            return self._descend([added], marks)
        if head in self.lettered and keyword == "section":
            return self._descend([self.lettered[head]], marks)
        if (low := re.fullmatch(r"(\d{1,3}(?:\.\d{1,3})*)([a-z])", head)) and (
            not marks and keyword != "article"  # "Article 3d" is the third
        ):
            # "Clause 4a" is the (a) directly under 4, and no (a) further down.
            result = self.numbered(
                keyword, f"{low[1]}({low[2]})", at, box, only=only, main=main, title=title
            )
            if all(len(c.marks) == 1 for c in result.clauses):
                return result
            return Resolution("missing", [], result.confidence)
        num = number(head)
        suffix = ""
        if num is None and (m := re.fullmatch(r"([\d.]+)([A-Z])", head)):
            num, suffix = number(m[1]), m[2]
        if num is None:
            value = letters(head)
            return (
                self.bracketed((head, *marks), at, box if only else None)
                if value
                else Resolution("missing", [])
            )
        order = [box.id if box else None]
        if not only and None not in order:
            order.append(None)
            if (
                main or keyword == "clause"
            ):  # UK drafting: clauses are in the body, paragraphs in schedules
                order.reverse()
        for rank, name in enumerate(order):
            found = [
                c
                for c in self.boxes.get(name, {}).get(num, [])
                if not suffix or c.label.endswith(suffix)
            ]
            if head.isalpha() and (marks or (keyword == "section" and head.isupper())):
                # "paragraph II.B" is part B of heading II, and "Section II" is that heading
                found = [
                    c for c in found if c.kind == "article" and not c.label[-1:].isdigit()
                ] or found
            if box is not None and box.kind == "part" and only:
                found = [c for c in found if box in self.outline.chain(c)]
            if found:
                if len(found) > 1:
                    found = self._full(self._titled(found, title) or found)
                if len(found) > 1 and marks:
                    found = self._with_item(found, marks, title) or found
                pick, sure = self._choose(found, keyword, at)
                if not pick:
                    return Resolution("ambiguous", [], 0.5)
                result = self._descend(pick, marks)
                if result.status == "resolved" and result.clauses[0].id in self.hollow:
                    result.status = "partial"
                    result.confidence *= 0.3
                result.confidence *= (1.0 if sure else 0.7) * (0.8 if rank else 1.0)
                return result
        if len(num) > 1 and (listed := self._listed(num, order[0])):
            result = self._descend([listed], marks)
            result.confidence *= 0.7
            return result
        if len(num) == 1 and not marks and not only and keyword in _NUMBERED:
            # No number stands above 4.1 to 4.4, so "Article 4" means all of them.
            inside = [
                c
                for (n, group) in self.boxes.get(order[0], {}).items()
                if len(n) == 2 and n[0] == num[0]
                for c in group
            ]
            if inside:
                return Resolution("resolved", sorted(inside, key=lambda c: c.start), 0.8)
        if only and box is not None and box.kind != "part":
            nested = [
                c
                for c in self.outline.clauses
                if c.number == num and not c.marks and box in self.outline.chain(c)
            ]
            if nested:
                return self._descend([_largest(nested)], marks)
        return Resolution("missing", [])

    def _listed(self, num: tuple[int, ...], box: str | None) -> Clause | None:
        """Find 3.2 as the item "2." of clause "3.", where Word prints only the last number."""
        heads = self.boxes.get(box, {}).get(num[:1], [])
        for head in heads:
            here: Clause | None = head
            for value in num[1:]:
                kids = self.outline.children.get(here.id, []) if here else []
                here = next((c for c in kids if c.number == (value,) and not c.marks), None)
            if here is not None:
                return here
        return None

    def _titled(self, found: list[Clause], title: str) -> list[Clause]:
        if not title:
            return []
        # "Delivery Terms" and "Payment Terms" both share a word with the citation.
        # Prefer the words printed in full, before trying a shortened title.
        key = _key(title)
        words = {c.id: self.outline.text[slice(*c.heading)] for c in found if c.heading}
        exact = [c for c in found if c.id in words and _key(words[c.id]) == key]
        if exact:
            return exact
        want = _words(title)
        shorter = []
        for clause in found:
            printed = _words(words.get(clause.id, ""))
            if want and printed and (want <= printed or printed <= want):
                shorter.append(clause)
        return shorter

    def _with_item(self, found: list[Clause], marks: Sequence[str], title: str) -> list[Clause]:
        """Prefer a clause that contains the cited item, including its own title."""
        choices = [
            (base, result.clauses[0])
            for base in found
            if (result := self._descend([base], marks)).status == "resolved"
        ]
        named = {c.id for c in self._titled([item for _, item in choices], title)}
        return [base for base, item in choices if not named or item.id in named]

    def _full(self, found: list[Clause]) -> list[Clause]:
        """Leave out the lines of a list of titles when a clause with that number has a text."""
        kids = self.outline.children
        full = [c for c in found if kids.get(c.id) or c.end - c.start > 200]
        ids = {c.id for c in full}
        rest = [c for c in found if c.id not in ids]
        # A short clause may still have operative words below its heading.
        alike = {c.kind for c in full} == {c.kind for c in rest} and all(
            c.heading
            and self.outline.text
            and not re.search(r"[^\W\d_]", self.outline.text[c.heading[1] : c.end])
            for c in rest
        )
        return full if alike else found

    def _choose(self, found: list[Clause], keyword: str, at: int) -> tuple[list[Clause], bool]:
        if len(found) > 1:
            typed = [c for c in found if (c.kind == "article") == (keyword == "article")]
            found = typed or found
        if keyword == "article" and self.articles and found[0].kind != "article":
            return found[:1], False  # its articles are numbered, and this is something else
        if len(found) > 1:
            # A numbered list inside a clause is not what "Section 2" means.
            main = [c for c in found if not self._inside_clause(c)]
            found = main or found
        if len(found) > 1:
            named = [c for c in found if c.label.lower().startswith(keyword)]
            found = named or found
        if len(found) > 1 and self.agreed:
            # "Whereas: 1. ... The parties agree: 1. ...", and the second list is the contract.
            body = [c for c in found if c.start > self.agreed]
            if at > self.agreed and body:
                found = body
        if len(found) > 1:
            # Numbering that restarts in each article: the nearest shared parent wins.
            here = {c.id for c in self.outline.chain(self.outline.at(at))}
            scored = sorted(
                found,
                key=lambda c: (
                    -sum(a.id in here for a in self.outline.chain(c)),
                    len(self.outline.chain(c)),
                    c.start - c.end,
                ),
            )
            best = sum(a.id in here for a in self.outline.chain(scored[0]))
            next_ = sum(a.id in here for a in self.outline.chain(scored[1]))
            sure = best > next_ or len(self.outline.chain(scored[0])) < len(
                self.outline.chain(scored[1])
            )
            if not sure and scored[0].parent == scored[1].parent:
                # Length alone cannot identify which of two same-numbered siblings
                # the drafter meant. Avoid linking duties to an arbitrary clause.
                return [], False
            return [scored[0]], sure
        return found, True

    def _inside_clause(self, clause: Clause) -> bool:
        above = self.outline.by_id.get(clause.parent or "")
        while above is not None and above.kind == "clause":
            if above.marks or above.number != clause.number[: len(above.number)]:
                return True
            above = self.outline.by_id.get(above.parent or "")
        return False

    def _descend(self, bases: list[Clause], marks: Sequence[str]) -> Resolution:
        """Follow "(b)(ii)" down from a clause."""
        here = bases
        for depth, mark in enumerate(marks):
            step: list[Clause] = []
            for form in (mark, mark.swapcase()):  # cited as "9(a)", printed as "A."
                for clause in here:
                    step += [
                        c for c in self.outline.children.get(clause.id, []) if _mark_is(c, form)
                    ]
                if step:
                    break
            if not step:
                step = [c for clause in here for c in self._below(clause) if _mark_is(c, mark)]
                shallow = min((len(self.outline.chain(c)) for c in step), default=0)
                step = [c for c in step if len(self.outline.chain(c)) == shallow]
            if not step:
                return Resolution("partial", here[:1], 0.6 if depth else 0.5)
            here = step
        return Resolution("resolved", [here[0]], 1.0 if len(here) == 1 else 0.7)

    def bracket_in(self, clause: Clause, mark: str) -> Clause | None:
        """Find the item "(5)" that stands directly in a clause."""
        return next(
            (c for c in self.outline.children.get(clause.id, []) if _mark_is(c, mark)), None
        )

    def _below(self, clause: Clause) -> Iterable[Clause]:
        stack = list(reversed(self.outline.children.get(clause.id, [])))
        while stack:
            here = stack.pop()
            yield here
            stack.extend(reversed(self.outline.children.get(here.id, [])))

    def bracketed(self, marks: Sequence[str], at: int, within: Clause | None = None) -> Resolution:
        """Find "clause (ii) above" by looking outwards from where it is written."""
        if within is not None:
            return self._descend([within], marks) if marks else Resolution("resolved", [within])
        for level in [*self.outline.chain(self.outline.at(at)), None]:
            kids = self.outline.children.get(level.id if level else None, [])
            hits = [c for c in kids if _mark_is(c, marks[0])]
            if hits:
                # Of two lists in one clause, the nearest before the citation wins.
                hits.sort(key=lambda c: (c.start > at, abs(at - c.start)))
                result = self._descend(hits[:1], marks[1:])
                result.confidence *= 0.9 if len(hits) == 1 else 0.7
                return result
        return Resolution("missing", [])

    def part(self, label: str, box: Clause | None, *, only: bool = False) -> Resolution:
        """Find "Part A", first in the attachment ``box``."""
        found = [c for c in self.parts if _key(c.full) == _key(f"part {label}")]
        near = [c for c in found if box is not None and box in self.outline.chain(c)]
        found = near or ([] if box is not None and box.kind == "attachment" and only else found)
        if not self.parts and not only and (value := number(label)):
            # "Part II" of a document whose headings are "I.", "II." and "III."
            heads = [c for c in self.boxes.get(None, {}).get(value, []) if c.kind == "article"]
            if len(heads) == 1:
                return Resolution("resolved", heads, 0.8)
        if found:
            return Resolution("resolved", [found[0]], 1.0 if len(found) == 1 else 0.6)
        if len(label) == 1 and label.isupper():  # "Part B", printed as "B. Works"
            items = self._below(box) if box is not None else self.outline.clauses
            heads = [c for c in items if c.marks == (label,) and not c.number and c.label[0] != "("]
            if len(heads) == 1:
                return Resolution("resolved", heads, 0.8)
        return Resolution("missing", [])


def _hollow(clauses: Sequence[Clause]) -> frozenset[str]:
    """Clauses in a run of five or more numbers with no text between them."""
    out: set[str] = set()
    run: list[str] = []
    for here, after in zip_longest(clauses, clauses[1:]):
        if (
            here.number
            and not here.marks
            and after is not None
            and after.start - here.label_end < 6
        ):
            run.append(here.id)
            continue
        if len(run) >= 4:
            out |= {*run, here.id}
        run = []
    return frozenset(out)


def _words(title: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", title.lower())} - {"with", "from", "other"}


def _key(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w. ()-]", "", name)).strip().lower()


def _largest(found: list[Clause]) -> Clause:
    return max(found, key=lambda c: c.end - c.start)


def _mark_is(clause: Clause, mark: str) -> bool:
    if clause.marks:
        return clause.marks[-1] == mark
    return (
        bool(clause.number)
        and mark.isdigit()
        and clause.number[-1] == int(mark)
        and "." not in clause.label
    )


def resolve_label(label: str, clauses: Iterable[Clause], *, at: int = 0) -> Clause | None:
    """Find the clause that "Section 5.1(b)" or "paragraph 3 of Schedule 2" names.

    Works on the clauses of any document, so an amendment can be resolved
    against the contract it changes. ``at`` is the position it is cited from,
    which only matters for labels such as "clause (ii)".
    """
    outline = Outline(list(clauses))
    if not re.match(r"\s*[A-Za-z]{2}", label):
        label = f"Section {label.strip()}"
    mentions = [m for m in find_mentions(label) if m.items and not m.outer]
    if not mentions:
        return None
    result = _resolve(Resolver(outline), mentions[0], mentions[0].items[0], at)
    return result.clauses[0] if result.status == "resolved" and result.clauses else None


def _outer(resolver: Resolver, mention: Mention, at: int) -> Resolution:
    """Find the provision a citation sits in: "Schedule 2" or "this Section"."""
    if mention.items:
        return _resolve(resolver, mention, mention.items[0], at)
    target = None
    here = resolver.outline.at(at)
    if mention.step:
        target = _neighbour(resolver.outline, here, mention)
    elif mention.bare and not mention.back:
        target = _enclosing(resolver.outline, here, mention.keyword, sub=mention.sub)
    return Resolution("resolved", [target], 0.9) if target else Resolution("missing", [])


def _resolve(resolver: Resolver, mention: Mention, item: Item, at: int) -> Resolution:
    outline = resolver.outline
    here = outline.at(at)
    box = outline.container(here)
    title = outline.text[slice(*item.title)] if item.title else ""
    if mention.keyword in ATTACHMENTS:
        if mention.container is not None and mention.container.keyword in ATTACHMENTS:
            outer = _outer(resolver, mention.container, at)
            if outer.clauses:
                want = _key(f"{mention.keyword} {item.label}")
                inner = [
                    c
                    for c in resolver.attachments.get(want, [])
                    if outer.clauses[0] in outline.chain(c)
                ]
                if inner:
                    return Resolution("resolved", [inner[0]])
        return resolver.attachment(mention.keyword, item.label, at)
    if mention.container is not None:
        outer = _outer(resolver, mention.container, at)
        if not outer.clauses and mention.container.this and box is None:
            # The document is itself "this Schedule", and has no title that says so.
            return resolver.numbered(mention.keyword, item.label, at, None, title=title)
        if not outer.clauses:
            return Resolution(
                outer.status if outer.status in {"listed", "missing"} else "missing",
                [],
                outer.confidence,
            )
        base = outer.clauses[0]
        if mention.keyword == "part":
            return resolver.part(item.label, base, only=True)
        head, marks = split_label(item.label)
        if base.kind == "article" and head.isalpha():  # "Article III, Section D.3.d"
            return resolver._descend([base], (head, *marks))
        if not head:
            return resolver.bracketed(marks, at, base)
        if base.kind in {"attachment", "part"}:
            owner = base if base.kind == "attachment" else outline.container(base)
            if base.kind == "part" or owner is None:
                num = number(head)
                inside = [
                    c for c in resolver._below(base) if num and c.number == num and not c.marks
                ]
                return resolver._descend(inside[:1], marks) if inside else Resolution("missing", [])
            return resolver.numbered(mention.keyword, item.label, at, owner, only=True, title=title)
        num = number(head)
        inside = [
            c
            for c in resolver._below(base)
            if num and not c.marks and (c.number == num or (len(num) == 1 and c.number[-1:] == num))
        ]
        if inside:
            return resolver._descend(inside[:1], marks)
        if head.isdigit() and (own := resolver.bracket_in(base, head)):
            return resolver._descend([own], marks)  # "Article 9, paragraph 5", printed "(5)"
        return resolver.numbered(mention.keyword, item.label, at, box, title=title)
    if mention.keyword == "part":
        return resolver.part(item.label, box)
    if mention.keyword == "paragraph" and item.label.isdigit() and not mention.main:
        article = next((c for c in outline.chain(here) if c.kind == "article"), None)
        if article and (own := resolver.bracket_in(article, item.label)):
            return Resolution("resolved", [own], 0.9)  # treaties: "paragraphs 1 and 2"
    main = mention.main and box is not None and not _is_form(outline, box)
    return resolver.numbered(mention.keyword, item.label, at, box, main=main, title=title)


def _is_form(outline: Outline, box: Clause) -> bool:
    """Whether an attachment is an agreement of its own, so that "this Agreement" means itself."""
    return bool(_FORM.search(outline.text, box.start, min(box.end, box.start + 400)))


def _opens_line(text: str, pos: int) -> bool:
    while pos and text[pos - 1] in " \t\xa0\r":
        pos -= 1
    return pos == 0 or text[pos - 1] in "\n\f"


def _is_filing(text: str, mention: Mention) -> bool:
    """Whether this is the "Exhibit 10.1" a filing system printed above the title."""
    return (
        mention.keyword == "exhibit"
        and len(text[: min(mention.start, 2000)].strip()) < 200
        and mention.start < 2000
        and _opens_line(text, mention.start)
        and not re.search(
            r"\b(?:in|to|as|of|see)\s*$", text[max(0, mention.start - 20) : mention.start]
        )
    )


_STRUCTURE = re.compile(
    r"(?:Section|Article|Clause|Paragraph|Schedule|Exhibit|Annex|Appendix|Part|Attachment"
    r"|Recital|Definition|Preamble)s?\b",
    re.I,
)
_MASTER = re.compile(
    r"\bISDA\b|\bSCHEDULE\s+to\s+the\s[^.;]{0,80}\bMaster\s+Agreement\b", re.IGNORECASE
)
_FORM = re.compile(
    r"\b(?:FORM\s+OF|Form\s+of|AGREEMENT|CONTRACT|DEED|LEASE|GUARANT(?:EE|Y)|INDENTURE"
    r"|This\s+(?:[A-Z][\w-]*\s+){0,4}(?:Agreement|Contract|Deed|Lease|Guarantee)"
    r"\s+(?:is\s+)?(?:made|dated|entered))\b"
)
_FORMS = re.compile(r"Schedule\s+(?:13[DGE]\b|14[A-FN]\b|TO\b|K-1\b)")


def _is_title(text: str, mention: Mention) -> bool:
    """Whether this is a heading such as "Section B: The Services", not a citation."""
    single = len(mention.items) == 1
    if (
        single
        and mention.keyword in ATTACHMENTS
        and re.match(r":\s+[A-Z]", text[mention.end : mention.end + 4])
    ):
        return (
            re.search(
                r"(?:[.:;]|\n|[A-Z][\w’'-]*)\s*$", text[max(0, mention.start - 30) : mention.start]
            )
            is not None
        )
    letter = single and mention.items[0].label.isalpha()
    return (
        letter and text[mention.end : mention.end + 1] == ":" and _opens_line(text, mention.start)
    )


def _scope(
    text: str, mention: Mention, own: frozenset[str], foreign: frozenset[str], *, amends: bool
) -> tuple[ReferenceScope, str]:
    """Whether a citation is to this contract, from the words around it."""
    if mention.this:
        return "internal", ""
    if m := _FORMS.match(text, mention.start):
        return "external", m[0]
    after = text[mention.end : mention.end + 260]
    mention.main = _MAIN_AFTER.match(after) is not None
    if _SELF_AFTER.match(after) or _ATTACHED.match(after):
        return "internal", ""
    if re.match(r"[\s\xa0]*,?[\s\xa0]*there(?:of|to|in|under)\b", after) or (
        mention.items and re.search(r"\d-\d{3}", mention.items[0].label)
    ):
        return "external", ""
    if mention.keyword not in ATTACHMENTS and (m := _ACT_AFTER.match(after)):
        return "external", " ".join(m["name"].split())
    before = text[max(0, mention.start - 60) : mention.start]
    if m := _LAW_BEFORE.search(before):
        return "external", m[0].strip(" ,(")
    if mention.keyword not in ATTACHMENTS and (m := _LAW_AFTER.match(after)):
        return "external", m[0].strip()
    if m := re.search(
        r"\b(?P<name>(?:[A-Z][\w-]*\s+){0,5}(?:Agreement|Lease|Plan|Contract|Indenture|Deed"
        r"|Policy))[’']s?\s+$|\b(?P<other>(?:[A-Z][\w-]*\s+){1,5}(?:Agreement|Lease|Plan"
        r"|Contract|Indenture|Deed)),?\s+$",
        before,
    ):
        name = m["name"] or m["other"]
        if " ".join(name.split()).lower() in foreign:
            return "external", name
    if _FORM_BEFORE.search(before):
        return "external", ""
    if amends and (
        _CHANGED.match(after)
        or _EDITED_AFTER.match(after)
        or _EDITED_BEFORE.search(before)
        or (_ITEM_BEFORE.search(before) and re.match(r"[\s\xa0]*[-–—][\s\xa0]", after))
    ):
        return "external", ""
    if m := _OTHER_AFTER.match(after):
        name = m["name"].strip(" .,)")
        if owner := _OWNER.match(name):
            name = owner["rest"]
        low = " ".join(name.lower().split())
        behind = after[m.end() :]
        if re.search(r"\byour\b", m["which"]) and name[0].isupper():
            return "external", name  # a letter that cites "your Employment Agreement"
        if name.islower():
            if _ANOTHER.search(m["which"]) or _MADE_WITH.match(behind):
                return "external", name
        elif low in own and (
            (re.match(rf"{_G}dated\b", behind) and "the" not in m["which"])
            or re.match(rf"{_G}between{_G}(?!(?:the{_G})?[Pp]art|us\b|you\b|them\b)", behind)
        ):
            return "external", name
        if low in own:
            return "internal", ""
        if low in foreign:
            return "external", name
        if _LAW.search(name):
            return "external", name
        if not (name[0].isupper() or name[0].isdigit()) or _STRUCTURE.match(name):
            return ("external", name) if name.islower() and low != "agreement" else ("unknown", "")
        direct = m["how"].endswith("of") or mention.keyword in ATTACHMENTS
        if not direct or _HOLDER.match(behind):
            return "unknown", ""
        titled = re.search(r"\b(?:the|that|such|said)\b", m["which"])
        short = re.fullmatch(r"[A-Z]{2,6}", name)
        far = titled and (" " in name or short or mention.keyword in ATTACHMENTS)
        if (
            _INSTRUMENT.search(name)
            or far
            or re.fullmatch(r"[A-Z]{2,5}[- ]?\d{2,6}(?:-\d+)?", name)
        ):
            return "external", name
        return "unknown", name if titled else ""
    return "unknown", ""


def resolve_mentions(
    text: str,
    mentions: Sequence[Mention],
    outline: Outline,
    own: frozenset[str] = frozenset(),
    foreign: frozenset[str] = frozenset(),
) -> list[Resolved]:
    """Resolve every citation.

    ``own`` and ``foreign`` are lower-case names of documents: the first are
    names for this contract, the second are defined names of other documents.
    """
    resolver = Resolver(outline)
    if m := AGREED.search(text, 0, 20_000):
        resolver.agreed = m.start()
    titles = {pos for start, end in outline.titles for pos in range(start, end)}
    mentions = [
        m
        for m in mentions
        if m.start not in titles
        and not _is_filing(text, m)
        and not _is_title(text, m)
        and not (m.keyword == "part" and _WORKS.match(text, m.end))
        and not (_opens_line(text, m.start) and _CONTENTS_LINE.match(text, m.end))
    ]
    kept = {id(m) for m in mentions}
    for mention in mentions:
        box = mention.container
        if box is not None and not box.silent and id(box) not in kept:
            mention.container = None
    scopes = _scopes(text, mentions, own, foreign)
    changes = [(m.end(), " ".join(m["name"].split())) for m in _CHANGES.finditer(text)]
    highest = max((c.number[0] for c in outline.clauses if c.number and not c.marks), default=0)
    out: list[Resolved] = []
    for mention in mentions:
        here = outline.at(mention.start)
        blank = Resolved(
            mention.start,
            mention.end,
            mention=(mention.start, mention.end),
            keyword=mention.keyword,
            label="",
            scope="internal",
            status="blank",
            clause=here.id if here else None,
            relation=_relation(text, mention.start),
            this=mention.this,
        )
        if mention.blank:
            out.append(blank)
        elif mention.bare and scopes[id(mention)][0] == "external":
            out.append(replace(blank, status="external", scope="external"))
        elif mention.every:
            targets = [
                c.id
                for c in outline.clauses
                if c.kind == "attachment"
                and c.parent is None
                and c.full.lower().startswith(mention.keyword)
            ]
            if targets and scopes[id(mention)][0] != "external":
                found = replace(blank, status="resolved", targets=tuple(targets), confidence=0.7)
                out.append(found)
        elif mention.bare:
            if target := (
                _neighbour(outline, here, mention)
                if mention.step
                else _cited_before(outline, out, mention)
                if mention.back
                else _enclosing(outline, here, mention.keyword, sub=mention.sub)
            ):
                found = replace(blank, status="resolved", targets=(target.id,), confidence=0.9)
                out.append(found)
        else:
            scope, instrument = scopes[id(mention)]
            previous: tuple[str, ...] = ()
            for item in mention.items:
                filled = _fill(resolver, mention, item, blank, scope, highest)
                if filled.status == "missing" and (
                    other := _another(resolver, mention, item, own, changes)
                ):
                    filled.status = filled.scope = "external"
                    instrument = other
                if mention.ordinal and (
                    filled.status != "resolved"
                    or (mention.keyword == "paragraph" and mention.container is not None)
                ):
                    continue
                if scope == "unknown" and instrument:  # "Section 3 of the Lender"
                    filled.confidence = round(filled.confidence * 0.7, 3)
                # A partial match for 5(a) only points at its parent. Using 5 as
                # an endpoint would invent links and put the fault on another clause.
                endpoint = filled.targets if filled.status == "resolved" else ()
                if item.until and previous and endpoint:
                    filled.targets = _between(outline, previous, endpoint)
                previous = endpoint
                if filled.scope == "external":
                    filled.instrument = instrument
                out.append(filled)
    _tie_containers(out, mentions)
    return out


def _another(
    resolver: Resolver,
    mention: Mention,
    item: Item,
    own: frozenset[str],
    changes: Sequence[tuple[int, str]],
) -> str:
    """Name the other document that a number missing here belongs to, or return ""."""
    text = resolver.outline.text
    if mention.keyword in ATTACHMENTS or mention.container is not None or mention.this:
        return ""
    if m := _OF_NAMED.match(text, item.end):
        name = " ".join(m["name"].split())
        if name.lower() not in own and not _STRUCTURE.match(name):
            return name
    if m := _NAME_OPENS.search(text, max(0, mention.start - 60), mention.start):
        return m[0].strip(" (")
    # "The General Conditions apply with these changes: (a) Section 3.08 is deleted"
    i = bisect.bisect_right(changes, (mention.start, "")) - 1
    if i >= 0:
        at, name = changes[i]
        here = resolver.outline.at(at - 1)
        if here is not None and mention.start < here.end:
            return str(name)
    return ""


def _scopes(
    text: str, mentions: Sequence[Mention], own: frozenset[str], foreign: frozenset[str]
) -> dict[int, tuple[ReferenceScope, str]]:
    """Decide for each mention, by ``id``, whether it cites this contract or another text."""
    scopes: dict[int, tuple[ReferenceScope, str]] = {}
    amends = _amends(text)
    if not amends:  # "clause 6 of the Licence", in a text that calls itself "this Licence"
        own |= {m["name"].lower() for m in _THIS_ONE.finditer(text)} - foreign
    # New wording that an amendment quotes speaks for the contract it goes into.
    quoted = [m.span() for m in _NEW_WORDING.finditer(text)] if amends else []
    for mention in reversed(mentions):
        scope = _scope(text, mention, own, foreign, amends=amends)
        i = bisect_right(quoted, (mention.start, len(text))) - 1
        if mention.foreign or (i >= 0 and mention.start < quoted[i][1]):
            scope = ("external", scope[1])
        elif mention.foreign is False and scope[0] == "external":
            scope = ("unknown", "")
        box = mention.container
        if box is not None and id(box) in scopes and box.start > mention.start:
            outer = scopes[id(box)]
            if scope[0] != "external" and outer[0] != "unknown":
                scope = outer
        scopes[id(mention)] = scope
    for mention in mentions:
        box = mention.container
        unknown = scopes[id(mention)][0] == "unknown"
        if box is not None and box.start < mention.start and unknown:
            scopes[id(mention)] = scopes[id(box)]
    # A list shares what follows it: "Section 2 and Section 3 of the Lease".
    for i in range(len(mentions) - 2, -1, -1):
        before, after = mentions[i], mentions[i + 1]
        if (
            scopes[id(before)][0] == "unknown"
            and scopes[id(after)][0] == "external"
            and re.fullmatch(r"[\s,]*(?:and|or|and/or)?[\s,]*", text[before.end : after.start])
        ):
            scopes[id(before)] = scopes[id(after)]
    return scopes


def _fill(
    resolver: Resolver,
    mention: Mention,
    item: Item,
    blank: Resolved,
    scope: ReferenceScope,
    highest: int,
) -> Resolved:
    """Resolve one label of a mention. ``highest`` is the last clause number of the contract."""
    if scope == "external":
        result = Resolution("external", [])
    else:
        plain = mention.container is None and item.title is None and item.label[:1] != "("
        at = (mention.keyword, item.label, blank.clause, mention.main)
        found = resolver.known.get(at) if plain else None
        result = found or _resolve(resolver, mention, item, mention.start)
        if plain:
            resolver.known[at] = result
    status = result.status
    if resolver.amends and status == "missing" and not mention.this:
        scope = status = "external"  # the numbers are those of the document it changes
    if status == "missing" and re.match(r"[A-Z]{1,2}\d+\.", item.label):
        scope = status = "external"  # "clause S2.16", when no clause here is numbered so
    targets = tuple(c.id for c in result.clauses)
    if mention.of_term is not None:
        status, targets = "partial", ()
    elif scope == "unknown":
        scope = "internal"
        known = status in {"resolved", "partial", "listed", "ambiguous"}
        if not (known or mention.keyword in ATTACHMENTS or mention.outer):
            head = split_label(item.label)[0]
            value = number(re.sub(r"[A-Z]$", "", head)) if head else None
            far = value is not None and value[0] > max(highest + 10, 30)
            if mention.keyword in {"rule", "item"} or far or (resolver.form and head):
                scope = status = "external"
    if mention.keyword == "rule" and status != "resolved":
        scope, status, targets = "external", "external", ()
    return replace(
        blank,
        start=item.start,
        end=item.end,
        label=_full_label(mention, item, result, scope).strip(),
        scope=scope,
        status=status,
        targets=targets,
        term=mention.of_term,
        title=item.title,
        confidence=round(result.confidence, 3),
    )


def _tie_containers(found: list[Resolved], mentions: Sequence[Mention]) -> None:
    """Point "paragraph 3" in "paragraph 3 of Schedule 2" at the reference to the schedule."""
    first: dict[Range, int] = {}
    for i, r in enumerate(found):
        first.setdefault(r.mention, i)
    boxes = {
        (m.start, m.end): (m.container.start, m.container.end)
        for m in mentions
        if m.container is not None
    }
    for r in found:
        if r.mention in boxes:
            r.within = first.get(boxes[r.mention])


def _full_label(mention: Mention, item: Item, result: Resolution, scope: ReferenceScope) -> str:
    if mention.keyword in ATTACHMENTS or mention.keyword == "part":
        return f"{mention.keyword.capitalize()} {item.label}"
    if (
        item.label.startswith("(")
        and result.status == "resolved"
        and result.clauses
        and scope != "external"
    ):
        return result.clauses[0].full
    return item.label


def _between(outline: Outline, first: tuple[str, ...], last: tuple[str, ...]) -> tuple[str, ...]:
    """Everything from the start to the end of "3 to 7", when both are siblings."""
    if len(first) != 1 or len(last) != 1:
        return last
    a, b = outline.by_id[first[0]], outline.by_id[last[0]]
    if a.parent != b.parent or a.start >= b.start:
        return last
    siblings = outline.children[a.parent]
    start = bisect_right(siblings, a.start, key=attrgetter("start"))
    end = bisect_right(siblings, b.start, lo=start, key=attrgetter("start"))
    return tuple(c.id for c in siblings[start:end])


def _relation(text: str, pos: int) -> ReferenceRelation:
    before = text[max(0, pos - 110) : pos]
    low = before.lower()
    if not any(hint in low for hint in _HINTS):
        return "refers_to"
    # Read back through a list. Stop at a nearer independent phrase, as
    # in "Despite clause 2, the Buyer shall pay as set out in clause 4".
    points = [(0, False), *((m.end(), m[0].startswith(",")) for m in _JOIN.finditer(before))]
    for start, comma in reversed(points):
        for name, pattern in _RELATIONS:
            if pattern.search(before, start):
                return name
        if _NEW_ACT.search(before, start) or (comma and _NEW_POINT.search(before, start)):
            break
    return "refers_to"


_THIS_ONE = re.compile(rf"\bthis{_G}(?P<name>deed|lease|licen[cs]e)\b", re.IGNORECASE)
_NEAR = 400  # characters back to what "that clause" means
_NEW_WORDING = re.compile(r"“[^”]{40,6000}”")


def _amends(text: str) -> bool:
    """Whether this document changes another one, whose numbers it then cites."""
    return (
        _AMENDING.search(text, 0, 1500) is not None
        or len(_ORDERS.findall(text)) > 4
        or len(_EDITS.findall(text)) > 4
        or _VARIES.search(text, 0, 8000) is not None
    )


def _neighbour(outline: Outline, here: Clause | None, mention: Mention) -> Clause | None:
    """Find "the foregoing paragraph": the clause beside the one it is written in."""
    step = mention.step
    for clause in outline.chain(here):
        if mention.keyword == "article":
            if clause.kind != "article":
                continue
        elif clause.kind != "clause":
            return None
        elif clause.marks if mention.keyword != "paragraph" and not mention.sub else False:
            continue  # "the preceding clause" of 6(1) is clause 5
        beside = outline.children[clause.parent]
        at = bisect_left(beside, clause.start, key=attrgetter("start"))
        # Labels supplied by a reader can share their start.
        while at < len(beside) and beside[at].id != clause.id:
            at += 1
        if at == len(beside):
            continue
        at += step
        while 0 <= at < len(beside):
            if beside[at].kind == clause.kind:
                return beside[at]
            at += step
    return None


def _cited_before(outline: Outline, found: Sequence[Resolved], mention: Mention) -> Clause | None:
    """Find "that clause": what the last citation in the same sentence or two pointed at."""
    for r in reversed(found):
        if mention.start - r.end > _NEAR:
            return None
        if r.keyword == mention.keyword and r.status == "resolved" and len(r.targets) == 1:
            return outline.by_id[r.targets[0]]
        if r.keyword == mention.keyword:
            return None
    return None


def _enclosing(
    outline: Outline, here: Clause | None, keyword: str, *, sub: bool = False
) -> Clause | None:
    """Find what "this Section" means where it is written."""
    chain = outline.chain(here)
    if keyword == "provision":
        return next((c for c in chain if c.kind == "clause"), None)
    if sub and keyword in {"section", "clause"}:
        level = next((c for c in chain if len(c.marks) == 1), None)
        if level is None:  # "2.1" is the sub-clause of clause 2
            level = next((c for c in chain if len(c.number) == 2 and not c.marks), None)
        return level
    if keyword in ATTACHMENTS or keyword == "part":
        return next(
            (
                c
                for c in chain
                if c.kind in {"attachment", "part"} and c.full.lower().startswith(keyword)
            ),
            None,
        )
    if keyword == "article":
        tops = [c for c in chain if c.kind == "clause" and len(c.number) == 1 and not c.marks]
        return next((c for c in chain if c.kind == "article"), tops[0] if tops else None)
    if keyword == "section" and (
        lettered := next(
            (c for c in chain if c.kind == "article" and c.full[:8] == "Section "), None
        )
    ):
        return lettered
    if keyword in {"section", "clause"}:
        numbered = [c for c in chain if c.number and not c.marks and c.kind == "clause"]
        article = next((c for c in chain if c.kind == "article"), None)
        # In 2.12 "this clause" is clause 2, not one of its paragraphs.
        return numbered[-1] if numbered else article
    if keyword == "paragraph" and here is not None and len(here.marks) == 1:
        above = outline.by_id.get(here.parent or "")
        if here.marks[0].isdigit() and above is not None and above.number and not above.marks:
            return above  # in UK drafting "(2)" is a sub-paragraph
    if keyword == "paragraph":
        # An item in the middle of a line, "(ii) the costs", is part of a paragraph.
        whole = [c for c in chain if c.kind in {"clause", "article"}]
        return next(
            (c for c in whole if _opens_line(outline.text, c.start)), next(iter(whole), None)
        )
    return None
