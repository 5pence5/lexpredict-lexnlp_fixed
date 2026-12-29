# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading parties from documents that never say "between": letters, notes, awards and policies.

These name each party where they give it a label ('Acme, Inc. (the "Company")'), in the
address of a letter, or after wording such as "promises to pay to the order of".
"""

from __future__ import annotations

import re

from .introduction import _NOT_A_NAME, Draft, _labels, _paren_end, clean, kind_of
from .legal_forms import FORM_RE, GOVERNMENT_RE, same_name
from .names import PERSON_RE, has_form, looks_organisational, read_name
from .places import place_code
from .records import Alias
from .roles import is_role

_WINDOW = 7000
_LABELLED = re.compile(
    r"\(\s{0,3}(?:(?:hereinafter|hereafter|herein|together\s+with[^()\"“]{0,80}?|collectively|referred|called|known|to|as|or|sometimes|each|an?|the|The),?\s+){0,8}[\"“”'‘]?\s?"
    r"(?P<label>[A-Z][A-Za-z\-]+(?:\s[A-Z][A-Za-z\-]+){0,2})[,.]?\s?[\"”“'’]?\s{0,2}(?:\)|,|or\b|and\b)"
)
# Labels of things and of people who are not parties.
_NOT_PARTY = re.compile(
    r"(?i)^(?:board|committee|plan|award|note|notes|agreement|letter|shares?|units?|sec|commission|trustees?|administrator|affiliates?|subsidiar(?:y|ies)|act|code|"
    r"compensation\s+committee|management|states?|person|persons|members?|team)$"
)
_GAP = re.compile(
    r"[\s,.]*(?:\((?!the\b)[^()]{0,120}\)[\s,.]*)?(?:(?:an?|the|as|whose|having|with|of|formerly|f/k/a|fka|d/b/a|together|its|organi[sz]ed|incorporated|existing|located|or)\b[^()\n]{0,260})?[\s,.]*"
)
# Another agreement's parties: "the Merger Agreement by and among the Company, X (“Parent”)".
_ELSEWHERE = re.compile(
    r"(?i)\b(?:(?:agreement|contract|merger|plan)\b[^.;]{0,80}\b(?:between|among)|subsidiar(?:y|ies)\s+of|affiliates?\s+of|behalf\s+of\s+itself|predecessor|acquired\s+by|laws\s+of)\b[^.;]{0,120}$"
)
_DEAR = re.compile(
    r"\bDear\.?\s+(?:(?:Mr|Mrs|Ms|Dr)\.?\s+)?([A-Z][\w'’\-]+)(?:\s+[A-Z][\w'’\-]+)?\s{0,3}[:,]"
)
_PAYEE = re.compile(
    r"(?:\bto\s+the\s+order\s+of,?|\bin\s+favou?r\s+of|\bcertif(?:y|ies)\s+that,?(?:\s+for\s+value(?:\s+received)?,?)?|\bpromises?\s+to\s+pay\s+to|\bhereby\s+(?:grants?|issues?|awards?)\s+to|\bhas\s+(?:granted|awarded)\s+to)\s+(?:the\s+)?(?=[A-Z])"
)
_FIELD = re.compile(
    r"\b(?P<label>Participant|Grantee|Optionee|Employee|Executive|Holder|Awardee|Recipient|Director|Lender|Borrower|Payee|Maker)(?:\s+Name|['’]s\s+Name)?\s{0,3}:\s{0,3}(?=[A-Z])"
)
# "TO: Ann Reed FROM: ..."
_MEMO = re.compile(r"\b(?:TO|To)\s?:\s{0,3}(?=[A-Z][^:]{3,80}?(?P<sender>FROM|From)\s?:)")
_NOT_PEOPLE = re.compile(
    r"(?i)\b(?:grant|award|plan|date|number|shares?|agreement|company|name|address|stock|unit|performance|exhibit|section|dear|board|street|avenue|suite|executive|officer|president|employment|"
    r"offer|letter|re|separation|retention|amendment|version|form|notice|subject|january|february|march|april|may|june|july|august|september|october|november|december|private|confidential|via|email|common|the)\b"
)


def _name_before(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Find the name that a label in parentheses at ``end`` belongs to."""
    best: tuple[int, int] | None = None
    floor = start
    for match in re.finditer(r"(?<![\w.&'’\-])[A-Z0-9][\w.&'’\-]*", text[start:end]):
        at = start + match.start()
        if at < floor or re.match(r"\d+\.\d|\d{4}[\-–—]", match[0]):
            continue
        span = read_name(text, at, end)
        if span is None:
            continue
        name = clean(text[slice(*span)])
        if re.search(r"(?i)\b(?:in|of|under)\s+(?:the\s+)?$", text[max(start, at - 12) : at]) and (
            GOVERNMENT_RE.match(name) or place_code(name)
        ):
            continue  # "resident in the State of Florida"
        person = PERSON_RE.fullmatch(name) and not _NOT_PEOPLE.search(name)
        # "of Alder (the "Company")": no ending, but the label says it is a company.
        bare = (
            re.match(r"\s*\((?:the\s+)?[\"“]?$", text[span[1] : end + 1])
            and re.search(
                r"(?i)\b(?:of|by|with|at|between|from)\s+$", text[max(start, at - 9) : at]
            )
            and re.match(
                r"(?i)(?:Company|Corporation|Employer|Bank|Firm)\b",
                text[end : end + 16].lstrip('("“ ').removeprefix("the ").lstrip('"“ '),
            )
            and not _NOT_PEOPLE.search(name)
            and not GOVERNMENT_RE.match(name)
        )
        if not (looks_organisational(name) or person or bare) or _NOT_A_NAME.match(name):
            continue
        if has_form(name) or person or span[1] >= end - 3:
            floor = span[1]
        if _GAP.fullmatch(text, span[1], end) and (
            best is None or not has_form(clean(text[slice(*best)]))
        ):
            best = span
    return best


def read_openings(text: str) -> list[Draft]:
    """Read the parties of a letter, note, award or policy."""
    drafts: list[Draft] = []

    def add(span: tuple[int, int], label: Alias | None, score: float) -> None:
        name = clean(text[slice(*span)])
        same = next((d for d in drafts if d.name and same_name(d.name, name)), None)
        if same is None:
            same = Draft(name, *span, kind=kind_of(name, described=False), score=score)
            drafts.append(same)
        if label and all(a.text != label.text for a in same.aliases):
            same.aliases.append(label)

    window = min(len(text), _WINDOW)
    seen: set[str] = set()
    for match in _LABELLED.finditer(text, 0, window):
        label = clean(match["label"])
        if not is_role(label) or _NOT_PARTY.match(label) or label in seen:
            continue
        span = _name_before(text, max(0, match.start() - 330), match.start())
        if span is None or _ELSEWHERE.search(text[max(0, span[0] - 220) : span[0]]):
            continue
        seen.add(label)
        add(span, Alias(label, match.start("label"), match.end("label"), True), 3.0)
        # '("Alder" or the "Company")' gives two labels.
        opened = text.rfind("(", 0, match.start("label"))
        for other, a, b in _labels(text, opened, _paren_end(text, opened, len(text))):
            if other != label and not _NOT_PARTY.match(other):
                add(span, Alias(other, a, b, is_role(other)), 3.0)
    for match in _FIELD.finditer(text, 0, min(window, 4000)):
        if match["label"] in seen:
            continue
        if person := _person_at(text, match.end(), window):
            seen.add(match["label"])
            add(person, Alias(match["label"], match.start("label"), match.end("label"), True), 2.5)
    for match in _PAYEE.finditer(text, 0, window):
        span = read_name(text, match.end(), window)
        if span and (
            has_form(text[slice(*span)]) or (span := _person_at(text, match.end(), window))
        ):
            add(span, None, 2.5)
            break
    if (memo := _MEMO.search(text, 0, 3000)) and (
        person := _person_at(text, memo.end(), memo.start("sender"))
    ):
        add(person, None, 2.5)
    dear = _DEAR.search(text, 0, 5000)
    if dear:
        letter = _addressee(text, dear)
        if letter and not any(d.kind == "individual" for d in drafts):
            add(letter, None, 2.5)
        if not any(d.kind == "company" for d in drafts) and (sender := _sender(text, dear.end())):
            add(sender, None, 2.0)
    drafts.sort(key=lambda d: d.start)
    return drafts


def _person_at(text: str, start: int, end: int) -> tuple[int, int] | None:
    line = text.find("\n", start, end)
    end = line if line > start else end
    match = PERSON_RE.match(text, start, min(end, start + 60))
    if match is None:
        return None
    words = match[0]
    stop = _NOT_PEOPLE.search(words)
    value = (words[: stop.start()] if stop else words).rstrip(" ,\n\t")
    if len(value.split()) < 2 or looks_organisational(value):
        return None
    return start, start + len(value)


def _addressee(text: str, dear: re.Match[str]) -> tuple[int, int] | None:
    """Find who a letter is written to: the name above "Dear Ann" that says Ann."""
    called = re.escape(dear[1])
    for match in re.finditer(
        rf"(?!(?:Mr|Mrs|Ms|Dr)\b)(?:{called}(?:\s[A-Z][\w.'’\-]*){{1,3}}|(?:[A-Z][\w.'’\-]*\s){{1,3}}{called})(?!\w)",
        text[: dear.start()],
    ):
        value = match[0]
        # Start after a date, a heading or a title that runs into the name.
        while (stop := _NOT_PEOPLE.search(value)) and stop.end() < len(value):
            value = value[stop.end() :].lstrip(" ,.")
        begin = match.end() - len(value)
        found = _person_at(text, begin, dear.start()) or _person_at(text, begin, match.end())
        if found and dear[1] in text[slice(*found)]:
            if text[found[1] - 1 : found[1]] == "." or found[1] <= match.end():
                return found
            return found[0], match.end()
    # "Christopher Lee ... Dear Chris": the name that stands right after the date.
    for match in re.finditer(
        r"\b(?:19|20)\d\d\s{1,40}(?:(?:Mr|Mrs|Ms|Dr)\.?\s)?", text[: dear.start()]
    ):
        found = _person_at(text, match.end(), dear.start())
        if found and text[found[0]] == dear[1][0]:
            return found
        if found and any(w.startswith(dear[1][:3]) for w in text[slice(*found)].split()):
            return found
    # "Mr. Robert P. Nault" above "Dear Bob".
    titled = re.compile(r"(?m)^\W{0,9}(?:Mr|Mrs|Ms|Dr)\.?\s(?=[A-Z][^\n,]{3,40}\s*(?:,|\n))")
    for match in titled.finditer(text, 0, dear.start()):
        if found := _person_at(text, match.end(), dear.start()):
            return found
    return None


def first_company(text: str) -> list[Draft]:
    """Name the company of a policy or plan, which has no second party."""
    for form in FORM_RE.finditer(text, 0, min(len(text), 1500)):
        more = re.compile(r"[ ,]{1,2}").match(text, form.end())
        second = FORM_RE.match(text, more.end()) if more else None  # "Pty Ltd"
        if second and not re.fullmatch(r"(?i)(?:ltd|limited|inc|llc)\.?", second[0]):
            second = None  # "INC., AS AGENT", where "AS" is also a kind of company
        end = second.end() if second else form.end()
        span = _whole_line(text, form) or _name_before(text, max(0, form.start() - 90), end)
        if span and has_form(name := clean(text[slice(*span)])):
            if _ONLY_MENTIONED.search(text[max(0, span[0] - 90) : span[0]]):
                continue
            return [Draft(name, *span, score=1.0)]
    return []


# A firm that the text talks about: "cleared through X", '"Auditor" means X', "paint made by X"
_ONLY_MENTIONED = re.compile(
    r"(?i)(?:\b(?:through|made\s+by|sent\s+by(?:\s+\w\))?|goes\s+to|go\s+to|listed\s+on|approved\s+by|insured\s+(?:by|with)|audited\s+by)"
    r"|[\"“](?:[\w ]*(?:auditor|valuer|surveyor|registrar|rating\s+agency|exchange|bank|counsel|expert|insurer|arbitrator)s?)[\"”]\s*(?:means|shall\s+mean)\s*:?)\s*(?:the\s+|an?\s+)?$"
)
_LINE = re.compile(
    r"(?P<name>[A-Z][A-Z.&'’\-]*(?:[ ](?:\([A-Z]+\)|[A-Z&][A-Z.&'’\-]*)){1,7})[.,]?[ \t]*(?=\n|\Z)"
)


def _whole_line(text: str, form: re.Match[str]) -> tuple[int, int] | None:
    """Read "TARN SAND AND GRAVEL LIMITED", in capitals on a line of its own."""
    start = text.rfind("\n", 0, form.start()) + 1
    match = _LINE.match(text, start)
    if (
        match is None
        or not re.search(r"\sAND\s", match["name"])
        or match.end("name") < form.end() - 1
    ):
        return None
    left = match["name"].split(" AND ")[0]
    return None if has_form(left) or GOVERNMENT_RE.match(left) else match.span("name")


def _sender(text: str, start: int) -> tuple[int, int] | None:
    """Find the company a letter speaks for: the first one named with "with", "of" or "join"."""
    for form in FORM_RE.finditer(text, start, min(len(text), start + 2500)):
        span = _name_before(text, max(start, form.start() - 90), form.end())
        if span and has_form(clean(text[slice(*span)])):
            return span
    return None
