# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading public bodies and unions that agree without the usual labels.

"This memorandum is made between the Home Office, NHS England and the Department of
Health" gives no company ending, no address and no short name, so the usual reading is
not sure of it. A list that holds nothing but bodies is sure enough. Some agreements
also leave a long list of names to an appendix.
"""

from __future__ import annotations

import re

from .introduction import Draft, _labels, _paren_end, clean, kind_of
from .legal_forms import same_name
from .names import has_form, looks_organisational, read_name
from .records import Alias, PartyKind
from .roles import is_role, only_role

_BODY = re.compile(
    r"(?i)\b(?:office|england|scotland|wales|ministers|governments?|commissioners?|treasury|"
    r"services?|administration|secretary\s+of\s+state|inspectorate|executive|unions?|"
    r"chancellor|police|nhs|regulator|survey|corps|bureau)\b"
)
_BETWEEN = re.compile(
    r"\b(?:(?i:between|among|amongst)|(?i:participants|parties)\s[^.:;\n]{0,60}\bare|(?i:signed\s+jointly\s+by))\b\s*:?\s*"
)
# "The Treasury and the Ministry of Finance ... have entered into the following Agreement"
_SENTENCE = re.compile(r"(?:^|\n[ \t]*\n|(?i:\bnow,?\s+therefore,?))[ \t]*(?=[A-Z])")
_AGREE = re.compile(
    r"[^.;]{0,300}?\b(?:have\s+(?:entered|agreed|reached)|(?:do\s+)?hereby\s+agree|agree\s+(?:as|that|to))\b"
)
_SEPARATOR = re.compile(
    r"(?:\s|[,;:]|(?i:and|the)\b(?=[\s,])|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)](?=\s))+"
)
_CLASS = re.compile(
    r"(?P<noun>organi[sz]ations|bodies|authorities|providers|departments|employers|practices|"
    r"schools|members|lenders|companies)\s+(?:participating|listed|named|taking\s+part|"
    r"signing|whose|which|that|set\s+out)\b"
)


def is_body(name: str) -> bool:
    """Tell whether a name reads as an organisation or a public body."""
    if re.match(r"(?i)(?:hours|terms|years?|period|levels?|date)\s+of\b", name):
        return False
    return looks_organisational(name) or bool(_BODY.search(name))


def body_kind(name: str) -> PartyKind:
    """Classify a body, which is never a person even where its name reads like one."""
    kind = kind_of(name, described=False)
    return "government" if kind == "individual" else kind


_PARENT = re.compile(r"(?i)(?:U\.\s?S\.\s+)?department\s+of\b")
_INITIALS = re.compile(r"\s{0,3}\(\s*(?:the\s+)?[\"“]?([A-Z][A-Za-z&]{1,8})[\"”]?\s*\)")
# "between DCLG and NHBC", "given by FDQ to the Office of ... (Ofqual)"
_SHORT_PAIR = re.compile(
    r"\b(?i:between)\s+(?:the\s+)?(?P<a>[A-Z]{3,8})\s+(?i:and)\s+(?:the\s+)?(?P<b>[A-Z]{3,8})\b(?![ \t]+[A-Z])"
)
_GIVEN = re.compile(
    r"\b(?i:undertaking|assurance|guarantee|commitment|pledge)s?\s+(?i:given|made|provided|offered)\s+(?i:by)\s+(?i:the\s+)?"
    r"(?=[A-Z])"
)


def _stands_for(short: str, name: str) -> bool:
    """Tell whether "CGA" is made of the first letters of "Common Ground Alliance"."""
    words = re.findall(r"[A-Za-z][\w’']*", name)
    letters = "".join(w[0] for w in words if w.lower() not in {"of", "and", "the", "for"})
    return len(words) > 1 and letters.upper() == short.upper()


def _short_sides(text: str, window: int) -> list[Draft]:
    """Read parties that only have initials, or the two sides of an undertaking."""
    for match in _SHORT_PAIR.finditer(text, 0, window):
        if all(len(re.findall(rf"\b{match[g]}\b", text)) >= 3 for g in "ab"):
            return [
                Draft(match[g], *match.span(g), kind="other", source="form", score=2.0)
                for g in "ab"
            ]
    for match in _GIVEN.finditer(text, 0, window):
        giver = read_name(text, match.end(), window)
        to = re.compile(r"\s*(?:\([^()\n]{1,40}\)\s*)?(?i:to)\s+(?i:the\s+)?").match(
            text, giver[1] if giver else match.end(), window
        )
        taker = read_name(text, to.end(), window) if to else None
        if giver and taker and is_body(clean(text[slice(*taker)])):
            out = []
            for span in (giver, taker):
                name = clean(text[slice(*span)])
                draft = Draft(name, *span, kind=body_kind(name), source="form", score=2.0)
                if short := re.compile(r"\s*\(\s*([A-Z][A-Za-z]{2,9})\s*\)").match(text, span[1]):
                    draft.aliases.append(Alias(short[1], *short.span(1), False))
                out.append(draft)
            return out
    return []


_JOB = re.compile(r"(?i)(?:deputy|chief|head|director|permanent|assistant|managing|executive)\s")
_PLACES = frozenset(["city", "town", "village", "county", "state"])
_DEAR = re.compile(r"(?m)^[ \t]*Dear\s+[A-Z\[]")


def _letterhead(text: str) -> list[Draft]:
    """Read the body that writes a letter and the body it writes to, both above "Dear"."""
    dear = _DEAR.search(text, 0, 2500)
    if dear is None:
        return []
    found: list[Draft] = []
    for line in re.compile(r"(?m)^[ \t]*(?=[A-Z])").finditer(text, 0, dear.start()):
        span = read_name(text, line.end(), dear.start())
        name = clean(text[slice(*span)]) if span else ""
        if (
            not span
            or len(name.split()) < 2
            or _JOB.match(name)
            or not is_body(name)
            or only_role(name)
        ):
            continue
        if has_form(name) or name.split()[0].lower() in _PLACES:
            return []
        if "\n" not in text[slice(*span)] and all(not same_name(d.name or "", name) for d in found):
            found.append(Draft(name, *span, kind=body_kind(name), source="form", score=2.0))
    return found if len(found) == 2 else []


_HEADING = re.compile(r"(?im)^[ \t]*parties\s+to\s+(?:the|this)\s[^\n]{0,60}$")
_ITEM = re.compile(
    r"[ \t]*(?:(?:[-–•*]|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)])[ \t]*)*(?:[Tt]he[ \t]+)?(?P<item>[^\n]*)$",
    re.M,
)


def _under_heading(text: str, window: int) -> list[Draft]:
    """Read the names below "PARTIES TO THE AGREEMENT", one on each line."""
    heading = _HEADING.search(text, 0, window)
    if heading is None:
        return []
    out: list[Draft] = []
    label: Alias | None = None
    for line in _ITEM.finditer(text, heading.end(), min(len(text), heading.end() + 3000)):
        item = line["item"].rstrip(" \t.;,").removesuffix(" and").rstrip(" \t.;,")
        if not item:
            continue
        at = line.start("item")
        if item.endswith(":"):
            word = item[:-1].strip()
            label = Alias(word, at, at + len(word), True) if is_role(word) else None
            continue
        if _NEXT_PART.match(line[0]) or len(item.split()) > 14:
            break
        span = read_name(text, at, line.end())
        if not (is_body(item) or has_form(item)) or not item[0].isupper():
            if out:
                break
            continue
        # A name that fills its line is whole, whatever it has inside.
        end = (
            at + len(item)
            if span is None or item[len(clean(text[slice(*span)])) :].strip()
            else span[1]
        )
        name = clean(text[at:end])
        out.append(
            Draft(name, at, end, kind=body_kind(name), aliases=[label] if label else [], score=3.0)
        )
        label = None
    return out if len(out) >= 2 else []


def _explained(text: str, short: str) -> tuple[int, int] | None:
    """Find "British Tourist Authority" for "BTA" in "the British Tourist Authority (BTA)"."""
    size = len(short)
    word = r"[A-Z][\w’'\-]*"
    pattern = rf"\b({word}(?:\s+(?:of\s+|and\s+|for\s+|the\s+)*{word}){{{size - 1}}})\s*\(\s*(?:the\s+)?[\"“]?{short}\b"
    for match in re.finditer(pattern, text[:20000]):
        if _stands_for(short, match[1]):
            return match.span(1)
    return None


def _read_list(text: str, start: int, limit: int) -> tuple[list[Draft], int]:
    """Read "A, B (B's label) and C" for as long as each item is a body."""
    out: list[Draft] = []
    pos = start
    while pos < limit:
        gap = _SEPARATOR.match(text, pos, limit)
        at = gap.end() if gap else pos
        if out and (at == pos or not re.search(r"[,;:]|(?i:\band\b)|^\s*\n?\s*$", text[pos:at])):
            break
        if out and re.fullmatch(r"\s*\n\s*\n\s*(?i:the)?\s*", text[pos:at]):
            break
        if out and (group := _CLASS.match(text, at, limit)):
            label = Alias(group["noun"], group.start("noun"), group.end("noun"), False)
            out.append(Draft(None, at, label.end, kind="other", aliases=[label], score=2.0))
            return out, group.end()
        span = read_name(text, at, limit)
        name = clean(text[slice(*span)]) if span else ""
        if span and _PARENT.match(name) and out and not text[pos:at].strip():
            pos = span[1]  # "the Safety Administration, U.S. Department of Labor"
            continue
        initials = re.compile(r"[A-Z]{3,6}\b").match(text, at, limit) if out else None
        if initials and (full := _explained(text, initials[0])):
            # "the Department and the BTA": a short form that the text explains elsewhere.
            out.append(Draft(clean(text[slice(*full)]), *full, kind="government", score=3.0))
            out[-1].aliases.append(Alias(initials[0], *initials.span(), False))
            pos = initials.end()
            continue
        short = _INITIALS.match(text, span[1], limit) if span else None
        known = is_body(name) or bool(short and _stands_for(short[1], name))
        if not span or not known or only_role(name):
            break
        draft = Draft(name, *span, kind=body_kind(name), score=3.0)
        pos = span[1]
        opened = re.compile(r"\s{0,3}\(").match(text, pos, limit)
        if opened:
            close = _paren_end(text, opened.end() - 1, limit)
            for word, a, b in _labels(text, opened.end() - 1, close)[:1]:
                draft.aliases.append(Alias(word, a, b, is_role(word)))
            initials = re.compile(r"\(\s*([A-Z][A-Za-z&]{1,8})\s*\)").match(
                text, opened.end() - 1, close
            )
            if initials and not draft.aliases:
                draft.aliases.append(
                    Alias(initials[1], initials.start(1), initials.end(1), is_role(initials[1]))
                )
            pos = close
        if not any(d.name and same_name(d.name, name) for d in out):
            out.append(draft)
    return out, pos


def read_bodies(text: str) -> list[Draft]:
    """Read the longest list of bodies that the first pages say the document is between."""
    window = min(len(text), 8000)
    if listed := _under_heading(text, window):
        return listed
    best: list[Draft] = []
    for pattern in (_BETWEEN, _SENTENCE):
        for match in pattern.finditer(text, 0, window):
            found, end = _read_list(text, match.end(), min(len(text), match.end() + 1500))
            if len(found) < 2 or (pattern is _SENTENCE and not _AGREE.match(text, end)):
                continue
            if (len(found), sum(len(d.name or "") for d in found)) > (
                len(best),
                sum(len(d.name or "") for d in best),
            ):
                best = found
    return best or _short_sides(text, window) or _letterhead(text)


_NAMES_IN = re.compile(
    r"\bnames?\s+(?:are|is)\s+(?:set\s+(?:out|forth)|listed|given|shown|stated)\s+(?:in|on)\s+"
    r"(?:the\s+)?(?P<where>(?i:appendix|schedule|annex|exhibit))\s+(?P<number>[A-Z0-9]{1,4})\b"
)
_NEXT_PART = re.compile(r"(?im)^[ \t]*(?:appendix|schedule|annex|exhibit)\s+[A-Z0-9]{1,4}\b")


def listed_bodies(text: str, drafts: list[Draft]) -> list[Draft]:
    """Read the names that the opening leaves to an appendix, one on each line."""
    if not drafts:
        return []
    first = min(d.start for d in drafts)
    out: list[Draft] = []
    for match in _NAMES_IN.finditer(text, first, min(len(text), first + 3000)):
        heading = re.compile(
            rf"(?im)^[ \t]*{match['where']}\s+{re.escape(match['number'])}[.:]?[ \t]*$"
        )
        found = heading.search(text, match.end())
        if found is None:
            continue
        following = _NEXT_PART.search(text, found.end())
        end = min(following.start() if following else len(text), found.end() + 12000)
        for line in re.compile(r"[^\n]+").finditer(text, found.end(), end):
            value = line[0].strip()
            words = value.split()
            if not 2 <= len(words) <= 14 or value[-1] in ".:;—-" or value.startswith("("):
                continue
            if not (is_body(value) or has_form(value)) or any(
                w[0].islower() and w not in {"of", "and", "the", "for", "in"} for w in words
            ):
                continue
            name = re.sub(r"^[Tt]he\s+", "", value)
            at = line.start() + line[0].index(name)
            if any(d.name and same_name(d.name, name) for d in [*drafts, *out]):
                continue
            out.append(Draft(name, at, at + len(name), kind=body_kind(name), score=3.0))
    return out


_OF_A_PLACE = re.compile(
    r"(?i)^(?:the\s+)?(?:\w+\s)?(?P<what>city|town|borough|village|county|state|commonwealth|university|"
    r"college|council|authority|board|department|agency|commission|institute|secretary\s+of\s+state)\b"
)
_OF_A_KIND = re.compile(
    r"(?i)\b(?P<what>city|town|borough|village|county|university|college|council|authority|board|"
    r"department|agency|commission|institute|association|hospital)$"
)


def _add_body_label(text: str, draft: Draft) -> None:
    """Take "HO" from "the Home Office (HO)", and the name a body trades under."""
    words = r"\s+".join(re.escape(w) for w in re.sub(r"(?i)^the\s+", "", draft.name or "").split())
    after = re.compile(
        rf"(?i:(?<!\w){words})\s*,?\s*(?:\(\s*(?:the\s+)?(?P<short>[A-Z][A-Za-z&\-]{{0,6}}[A-Z])\s*\)"
        r"|\(?\s*(?:now\s+)?trading\s+as\s+[\"\u201c]?(?P<trade>[A-Z][a-z]+(?:\s[A-Z][a-z]+){0,3}))"
    )
    for match in after.finditer(text):
        group = "short" if match["short"] else "trade"
        if all(a.text != match[group] for a in draft.aliases):
            draft.aliases.append(Alias(match[group], *match.span(group), False))


# A board or committee is part of a party, never a party of its own.
_INSIDE = re.compile(r"(?i)\b(?:board\s+of\s+(?:directors|managers|trustees)|committee)\b")


def _body_called(text: str, word: str) -> tuple[int, int] | None:
    """Find the one council that a text means by "the Council", when its opening names it."""
    if word not in {"Council", "University", "College", "Commission", "Authority", "Trust"}:
        return None
    spans: dict[str, tuple[int, int]] = {}
    for match in re.finditer(rf"\b(?:[A-Z][\w'’&\-]*\s(?:&\s|of\s)?){{1,4}}{word}\b", text[:1500]):
        span = match.span()
        while lead := re.match(
            r"(?:The|This|Between|And|To|From|By|With|Example|Each|If|For)\s", text[slice(*span)]
        ):
            span = span[0] + lead.end(), span[1]
        name = clean(text[slice(*span)])
        if len(name.split()) > 1 and "\n" not in text[slice(*span)]:
            spans.setdefault(name.lower(), span)
    return next(iter(spans.values())) if len(spans) == 1 else None


def add_defined_names(text: str, drafts: list[Draft]) -> None:
    """Name a role from the definitions: “Authority” means the Secretary of State for Health."""
    known = [d.name for d in drafts if d.name]
    for draft in drafts:
        if draft.name:
            continue
        for alias in [a for a in draft.aliases if a.is_role]:
            if titled := _body_called(text, alias.text):
                draft.name, (draft.start, draft.end) = clean(text[slice(*titled)]), titled
                draft.kind = body_kind(draft.name)
                break
            defined = re.search(
                rf"[\"\u201c]\s*(?i:the\s+)?(?i:{re.escape(alias.text)})\s*[\"\u201d]\s*,?\s+(?:shall\s+)?"
                r"[Mm]eans?\s*:?\s+(?i:the\s+)?(?=[A-Z])",
                text,
            )
            span = read_name(text, defined.end(), len(text)) if defined else None
            name = clean(text[slice(*span)]) if span else ""
            if span and is_body(name) and not only_role(name) and not _INSIDE.search(name):
                if any(same_name(name, k) for k in known):
                    continue
                draft.name, draft.start, draft.end = name, *span
                draft.kind = body_kind(name)
                break


_DEFINED_ROLE = re.compile(
    r"[\"\u201c]\s{0,3}(?i:the\s)?(?P<role>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)\s{0,3}[\"\u201d]\s{0,3},?\s{1,3}"
    r"(?:shall\s)?means?\s{0,3}:?\s{1,3}(?i:the\s)?(?=[A-Z])"
)


def defined_parties(text: str, drafts: list[Draft]) -> list[Draft]:
    """Return ``drafts`` with the parties that only the definitions name."""
    out = list(drafts)
    for match in _DEFINED_ROLE.finditer(text):
        role = match["role"]
        if not is_role(role) or any(a.text == role for d in out for a in d.aliases):
            continue
        acts = re.findall(rf"\b{re.escape(role)}\s+(?:shall|will|must|may|agrees)\b", text)
        span = read_name(text, match.end(), len(text)) if len(acts) >= 2 else None
        name = clean(text[slice(*span)]) if span else ""
        if (
            not span
            or only_role(name)
            or _INSIDE.search(name)
            or not (has_form(name) or is_body(name))
        ):
            continue
        label = Alias(role, match.start("role"), match.end("role"), True)
        same = next((d for d in out if d.name and same_name(d.name, name)), None)
        if same:
            same.aliases.append(label)
        else:
            out.append(Draft(name, *span, kind=body_kind(name), aliases=[label], score=2.0))
    return sorted(out, key=lambda d: d.start)


_JUSTICE_ACTS = re.compile(
    r"\b[Tt]he\s+((?:U\.S\.\s+)?Department\s+of\s+Justice)\s+(?:shall|will|may|must|agrees)\b"
)
# 'the United States Department of Justice, Civil Rights Division ("the Department")'
_JUSTICE_LABEL = re.compile(
    r"\b(Department\s+of\s+Justice)\b[^()\"\u201c.;]{0,120}\(\s*[\"\u201c]?(?:the\s+)?(Department)[\"\u201d]?\s*\)"
)


def add_common_names(text: str, drafts: list[Draft]) -> None:
    """Let "the Borough" stand for "the Borough of Alder" when it can mean nobody else."""
    for draft in drafts:
        if draft.name and is_body(draft.name) and not has_form(draft.name):
            _add_body_label(text, draft)
    wanted: dict[str, list[Draft]] = {}
    for draft in drafts:
        name = draft.name or ""
        for match in (_OF_A_PLACE.search(name), _OF_A_KIND.search(name)):
            if match and len(name.split()) > 1:
                wanted.setdefault(clean(match["what"]).title().replace(" Of ", " of "), []).append(
                    draft
                )
                break
    taken = {a.text.lower() for d in drafts for a in d.aliases}
    for word, owners in wanted.items():
        if len(owners) != 1 or word.lower() in taken:
            continue
        if re.search(
            rf"[\"\u201c](?:[Tt]he\s+)?{word}[\"\u201d]\s*,?\s+(?:means|shall\s+mean)", text
        ):
            continue
        uses = list(
            re.finditer(
                rf"\b[Tt]he\s+({word})(?!\s+(?:of|for)\b)(?!\s+[A-Z])(?!\w)", text[owners[0].end :]
            )
        )
        if len(uses) >= 3:
            at = owners[0].end + uses[0].start(1)
            owners[0].aliases.append(Alias(word, at, at + len(word), is_role(word)))
    # In a settlement the Department of Justice speaks for the United States.
    states = [d for d in drafts if re.match(r"(?i)(?:the\s+)?united\s+states\b", d.name or "")]
    if len(states) == 1 and "justice" not in (states[0].name or "").lower():
        if any("justice" in (d.name or "").lower() for d in drafts):
            return
        label = _JUSTICE_LABEL.search(text)
        acts = _JUSTICE_ACTS.search(text) or label
        if acts:
            states[0].aliases.append(Alias(clean(acts[1]), *acts.span(1), False))
        if label and all(a.text != "Department" for d in drafts for a in d.aliases):
            states[0].aliases.append(Alias("Department", *label.span(2), True))
