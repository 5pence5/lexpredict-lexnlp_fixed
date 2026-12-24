# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - quotes and dashes as contracts print them
"""Finding the parties by who has to act, when nothing else names them.

Statutory conditions, clauses, licences and pledges often start at the first duty: "The
crofter shall pay his rent". Whoever the text gives its duties and rights to is then a
party. This is the last reading that is tried, because a longer contract also gives
duties to people who are not party to it.
"""

from __future__ import annotations

import re

from lexnext.scanning import Scanner

from .bodies import body_kind, is_body
from .forms import _body_parties, _longer_role, booked_with
from .introduction import Draft, clean
from .names import read_name
from .records import Alias
from .roles import is_role, only_role

_ACT = (
    r"(?:(?:hereby|also|further|then|only)\s+)?(?:shall|must|will|may|should|agrees?|undertakes?|warrants?|"
    r"acknowledges?|promises|accepts?|states|certifies|desires?|"
    r"(?:is|are)\s+(?:not\s+)?(?:required|responsible|liable|entitled|bound|obliged|authori[sz]ed|permitted|allowed))\b"
)
_NOUN = re.compile(
    rf"(?<![\w-])(?:(?i:the|each|a|an|any|that|if|every)\s+)?(?P<who>[A-Za-z][a-z]+(?:\s[A-Za-z][a-z]+)?)\s+{_ACT}"
)
# "crofter", "licensee", "applicant", "guarantor": a noun for whoever does something.
_AGENT = re.compile(r"(?i)[a-z]{2,}(?:er|or|ee|ant|ian|ist)$")
_THINGS = frozenset(
    "number order letter matter paper water power offer transfer register fee committee guarantee "  # noqa: SIM905
    "chapter other another either neither whether further center after over under however never "
    "ever together answer cover computer container trailer meter filter tower river winter summer "
    "quarter remainder border shelter disaster error factor sector motor floor door minor major "
    "prior color labor indicator warrant grant plant covenant restaurant instant constant tenor "
    "trustee referee employee-representative mediator arbitrator expert auditor inspector "
    "subcontractor manager supervisor director officer surveyor engineer visitor debtor "
    "lawyer solicitor doctor teacher driver successor user administrator member holder consumer "
    "producer manufacturer voucher charter folder header footer newsletter adapter user prior "
    "carrier insurer broker reader worker manner layer degree speaker monitor buffer trigger timer "
    "commissioner minister character commander partner president governor senator hereunder thereunder "
    "hereafter thereafter whichever whoever".split()
)
_ROLES_OF_THINGS = frozenset(
    "plan state county city team station network lead court person individual affiliate subsidiary "  # noqa: SIM905
    "parent shareholder stockholder representative association beneficiary receiver undersigned "
    "claimant bank fund trust participant third-party".split()
)
_LEADING = re.compile(r"^(?i:the|each|a|an|any|that|if|every|no|such|when|where|and|or)\s+")
_LABEL = re.compile(
    r"\((?:hereinafter\s+)?(?:the\s+)?[“\"‘'](?:the\s+)?(?P<a>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)[”\"’']\)"
    r"|\bhere(?:in)?after\s+(?:called|referred\s+to\s+as)\s+(?:the\s+)?[“\"]?(?P<b>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)"
    r"|(?:_{3,}|\]|\.{4,}|…)\s*,?\s+as\s+(?P<c>[A-Za-z]{5,14})\b"
    r"|\b[Yy]ou,\s+the\s+(?P<d>[a-z]{4,14}),"
    r"|\b(?:[Yy]ou|[Ww]e),\s+as\s+(?:the\s+)?(?P<f>[A-Z][a-z]{3,14}),"
    r"|[“\"‘'][Yy]ou[”\"’'][^.;]{0,60}?\bmeans?\s+(?:the\s+)?(?P<e>[a-z]{4,14})\b"
)
# A label after a blank, or after "you", belongs to a party that has no name yet.
_NAMELESS = re.compile(
    r"(?:\b[Yy]ou|\]|_{3,}|\.{3,}|…\.?)[\s,]*(?:[A-Z][a-z]+|\([^()\n]{3,40}\))?[\s,]*$"
)
_YOU_AS = Scanner(r"\b[Yy]ou,\s+(?:as|the)\s+(?:the\s+)?([A-Za-z]{4,14}),")
_WE_AS = Scanner(r"\b([Ww]e),\s+as\s+(?:the\s+)?([A-Za-z]{4,14}),")
_NOT_LABELS = frozenset("order letter register offer transfer number paper matter".split())  # noqa: SIM905
_STATES = re.compile(
    r"\b(?P<name>(?:United\s+States|UNITED\s+STATES)(?:\s+(?:of\s+America|OF\s+AMERICA))?)(?!\s+[A-Z])(?:,)?\s+"
    r"(?:will|shall|may|must|is|becomes|sells|agrees|determines|acting|in\s+the\s+sum)\b"
)
_CONTRACTING = Scanner(rf"\bContracting\s+Officer\s+{_ACT}")
_WE_MEANS = re.compile(
    r"(?:[“\"‘'][Ww]e[”\"’']|\bWe\b)[^.;:]{0,40}?\bmeans?\s+(?i:the\s+)?(?=[A-Z])|\b(?:signed\s+)?(?:for\s+and\s+)?on\s+behalf\s+of\s+(?i:the\s+)?(?=[A-Z])"
)
_OFFICE_HOLDER = re.compile(
    r"(?i)(?:the\s+)?(?:lord|minister|secretary|commissioners?|registrar)\b"
)
_SELF = re.compile(
    r"\bI\s+(?:(?:hereby|further|also)\s+)?(?:will|shall|must|agree|understand|acknowledge|certify|promise|undertake)\b"
)
_SELF_ROLE = re.compile(
    r"(?i)\b(?!student\s+loan)(employee|volunteer|student|trainee|fellow|scholar|participant|applicant|intern|"
    r"borrower|recipient|researcher|user|contractor|resident|member)s?\b"
)
_AGENCY = re.compile(r"\[\s*(?i:(?P<who>agency|department|company|employer|organi[sz]ation))\s*\]")
_WE = re.compile(r"\b[Ww]e\s+(?:grant|will|shall|may|agree|have|need|reserve|are)\b")
_READER = re.compile(
    r"\b[Yy]ou\s+(?:(?:hereby|also)\s+)?(?:shall|must|will|may|agree|undertake|are\s+(?:required|responsible|"
    r"free|authori[sz]ed|not))\b"
)


def _alias(match: re.Match[str], group: str | int, *, role: bool = True) -> Alias:
    return Alias(match[group], *match.span(group), role)


def _side(alias: Alias, *more: Alias) -> Draft:
    return Draft(None, alias.start, alias.end, aliases=[alias, *more], kind="other", source="form")


def _spellings(text: str, key: str) -> list[Alias]:
    """Return "Crofter" and "crofter", each at its first place."""
    seen: dict[str, Alias] = {}
    pattern = r"\s+".join(map(re.escape, key.split()))
    for match in re.finditer(rf"(?i)(?<![\w-]){pattern}(?![\w-])", text):
        shown = clean(match[0])
        if shown not in seen:
            seen[shown] = Alias(shown, *match.span(), True)
    order = sorted(seen.values(), key=lambda a: (a.text.isupper(), a.start))
    return order[:3]


def _acting(text: str) -> dict[str, int]:
    """Count the duties and rights that the text gives to each kind of actor."""
    counts: dict[str, int] = {}
    for match in _NOUN.finditer(text):
        who = _LEADING.sub("", match["who"]).lower()
        if who.startswith(("future ", "new ", "returning ", "prospective ")):
            continue
        words = who.split()
        last = words[-1]
        if last == "states":
            continue
        last = last if last.endswith("ss") else last.removesuffix("s")
        who = " ".join([*words[:-1], last])
        if last in _THINGS or last in _ROLES_OF_THINGS:
            continue
        if not (is_role(last) or _AGENT.fullmatch(last)):
            continue
        # "local contractor" is the contractor, unless both words are capitals.
        key = who if len(words) == 2 and match["who"].istitle() and is_role(who) else last
        counts[key] = counts.get(key, 0) + 1
    return counts


# "Terms and conditions of hire (Alder Town Council)"
_IN_TITLE = re.compile(r"\(\s*(?i:the\s+)?(?=[A-Z])")
_INITIALS = re.compile(r"\b[A-Z]{3,5}\b")


def _titled(text: str) -> Draft | None:
    """Find the body that the title of the terms names, in full or by its initials."""
    lines = [m for m in re.finditer(r"[^\n]*\S[^\n]*", text[:400]) if len(m[0]) < 200][:1]
    if not lines or not re.search(
        r"(?i)\b(?:terms|conditions|rules|polic(?:y|ies))\b", lines[0][0]
    ):
        return None
    first = lines[0]
    if (opened := _IN_TITLE.search(text, *first.span())) and (
        span := read_name(text, opened.end(), first.end())
    ):
        name = clean(text[slice(*span)])
        if is_body(name) and not only_role(name) and len(name.split()) > 1:
            return Draft(name, *span, kind=body_kind(name), source="form")
    for short in _INITIALS.finditer(text, *first.span()):
        if not first[0].isupper() and len(re.findall(rf"\b{short[0]}\b", text)) >= 3:
            return Draft(short[0], *short.span(), kind="other", source="form")
    return None


def _writer(text: str) -> Draft | None:
    """Find the body that says "we": the one that the text names most."""
    if host := booked_with(text):
        return host
    for match in _WE_MEANS.finditer(text):
        span = read_name(text, match.end(), min(len(text), match.end() + 160))
        name = clean(text[slice(*span)]) if span else ""
        if span and (is_body(name) or _OFFICE_HOLDER.match(name)) and not only_role(name):
            return Draft(name, *span, kind="government", source="form")
    counts: dict[str, tuple[int, tuple[int, int]]] = {}
    for match in re.finditer(r"\b[Tt]he\s+(?=[A-Z])|(?m:^)(?=[A-Z])", text[:40000]):
        span = read_name(text, match.end(), min(len(text), match.end() + 120))
        name = clean(text[slice(*span)]) if span else ""
        if span and len(name.split()) > 1 and is_body(name) and not only_role(name):
            counts[name] = (counts.get(name, (0, span))[0] + 1, counts.get(name, (0, span))[1])
    if not counts:
        return _titled(text)
    name, (count, span) = max(counts.items(), key=lambda kv: kv[1][0])
    # A body that the text only mentions later on is not the writer.
    acts = re.search(
        rf"\b{re.escape(name)}\s+(?:will|may|shall|licen[cs]es|grants|pays|offers)\b", text
    )
    near = span[0] < 2500 or count >= 4 or acts
    return Draft(name, *span, kind=body_kind(name), source="form") if count >= 2 and near else None


# A share or pension plan binds its company and gives duties to whole classes of people.
_PLAN = re.compile(r"\b(?:PLAN|Plan|PROGRAM|Program)\b(?!\s+(?:of\s+)?(?i:merger|no))")
_VAGUE = frozenset("agent owner corporation company authority firm department institution".split())  # noqa: SIM905
_PAIRS = (
    ("landlord", "tenant", "crofter", "lessee", "leaseholder", "occupier"),
    ("lender", "borrower", "guarantor", "debtor", "creditor"),
    ("employer", "employee"),
    ("licensor", "licensee"),
    ("seller", "buyer", "purchaser"),
    ("supplier", "customer"),
    ("grantor", "grantee"),
    ("principal", "surety", "agent"),
)


def _counterpart(text: str, found: Draft) -> list[Draft]:
    """Return the landlord of a tenant who has all the duties."""
    own = {a.text.lower() for a in found.aliases}
    for pair in _PAIRS:
        if own & set(pair):
            uses = {
                w: len(re.findall(rf"\b(?i:the)\s+(?i:{w})\b", text)) for w in pair if w not in own
            }
            best = max(uses, key=lambda w: uses[w])
            if uses[best] >= 4:
                return [_side(*_spellings(text, best))]
    return []


def _open_labels(text: str, counts: dict[str, int], *, unsure: bool) -> dict[str, Alias]:
    """Return the labels of parties whose names are blanks, or who are only "you"."""
    labels: dict[str, Alias] = {}
    for match in _LABEL.finditer(text, 0, min(len(text), 6000)):
        group = match.lastgroup or "a"
        key = match[group].lower()
        nameless = group not in "ab" or _NAMELESS.search(
            text[max(0, match.start() - 60) : match.start()]
        )
        if unsure and not nameless:
            continue
        last = key.rsplit(" ", 1)[-1]
        if (
            key not in labels
            and last not in _NOT_LABELS
            and (is_role(key) or _AGENT.fullmatch(last))
            and (nameless or key in counts)
        ):
            labels[key] = _alias(match, group)
    return labels


def _public_side(text: str) -> list[Draft]:
    """Return the public body, or the Government behind a contracting officer."""
    out: list[Draft] = []
    if states := _STATES.search(text):
        out.append(
            Draft(clean(states["name"]), *states.span("name"), kind="government", source="form")
        )
    if not out:
        out += _body_parties(text)[:3]
    officer = _CONTRACTING.search(text)
    if officer and not out:
        label = Alias("Contracting Officer", officer.start(), officer.start() + 19, True)
        side = _side(label)
        if government := re.search(r"\b[Tt]he\s+(Government)\b", text):
            side.aliases.append(_alias(government, 1))
        out.append(side)
    return out


def acting_parties(text: str, drafts: list[Draft]) -> list[Draft]:  # noqa: PLR0915 - one reading
    """Return the parties that act but are not in ``drafts``, which holds one or none."""
    # A party that is named but has no label may be any of the actors.
    unsure = any(d.name and not d.aliases for d in drafts)
    known = {a.text.lower() for d in drafts for a in d.aliases}
    plan = _PLAN.search(text, 0, 600)
    counts = {} if unsure or plan else _acting(text)
    if any(d.name for d in drafts):  # only a role written as a name is a second side
        counts = {
            k: n
            for k, n in counts.items()
            if k not in _VAGUE and re.search(rf"\b{k.title()}\s+{_ACT}", text)
        }
    labels = _open_labels(text, counts, unsure=unsure)
    out = [] if drafts else _public_side(text)
    officer = _CONTRACTING.search(text)
    top = max(counts.values(), default=0)
    spoken_for = {m[m.lastindex or 1].lower() for p in (_WE_AS, _YOU_AS) for m in p.finditer(text)}
    spoken_for &= labels.keys()
    for key in sorted({*counts, *labels}, key=lambda k: -counts.get(k, 0)):
        if key in known or any(k.endswith(" " + key) for k in known):
            continue
        acts = counts.get(key, 0)
        enough = acts >= 3 and acts >= top / 6
        uses = 0 if enough else len(re.findall(rf"(?i)(?<!\w){re.escape(key)}(?!\w)", text))
        partner = is_role(key) and acts >= 1 and uses >= 5 and top >= 3
        clause = key == "contractor" and officer and uses >= 3
        if not (enough or partner or clause or (key in labels and uses >= 3) or key in spoken_for):
            continue
        spellings = _spellings(text, (_longer_role(text, key) or key).lower())
        if spellings and len(out) + len(drafts) < 4:
            out.append(_side(*spellings))
    if len(out) == 1 and not drafts and top >= 3:
        out += _counterpart(text, out[0])
    if len(out) == 1 and not drafts and not out[0].name and (host := _titled(text)):
        out.append(host)
    reads = len(_READER.findall(text))
    # Short terms can address the reader without giving many duties.
    told = reads and _titled(text) and len(re.findall(r"\b[Yy]ou\b", text)) >= 6
    reader = _READER.search(text) if reads >= 3 or (told and not out) else None
    if reader:
        you = Alias("you", reader.start(), reader.start() + 3, False)
        said = _YOU_AS.search(text)
        wanted = {said[1].lower()} if said else set(labels)
        role = next(
            (d for d in out for a in d.aliases if a.text.lower() in wanted and not d.name), None
        )
        if role:
            role.aliases.append(you)
        elif len(out) + len(drafts) < 2:
            if not drafts and not out and _WE.search(text) and (writer := _writer(text)):
                we = re.search(r"\b[Ww]e\b", text)
                writer.aliases += [Alias(we[0], *we.span(), False)] if we else []
                out.append(writer)
            out.append(_side(you))
    spoken = _WE_AS.search(text)
    for draft in out if spoken else []:
        if spoken and any(a.text.lower() == spoken[2].lower() for a in draft.aliases):
            draft.aliases.append(Alias(spoken[1], *spoken.span(1), False))
            break
    if len(_SELF.findall(text)) >= 3 and len(out) < 2 and not reader:
        out += _pledge(text, out)
    return sorted(out, key=lambda d: d.start)


def _pledge(text: str, found: list[Draft]) -> list[Draft]:
    """Read "I agree to serve ... the [AGENCY]": the one who signs, and who it is owed to."""
    out: list[Draft] = []
    uses: dict[str, int] = {}
    for match in _SELF_ROLE.finditer(text):
        uses[match[1].lower()] = uses.get(match[1].lower(), 0) + 1
    taken = {a.text.lower() for d in found for a in d.aliases}
    if uses and not (taken & uses.keys()):
        key = max(uses, key=lambda k: uses[k])
        if spellings := _spellings(text, key):
            out.append(_side(*spellings))
    agencies = list(_AGENCY.finditer(text))
    if len(agencies) >= 2:
        first = agencies[0]
        out.append(_side(_alias(first, "who"), Alias(first[0], first.start(), first.end(), False)))
    return out
