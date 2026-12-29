# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - quotes and dashes as contracts print them

"""Turning a contract into party records."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Final

from .actors import acting_parties
from .bodies import add_common_names, add_defined_names, defined_parties, listed_bodies, read_bodies
from .crown import bind_states, promise_parties
from .forms import role_parties
from .introduction import (
    Draft,
    add_shared_labels,
    clean,
    read_introduction,
    settle_labels,
    share_with_pair,
    unnamed_label,
)
from .layouts import (
    called_pairs,
    foreign_pair,
    granted,
    joining_parties,
    label_lines,
    loose_opening,
    numbered_items,
    state_lists,
)
from .legal_forms import name_key, same_name, strip_form
from .mentions import find_mentions, find_references, short_names, used_short_names
from .names import has_form
from .notices import notice_addresses
from .openings import first_company, read_openings
from .picker import pick
from .places import place_code
from .records import Party, PartyResult
from .roles import infer_capacities, only_role, role_capacity
from .signatures import accepted_pair, parties_from_signatures, read_signatures
from .signing import signing_parties
from .template import template_parties
from .tidy import tidy

_TITLE_WORDS: Final = tuple(
    (re.compile(rf"\b(?:{words})\b"), re.compile(rf"[^\n.]{{0,90}}\b(?:{words})\b"))
    for words in ("AGREEMENT|CONTRACT|DEED|LEASE|AMENDMENT", "Agreement|Contract")
)


def contract_title(text: str) -> str:
    """Return the words around the first "Agreement" near the top, as the title."""
    head = text[:3000]
    for word, title in _TITLE_WORDS:
        if first := word.search(head):
            at = first.start()
            # No match begins further back: the line, the sentence or the 90 characters end here.
            begin = max(at - 90, head.rfind("\n", 0, at) + 1, head.rfind(".", 0, at) + 1, 0)
            if match := title.search(head, begin):
                return clean(match[0])
    return ""


def _role(draft: Draft) -> str | None:
    roles = [a.text for a in draft.aliases if a.is_role]
    if not roles:
        return None
    return next((r for r in roles if role_capacity(r)), roles[0])


def _alike(a: str, b: str) -> bool:
    return same_name(a, b) or SequenceMatcher(None, name_key(a)[0], name_key(b)[0]).ratio() > 0.9


def _merge(drafts: list[Draft]) -> list[Draft]:
    """Join records of the same party that the opening names twice."""
    out: list[Draft] = []
    for draft in drafts:
        same = next(
            (d for d in out if draft.name and d.name and same_name(d.name, draft.name)), None
        )
        if same is not None and same.name != draft.name and same.aliases and draft.aliases:
            apart = {a.text for a in same.aliases}.isdisjoint(a.text for a in draft.aliases)
            if apart and has_form(same.name or "") != has_form(draft.name or ""):
                same = None  # "Harbor AB (the Provider)" and "Harbor (the Client)"
        if same is None:
            out.append(draft)
            continue
        same.aliases += [a for a in draft.aliases if a.text not in {x.text for x in same.aliases}]
        for name in ("entity_type", "jurisdiction", "address", "registration_number"):
            if getattr(same, name) is None:
                setattr(same, name, getattr(draft, name))
    # A heading above the opening can print all the names in one line, or only a short name.
    cores = [name_key(d.name)[0] if d.name else "" for d in out]
    labels = {a.text for d in out for a in d.aliases}
    return [
        d
        for d, core in zip(out, cores, strict=True)
        if d.aliases
        or not core
        or (d.name not in labels and sum(c != core and len(c) > 3 and c in core for c in cores) < 2)
    ]


def _add_unnamed(text: str, drafts: list[Draft]) -> None:
    """Add parties that the opening leaves to the signature pages."""
    label = unnamed_label(text)
    if label is None:
        return
    known = [d.name for d in drafts if d.name]
    for draft in parties_from_signatures(text):
        if (
            draft.name
            and not only_role(draft.name)
            and not any(same_name(draft.name, k) for k in known)
        ):
            draft.aliases.append(label)
            drafts.append(draft)
    unlabelled = [d for d in drafts if d.name and not d.aliases and d.source == "signature"]
    if len(drafts) == len(known) and len(unlabelled) == 1:
        unlabelled[0].aliases.append(label)  # "the signatory below (“Seller”)" is the one who signs
    elif len(drafts) == len(known):
        drafts.append(Draft(None, label.start, label.end, aliases=[label], kind="other"))


# Quotes and dashes that old web pages leave as control characters, and invisible spaces.
# One character for one character, so that positions stay true.
_PRINT = {
    0x82: "‚",
    0x84: "„",
    0x91: "‘",
    0x92: "’",
    0x93: "“",
    0x94: "”",
    0x96: "–",
    0x97: "—",
    0x200B: " ",
    0xFEFF: " ",
}


_MINISTER = re.compile(r"(?i)(?:the\s+)?secretary\s+of\s+state$")
# A class whose members an appendix names.
_TRADE_UNIONS = re.compile(r"(?i)(?:the\s+)?(?:trade\s+)?(?:unions|employers|lenders|parties)$")
# News, which names companies but binds nobody.
_NO_CONTRACT = re.compile(
    r"(?i)\bfor\s+immediate\s+release\b|(?:^|\n)\s*(?:press|news)\s+release\b"
)
# A blank line after every printed line, where a sentence goes on.
_WRAP = re.compile(r"(?<=[^\n]{45})(?<![.:; \t])[ \t]*\n(?:[ \t]*\n)+(?=[ \t]*[A-Za-z(\"“])")


def _with_bodies(text: str, drafts: list[Draft]) -> list[Draft]:
    """Add the public bodies of a plain list, and names left to an appendix."""
    bodies = read_bodies(text)
    if len(drafts) < 2 <= len(bodies):
        drafts = tidy(text, bodies)
    elif len(bodies) > 2:
        # The heading "among the X, the Y and the Z" can hold one that the opening hides.
        new = [
            b
            for b in bodies
            if b.name
            and not (has_form(b.name) or only_role(b.name))
            and not any(
                d.name and (_alike(d.name, b.name) or d.name.lower().startswith(b.name.lower()))
                for d in drafts
            )
        ]
        if len(new) == 1:
            drafts = sorted([*drafts, *new], key=lambda d: d.start)
    if listed := listed_bodies(text, drafts):
        drafts = [d for d in drafts if not _TRADE_UNIONS.match(d.name or "")] + listed
    return drafts


def _without_bare_roles(drafts: list[Draft]) -> list[Draft]:
    """Drop a reading that has only roles for names: "by and between Bank and Borrower"."""
    bare = all(
        d.name and (only_role(d.name) or _MINISTER.match(d.name)) and not has_form(d.name)
        for d in drafts
    )
    return [] if bare else drafts


def _find_drafts(text: str) -> list[Draft]:
    """Try each reading in turn, the surest first, until two parties are known."""
    if form := template_parties(text):
        return form
    drafts = tidy(text, bind_states(text, _merge(read_introduction(text))))
    drafts = _without_bare_roles(drafts)
    drafts = _with_bodies(text, drafts)
    for layout in (
        label_lines,
        numbered_items,
        called_pairs,
        foreign_pair,
        state_lists,
        granted,
    ):
        if len(drafts) >= 2 and any(d.name for d in drafts):
            break
        found = tidy(text, layout(text))
        if len(found) >= 2 and len(found) >= len(drafts):
            drafts = found
    if len(drafts) < 2:
        # Of two readings, keep the one that finds more, and add what only the other has.
        others = read_openings(text)
        if not any(d.name for d in drafts):
            drafts = others or drafts or first_company(text)
        else:
            for other in others:
                if other.name and not any(d.name and _alike(d.name, other.name) for d in drafts):
                    drafts.append(other)
    drafts = tidy(text, drafts)
    drafts = _without_bare_roles(drafts)
    add_shared_labels(text, drafts)
    if len(drafts) < 2:
        drafts = promise_parties(text, drafts)
    if pair := accepted_pair(text, drafts):
        return pair
    if len(drafts) < 2:
        signed = parties_from_signatures(text)
        known = [strip_form(d.name).lower() for d in drafts if d.name]
        drafts += [
            d
            for d in signed
            if d.name
            and not any(
                SequenceMatcher(None, strip_form(d.name).lower(), k).ratio() > 0.9 for k in known
            )
        ]
        drafts = tidy(text, drafts)
    if len(drafts) < 2:
        named = defined_parties(text, drafts)
        drafts = named if len(named) >= 2 else drafts
    if len(drafts) < 2:
        drafts += role_parties(text, drafts)
    if len(drafts) < 2:
        loose = _without_bare_roles(tidy(text, loose_opening(text)))
        drafts = loose if len(loose) >= 2 and any(d.name for d in loose) else drafts
    if len(drafts) < 2:
        drafts = sorted([*drafts, *acting_parties(text, drafts)], key=lambda d: d.start)
    return drafts


def extract_parties(text: str, *, title: str | None = None, picker: bool = True) -> PartyResult:
    """Return one record for each party to the contract in ``text``.

    ``title`` is the contract's title when it is known from elsewhere. It only
    helps to work out what each party does when the contract gives no role.

    Rules read the contract first. Where they find fewer than two parties with a company
    name, a small learned picker reads it again. See :mod:`.picker`. Set ``picker`` to
    ``False`` for the rules alone.
    """
    text = prepare(text)
    drafts = find_drafts(text)
    if picker and not not_a_contract(text):
        drafts = pick(text, drafts)
    return complete(text, drafts, title=title)


def prepare(text: str) -> str:
    """Return the text as the rules read it. Every character keeps its place."""
    return _WRAP.sub(
        lambda m: m[0].replace("\n", " ", m[0].count("\n") - 1), text.translate(_PRINT)
    )


def not_a_contract(text: str) -> bool:
    """Tell whether the text says that it is news."""
    return _NO_CONTRACT.search(text, 0, 700) is not None


def find_drafts(text: str) -> list[Draft]:
    """Find the parties with rules alone, in a text that :func:`prepare` returned."""
    if not_a_contract(text):
        return []
    drafts = tidy(text, _find_drafts(text))
    share_with_pair(text, drafts)
    if not drafts:
        return []
    drafts = _signers_of(text, drafts)
    drafts = tidy(text, [*drafts, *joining_parties(text, drafts)])
    _add_unnamed(text, drafts)
    if all(d.name is None and _binds_nobody(text, d) for d in drafts):
        return []
    return [d for d in drafts if not _repeats(text, d, drafts)]


def _signers_of(text: str, drafts: list[Draft]) -> list[Draft]:
    """Add the companies that sign, in place of a side such as "the lenders party hereto"."""
    named = [d for d in drafts if d.source != "described"]
    signed = signing_parties(text, named)
    if signed and len(named) < len(drafts):
        return tidy(text, [*named, *signed])
    for draft in drafts:
        if draft.source == "described":
            draft.source = "introduction"
    return tidy(text, [*drafts, *signed])


# "BY-LAW ON DOGS. The Owner shall keep the dog on a lead."
_RULES_FOR_ALL = re.compile(
    r"(?i)\b(?:by-?laws?|guidance|guidelines|staff\s+(?:code|handbook)|code\s+of\s+(?:conduct|practice|ethics))\b(?![^\n]{0,40}\bagreement\b)"
)


def _binds_nobody(text: str, draft: Draft) -> bool:
    """Tell whether a lone role is anyone a rule speaks to, or either side in turn."""
    if draft.source != "form":
        return False
    if _RULES_FOR_ALL.search(text, 0, min(len(text), 120)):
        return True
    return any(
        re.search(
            rf"(?i)\b(?:a|the|each|any|either)\s+party\s+(?:that|which|who|giving|getting|receiving|disclosing|\()[^.;]{{0,120}}[\"“](?:the\s+)?{re.escape(a.text)}[\"”]",
            text,
        )
        for a in draft.aliases
    )


def _repeats(text: str, draft: Draft, drafts: list[Draft]) -> bool:
    """Tell whether a name is another party's, with the line above it in a signature block."""
    printed = text[draft.start : draft.end]
    if draft.aliases or "\n" not in printed:
        return False
    last = clean(printed.rsplit("\n", 1)[1])
    return has_form(last) and any(d is not draft and d.name == last for d in drafts)


def complete(text: str, drafts: list[Draft], *, title: str | None = None) -> PartyResult:
    """Turn a list of parties into full records, with every mention of them."""
    if not drafts:
        return PartyResult(())
    settle_labels(text, drafts)
    add_defined_names(text, drafts)
    add_common_names(text, drafts)
    ids = [f"party-{i + 1}" for i in range(len(drafts))]
    taken = {a.text.lower() for d in drafts for a in d.aliases}
    shorts = [short_names(text, d, taken) for d in drafts]
    # A short form that fits two parties ("Apollo") identifies neither.
    counts: dict[str, int] = {}
    for group in shorts:
        for alias in group:
            counts[alias.text.lower()] = counts.get(alias.text.lower(), 0) + 1
    shorts = [[a for a in group if counts[a.text.lower()] == 1] for group in shorts]
    mentions = find_mentions(text, drafts, ids, shorts)
    shorts = used_short_names(text, ids, shorts, mentions)
    defined = {a.text for d in drafts for a in d.aliases}
    references = find_references(text, mentions, ids, defined)
    signatories = read_signatures(text, drafts)
    addresses = notice_addresses(text, drafts, shorts)
    roles = [_role(d) for d in drafts]
    single = [(m.start, m.end, m.party_ids[0]) for m in mentions if len(m.party_ids) == 1]
    capacities = infer_capacities(
        text,
        contract_title(text) if title is None else title,
        single,
        {i: role_capacity(r) if r else None for i, r in zip(ids, roles, strict=True)},
    )
    parties = []
    for i, (draft, party) in enumerate(zip(drafts, ids, strict=True)):
        capacity, source = capacities.get(party, (None, None))
        people = tuple(signatories.get(i, ()))
        parties.append(
            Party(
                id=party,
                name=draft.name,
                start=draft.start,
                end=draft.end,
                kind=draft.kind,
                aliases=tuple(draft.aliases) + tuple(shorts[i]),
                role=roles[i],
                capacity=capacity,
                capacity_source=source,  # type: ignore[arg-type]
                entity_type=draft.entity_type,
                jurisdiction=draft.jurisdiction,
                jurisdiction_code=place_code(draft.jurisdiction.text)
                if draft.jurisdiction
                else None,
                address=draft.address or addresses.get(i),
                registration_number=draft.registration_number,
                former_names=tuple(draft.former_names),
                signatories=people,
                in_introduction=draft.source == "introduction",
                score=_party_score(draft, bool(people)),
                rules_agree=draft.rules_agree,
            )
        )
    return PartyResult(tuple(parties), tuple(mentions), tuple(references))


def _party_score(draft: Draft, signed: bool) -> float:
    score = 0.35 + 0.07 * min(draft.score, 6) + 0.1 * bool(draft.aliases) + 0.1 * signed
    return round(min(0.99, score), 2)
