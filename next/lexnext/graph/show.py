# SPDX-License-Identifier: MIT
"""Write an answer or a graph out for people."""

from __future__ import annotations

import re
from collections.abc import Iterable

from lexnext.markdown import plain

from .look import glimpse
from .model import ContractGraph
from .query import BY_ITS_WORDS, Answer, Match, Quote

_VERB = {
    "obligation": "must",
    "prohibition": "must not",
    "permission": "may",
    "right": "has the right",
    "exemption": "is not bound or liable",
}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _where(quote: Quote) -> str:
    if quote.clause:
        return f"clause {plain(quote.clause)}"
    return f"{quote.span.start}:{quote.span.end}"


def _cite(quote: Quote) -> str:
    return f'"{plain(quote.text)}" ({_where(quote)})'


_SHOWN = 3
# "The Trade Body must publish": the sentence says who, although it is no party.
_NAMED = re.compile(
    r"\W*((?:(?i:the|an?|each|every|any|all)\s+)(?:[A-Z][\w'\u2019-]*\s+){1,5}?)"
    r"(?:must|shall|will|may)\s+(?!be\b|not\s+be\b)"
)


def _cut(quote: Quote) -> str:
    """Return a passage that is only pointed at, cut to what matters if it is long."""
    return f'"{plain(glimpse(quote.text))}" ({_where(quote)})'


_GENERAL = {True: "After a breach of", False: "To check, may apply after a breach of"}
_READ_IT = "Read each consequence in the text before you rely on it. These links are often wrong."


def to_markdown(answer: Answer) -> str:
    """Return the answer as text, each statement followed by its words and clause."""
    lines: list[str] = []
    if not answer.matches and not answer.unnamed:
        lines.append(plain(answer.reason))
        if answer.closest:
            lines.append("The closest duties found. Check whether they answer the question:")
            for match in answer.closest:
                lines += _match(match, breach=False)
        if answer.look_at:
            lines.append("These passages use similar words. Check them:")
            lines += [f"- {_cut(q)}" for q in answer.look_at]
        return "\n".join(lines)

    def show_remedies(match: Match) -> bool:
        return answer.query.consequences or (
            answer.query.show_remedies
            and not answer.query.caps
            and match.kind in ("obligation", "prohibition")
        )

    for match in answer.matches:
        lines += _match(match, show_remedies(match))
    if answer.unnamed:
        lines.append("It is not clear who must do these. Check the text:")
        for match in answer.unnamed:
            lines += _match(match, show_remedies(match))
    everyone = (*answer.matches, *answer.unnamed)
    general: dict[tuple[Quote, str], tuple[Quote, set[str]]] = {}
    for match in everyone:
        for item in match.consequences:
            if item.scope == "agreement":
                what = "May be an excuse for" if item.rule == "excuse" else _GENERAL[item.stated]
                general.setdefault((item.quote, what), (item.quote, set()))[1].add(match.duty)
    for (_, what), (quote, duties) in sorted(general.items(), key=lambda g: g[0][1]):
        total = len(everyone)
        reach = "any of these" if len(duties) == total else f"{len(duties)} of these {total}"
        lines.append(f"- {what} {reach}: {_cite(quote)}")
    if any(c.stated for m in everyone for c in m.consequences):
        lines.append(_READ_IT)
    if answer.check:
        lines.append(
            "The contract also states these remedies, which could not be tied to one duty:"
        )
        for match in answer.check:
            lines += _match(match, breach=False)
    return "\n".join(lines)


def _match(match: Match, breach: bool) -> Iterable[str]:
    who = " and ".join(match.who) or "Not clear who"
    if not match.who and (named := _NAMED.match(match.quote.text)):
        who = f"{_flat(named[1])} (not one of the parties found)"
    verb = _VERB[match.kind]
    if match.kind == "exemption" and match.amounts:
        verb = "has limited liability"  # it is bound, up to a sum
    yield f"- **{plain(who)}** {verb}: {_cite(match.quote)}"
    if match.matched_action:
        yield f"  - Matched action: {_cite(match.matched_action)}"
    if match.price_review:
        yield f"  - Fees to check: {_cite(match.price_review)}"
    for row in match.matched_instalments:
        yield f"  - Matching instalment: {_cite(row)}"
    for title, quotes in (
        ("Time", match.deadlines),
        ("Amount", match.amounts),
        ("Only if", match.conditions),
        ("Unless", match.exceptions),
        ("Gives way to", match.gives_way_to),
        ("Related wording", match.related),
    ):
        for quote in quotes:
            yield f"  - {title}: {_cite(quote)}"
    for period in match.condition_times:
        if period.kind == "failure":
            yield f"  - Check which failure this time applies to: {_cite(period.context)}"
            continue
        where = "exception" if period.kind == "unless" else "condition"
        yield f"  - Time in {where}: {_cite(period.quote)}"
    if breach and BY_ITS_WORDS not in match.notes:
        yield from _if_not_done(match)
    for note in match.notes:
        yield f"  - Note: {plain(note)}"


def _if_not_done(match: Match) -> Iterable[str]:
    label = "If breached" if match.kind == "prohibition" else "If not done"
    general = any(c.stated and c.scope == "agreement" for c in match.consequences)
    # What follows from any breach is said once, for all duties together.
    stated = [c for c in match.consequences if c.stated and c.scope != "agreement"]
    for item in stated:
        yield f"  - {label}: {_cite(item.quote)}"
        for quote in item.amounts:
            yield f"    - Amount: {_cite(quote)}"
        for quote in item.limits:
            yield f"    - Capped by: {_cite(quote)}"
    if stated:
        return
    # What a model turned down comes last. It can be wrong too.
    doubtful = [c for c in match.consequences if c.scope != "agreement"]
    doubtful.sort(key=lambda c: (c.confirmed is False, not c.certain))
    ahead = [c.quote for c in doubtful if c.confirmed is None][:_SHOWN]
    behind = [c.quote for c in doubtful if c.confirmed is False]
    places = [*ahead, *match.look_at[:_SHOWN], *behind][: 2 * _SHOWN]
    if general:
        if places:
            yield f"  - {label}: see what follows from any breach, below. Also check:"
    else:
        yield (
            f"  - {label}: no consequence was confirmed for this duty. That does not mean there"
            " is none." + (" Check:" if places else "")
        )
    for quote in places:
        yield f"    - {_cut(quote)}"


def to_mermaid(graph: ContractGraph, kinds: Iterable[str] = ("bound", "due", "on_breach")) -> str:
    """Return a Mermaid flowchart of the chosen links."""
    edges = [e for kind in kinds for e in graph.edges(kind)]
    names: dict[str, str] = {}
    lines = ["flowchart LR"]
    for edge in edges:
        for node_id in (edge.source, edge.target):
            if node_id not in names:
                names[node_id] = f"n{len(names)}"
                label = _flat(graph.node(node_id).label)[:60]
                # Mermaid reads quotes, HTML, "`" and its own signs for characters in a label.
                label = re.sub(r'["`]', "'", label.replace("#", "#35;")).replace("<", "#60;")
                lines.append(f'  {names[node_id]}["{label}"]')
    lines += [f"  {names[e.source]} -->|{e.kind}| {names[e.target]}" for e in edges]
    return "\n".join(lines)
