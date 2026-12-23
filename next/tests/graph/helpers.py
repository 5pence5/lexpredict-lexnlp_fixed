# SPDX-License-Identifier: MIT
"""Build facts from quotes, so that no test types an offset."""

from pathlib import Path

from lexnext.graph import Clause, Facts, Norm, Party

GOLD = Path(__file__).parent / "gold"


def load(name):
    return Facts.from_json((GOLD / f"{name}.facts.json").read_text(encoding="utf-8"))


def at(text, quote, after=0):
    start = text.index(quote, after)
    return (start, start + len(quote))


def norm(text, norm_id, quote, *, kind="obligation", bearer=None, **places):
    start, end = at(text, quote)
    inside = {
        key: tuple(at(text, q, start) for q in quotes)
        for key, quotes in places.items()
        if key != "action"
    }
    action = at(text, places["action"], start) if "action" in places else None
    who = at(text, bearer, start) if bearer else None
    return Norm(id=norm_id, start=start, end=end, kind=kind, bearer=who, action=action, **inside)


def party(text, party_id, name, *aliases):
    start, end = at(text, name)
    return Party(id=party_id, start=start, end=end, name=name, aliases=aliases)


def clause(text, label, quote, parent=None):
    start, end = at(text, quote)
    return Clause(id=f"c{label}", start=start, end=end, label=label, parent=parent)
