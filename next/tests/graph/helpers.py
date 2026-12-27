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


# Frozen dataclass state is positional. Spell out the historical order so a
# new field at the end cannot change which version the reader is testing.
_QUERY_FIELDS = [
    "party",
    "kinds",
    "within",
    "ahead",
    "topic",
    "clause",
    "caps",
    "consequences",
    "minimum_topic",
    "action_verb",
    "passages",
    "strict_within",
    "ambiguous_party",
    "payee",
    "payee_on_duty",
    "calendar_problem",
    "due_by",
    "remedy_for",
    "event_problem",
    "condition",
    "failed_verb",
    "receipt",
    "show_remedies",
    "refusal",
]


def query_before(query, first_missing):
    return [getattr(query, key) for key in _QUERY_FIELDS[: _QUERY_FIELDS.index(first_missing)]]
