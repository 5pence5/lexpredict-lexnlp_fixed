"""Decides what a wording difference means.

Rules run from the most certain to the least. A difference that no rule
explains is still reported, as ``other``, unless it only touches words that
carry no meaning.
"""

# ruff: noqa: SIM905 - word lists read better as text

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from lexnext import DurationValue, MoneyValue, NumberValue, PercentValue
from lexnext.compare.hunks import Hunk
from lexnext.compare.lexicon import (
    CONDITION_WORDS,
    DIRECTIONS,
    EFFORTS,
    EXCEPTION_WORDS,
    LAW_WORDS,
    LIABILITY_WORDS,
    NEGATIONS,
    PREAMBLE,
    PRONOUNS,
    ROLES,
    SOFTENERS,
    STANDARD_WORDS,
)
from lexnext.compare.model import Direction
from lexnext.compare.structure import Unit
from lexnext.compare.tokens import STEMMED, Token, Value, show_value, stem

_DAYS = {
    "minute": Fraction(1, 1440),
    "hour": Fraction(1, 24),
    "week": Fraction(7),
    "month": Fraction(304, 10),
    "quarter": Fraction(913, 10),
    "year": Fraction(365),
}
_AT_ONCE = frozenset({"immediately", "promptly", "forthwith", "instantly"})
_ENDLESS = frozenset({"perpetual", "perpetually", "indefinitely", "indefinite", "forever"})
_MODALS = {"shall": 2, "may": 1, "may not": 0}
_STANDARD = frozenset(stem(w) for w in STANDARD_WORDS)
_SOFT = frozenset(stem(w) for w in SOFTENERS)
_CONDITION = frozenset(stem(w) for w in CONDITION_WORDS)
_EXCEPTION = frozenset(stem(w) for w in EXCEPTION_WORDS)
_LAW = frozenset(stem(w) for w in LAW_WORDS)
_LIABILITY = frozenset(stem(w) for w in LIABILITY_WORDS)
_COMPARE = {"lesser": -1, "lower": -1, "least": 0, "greater": 1, "higher": 1}
_PARTY_SCOPE = {"either": 2, "each": 2, "neither": 2, "both": 2}
CATCH_ALL = frozenset(
    {"words.changed", "words.direction", "words.party", "scope.words", "term.replaced"}
)
"""Rules that report a difference without knowing what it means."""
_OPENERS = PREAMBLE | {stem(w) for w in PREAMBLE}
_IDLE = ({"shall"}, {"period"})
_SPOKEN = frozenset({"oral", "orally"})
_WHO = frozenset(PRONOUNS.values())
_MARKS = ("blank:", "sign:")
_FORM = frozenset({"written", "writ", "instrument", "document", "not", "and", "oral", "orally"})
_TIME = frozenset(stem(w) for w in "long period term termination during perpetual while".split())
_WIDE = frozenset(
    {"entire", "world", "worldwid", "global", "similar", "indirect", "indirectly", "non-exclusiv"}
)
_NARROW = frozenset(
    {"only", "solely", "directly", "specific", "certain", "limit", "exclusiv", "namely"}
)
_SPREAD: dict[str, Direction] = {"added": "broadened", "removed": "narrowed"}
_OFTEN = frozenset({"daily", "weekly", "monthly", "quarterly", "yearly"})
_BREADTH = _WIDE | _NARROW


@dataclass(slots=True)
class Finding:
    """The meaning of one difference, before it is tied to clauses."""

    kind: str
    direction: Direction
    substantive: bool
    rule: str
    old: Sequence[Token]
    new: Sequence[Token]
    old_value: str | None = None
    new_value: str | None = None
    note: str = ""
    about: str = ""


@dataclass(slots=True)
class Setting:
    """What the rules need to know besides the words."""

    old_unit: Unit | None
    new_unit: Unit | None
    old_text: str
    new_text: str
    parties: frozenset[str]
    template: bool = False
    shifts: frozenset[tuple[str, int]] = frozenset()
    """By how much whole runs of clause numbers changed."""


def _words(tokens: Sequence[Token]) -> set[str]:
    return {t.key for t in tokens if t.kind == "word"}


def _all_words(tokens: Sequence[Token]) -> set[str]:
    """Return single words too when a phrase was folded into one key."""
    return {stem(w) for t in tokens if t.kind == "word" for w in t.key.split()} | _words(tokens)


def _content(tokens: Sequence[Token]) -> list[Token]:
    return [t for t in tokens if not t.light]


def _parties(tokens: Sequence[Token], setting: Setting) -> list[str]:
    found = []
    for t in tokens:
        name = t.key.removeprefix("term:")
        if name in setting.parties and (t.kind == "term" or t.capital or name == "party"):
            found.append(name)
    return found


def _length(value: DurationValue) -> Fraction:
    scale = Fraction(7, 5) if value.business and value.unit == "day" else 1
    return Fraction(value.count) * _DAYS.get(value.unit, 1) * scale


def _compare(old: Value, new: Value) -> Direction:
    if isinstance(old, DurationValue) and isinstance(new, DurationValue):
        a, b = _length(old), _length(new)
        if a != b:
            return "increased" if b > a else "decreased"
    elif isinstance(old, MoneyValue) and isinstance(new, MoneyValue):
        if (old.currency == new.currency or None in {old.currency, new.currency}) and (
            old.amount != new.amount
        ):
            return "increased" if new.amount > old.amount else "decreased"
    elif isinstance(old, PercentValue) and isinstance(new, PercentValue):
        return "increased" if new.percent > old.percent else "decreased"
    elif isinstance(old, NumberValue) and isinstance(new, NumberValue):
        return "increased" if new.amount > old.amount else "decreased"
    return "changed"


_NOT_FOR = {
    "amount": re.compile(r"period|^term$|^renewal term$|^interest rate$"),
    "duration": re.compile(
        r"^(?:fee|royalty|commission|discount|insurance cover|interest rate|liability cap)$"
    ),
}


def role(tokens: Sequence[Token], text: str, unit: Unit | None) -> str:
    """Say what a value is for, from the words nearest to it in its sentence."""
    start, end = tokens[0].start, tokens[-1].end
    low = max(unit.start if unit else 0, start - 160)
    high = min(unit.end if unit else len(text), end + 110)
    before = re.split(r"[.;](?=\s)", text[low:start])[-1].lower()
    after = re.split(r"[.;](?=\s)", text[end:high])[0].lower()
    capped = tokens[0].kind != "duration"
    if (
        capped
        and re.search(r"\blimit\w*\b|\bcap\b|exceed|\bmaximum\b|up to", before)
        and re.search(r"liabilit|liable", before)
    ):
        return "liability cap"
    unfit = _NOT_FOR.get(tokens[0].kind)
    roles = [r for r in ROLES if not (unfit and unfit.search(r[0]))]
    best: tuple[int, str] | None = None
    for name, cues in roles:
        for cue in cues:
            left = [len(before) - m.end() for m in re.finditer(rf"\b{cue}\b", before)]
            right = [m.start() for m in re.finditer(rf"\b{cue}\b", after)]
            for distance in (*left, *right):
                if best is None or distance < best[0]:
                    best = (distance, name)
    if best and best[0] < 90:
        return best[1]
    if unit and unit.heading:
        heading = text[slice(*unit.heading)].lower()
        for name, cues in roles:
            if any(re.search(rf"\b{cue}\b", heading) for cue in cues):
                return name
    return ""


_LAW_NAME = re.compile(
    r"((?:[A-Z][\w'\u2019&-]*(?:\s+(?:of|and|the|for|on|in|to))?,?\s+){0,8}"
    r"(?:Act|Regulations?|Order|Rules?|Directive|Code|Measure|Statute)"
    r"(?:\s*\([A-Z][\w ]{0,30}\))?),?\s*$"
)


def _law_year(a: Token, b: Token, setting: Setting) -> Finding | None:
    """Report another edition of a law: "Data Protection Act 1998" and "2018"."""
    names = []
    for token, text in ((a, setting.old_text), (b, setting.new_text)):
        name = _LAW_NAME.search(text[max(0, token.start - 160) : token.start])
        year = text[token.start : token.end]
        if name is None or not re.fullmatch(r"(?:1[6-9]|20)\d\d", year):
            return None
        names.append(f"{' '.join(name[1].split())} {year}")
    return Finding("law", "changed", True, "law.year", [a], [b], *names)


_NAMED_BY = re.compile(
    r"(?:\b(?:No|Nos|Number|Ref|Reference|ID|Code|Box|Suite|Room|Floor|Unit|Plot|Lot|Tel|Fax|Phone"
    r"|Telephone|Facsimile|File|Certificate|Registration|Licen[cs]e|Permit|Patent|Serial|Account"
    r"|Invoice|Order|Block|Zip)\b\.?|#)[\s:]*(?:\w{0,4}[-/. ])?$",
    re.I,
)
_STREET = re.compile(
    r"\s+(?:[A-Z][\w'.]*\s+){1,3}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Drive|Way|Square|Place|Court"
    r"|Boulevard|Blvd|House|Parkway|Row|Terrace|Highway)\b"
)


def _printed(token: Token, text: str) -> str:
    return " ".join(text[token.start : token.end].split())


def _names_something(token: Token, text: str) -> bool:
    """Return whether a number is a name, such as a certificate or house number, not a quantity."""
    raw = text[token.start : token.end]
    if not raw.isdigit():
        return False
    before, after = text[max(0, token.start - 30) : token.start], text[token.end : token.end + 50]
    leading = len(raw) > 1 and raw[0] == "0"
    joined = before[-1:] in {"-", "/"} and before[-2:-1].isalnum()
    # "The number of units is 5" counts something, "Unit No. 5" does not.
    return bool(leading or joined or _NAMED_BY.search(before) or _STREET.match(after))


def _counted(shown: str, token: Token, text: str) -> str:
    """Add what is counted: "8 equal payments"."""
    after = re.match(r"\s+((?:[a-z]+\s+){0,2}?[a-z]{2,}s)\b", text[token.end : token.end + 50])
    return f"{shown} {' '.join(after[1].split())}" if after else shown


def _values(hunk: Hunk, setting: Setting) -> tuple[list[Finding], list[Token], list[Token]]:
    """Pair values of the same type and return what is left of the passage."""
    findings: list[Finding] = []
    old, new = list(hunk.before), list(hunk.after)
    codes = [[t for t in side if t.kind == "code"] for side in (old, new)]
    if [t.key for t in codes[0]] != [t.key for t in codes[1]]:
        names = [
            ", ".join(_printed(t, text) for t in side) or None
            for side, text in zip(codes, (setting.old_text, setting.new_text), strict=True)
        ]
        way: Direction = "changed" if all(names) else "added" if names[1] else "removed"
        findings.append(
            Finding(
                "identifier", way, True, "value.identifier", codes[0], codes[1], names[0], names[1]
            )
        )
    old = [t for t in old if t.kind != "code"]
    new = [t for t in new if t.kind != "code"]
    for kind in ("duration", "amount", "percent", "date", "number"):
        olds = [t for t in old if t.kind == kind]
        news = [t for t in new if t.kind == kind]
        shared = {t.key for t in olds} & {t.key for t in news}
        olds = [t for t in olds if t.key not in shared]
        news = [t for t in news if t.key not in shared]
        for a, b in zip(olds, news, strict=False):
            if a.value is None or b.value is None:
                continue
            shown = [show_value(a.value), show_value(b.value)]
            if kind == "number" and (law := _law_year(a, b, setting)):
                findings.append(law)
                old.remove(a)
                new.remove(b)
                continue
            if kind == "number" and (
                _names_something(a, setting.old_text) or _names_something(b, setting.new_text)
            ):
                texts = _printed(a, setting.old_text), _printed(b, setting.new_text)
                findings.append(
                    Finding("identifier", "changed", True, "value.identifier", [a], [b], *texts)
                )
                old.remove(a)
                new.remove(b)
                continue
            if kind == "number":
                shown = [
                    _counted(shown[0], a, setting.old_text),
                    _counted(shown[1], b, setting.new_text),
                ]
            alike = shown[0] == shown[1]
            if alike:
                # "sixty (30) days" or "30 consecutive days": the words around the value differ.
                shown = [setting.old_text[a.start : a.end], setting.new_text[b.start : b.end]]
            findings.append(
                Finding(
                    kind,
                    "changed" if alike else _compare(a.value, b.value),
                    True,
                    f"value.{kind}",
                    [a],
                    [b],
                    shown[0],
                    shown[1],
                    about=""
                    if kind == "number" and shown[0][-1:].isalpha()
                    else role([a], setting.old_text, setting.old_unit)
                    or role([b], setting.new_text, setting.new_unit),
                )
            )
            old.remove(a)
            new.remove(b)
    # "immediately" against a number of days, and "indefinitely" against a term of years.
    for side, other, flipped in ((old, new, False), (new, old, True)):
        for words, longer in ((_AT_ONCE, True), (_ENDLESS, False)):
            plain = next((t for t in side if t.key in {stem(w) for w in words} | words), None)
            timed = next((t for t in other if t.kind == "duration" and t.value), None)
            if plain and timed and timed.value:
                grew = longer != flipped
                a, b = (timed, plain) if flipped else (plain, timed)
                shown = [show_value(t.value) if t.value else t.key for t in (a, b)]
                findings.append(
                    Finding(
                        "duration",
                        "increased" if grew else "decreased",
                        True,
                        "value.speed" if longer else "value.endless",
                        [a],
                        [b],
                        *shown,
                    )
                )
                side.remove(plain)
                other.remove(timed)
    return findings, old, new


def classify(hunk: Hunk, setting: Setting) -> list[Finding]:
    """Return what a difference means. The list is empty only if nothing differs."""
    if setting.template and _is_filled(hunk):
        return [
            Finding("filled_blank", "changed", False, "template.blank", hunk.before, hunk.after)
        ]
    findings, old, new = _values(hunk, setting)
    paired, lone = _references(old, new, setting)
    findings.extend(paired)
    meanings = _wording(hunk, old, new, findings, setting)
    if lone and not any(f.substantive for f in meanings):
        meanings = [f for f in meanings if f.rule != "words.light"] + lone
    return meanings


def _wording(
    hunk: Hunk, old: list[Token], new: list[Token], findings: list[Finding], setting: Setting
) -> list[Finding]:
    """Add what the words mean to what the values and references of a passage already say."""
    refs = {id(t) for t in (*old, *new) if t.kind == "reference"}
    old = [t for t in old if id(t) not in refs]
    new = [t for t in new if id(t) not in refs]
    if len(old) == len(new) == 1 and old[0].kind != new[0].kind:
        before, after = old[0].value, new[0].value
        if before is not None and after is not None:
            return [
                *findings,
                Finding(
                    "unit",
                    "changed",
                    True,
                    "value.unit",
                    old,
                    new,
                    show_value(before),
                    show_value(after),
                ),
            ]
    a, b = _content(old), _content(new)
    # A content word on both sides did not change, only its place did.
    left, right = Counter(t.key for t in a), Counter(t.key for t in b)
    gone, came = left - right, right - left
    # "5%" and "$5" have identical letters and digits. Their signs matter
    # even in a longer rewording where the two values could not be paired.
    marked = any(k.startswith(_MARKS) for k in (*gone, *came)) or any(
        t.value is not None and (t.key in gone or t.key in came) for t in (*a, *b)
    )
    if not marked and (
        _spelled(old, setting.old_text) == _spelled(new, setting.new_text)
        or _singles(gone) == _singles(came)
    ):
        # Only capitals, spacing or word division differ.
        gone = came = Counter()
    if not gone and not came:
        if findings:
            return findings
        order = [t.key for t in a] != [t.key for t in b]
        crossed = _parties(a, setting) != _parties(b, setting)
        if order and crossed:
            return [Finding("party", "changed", True, "party.swapped", hunk.before, hunk.after)]
        if _turned(old, new):
            return [Finding("other", "changed", True, "words.direction", hunk.before, hunk.after)]
        return [Finding("wording", "changed", False, "words.light", hunk.before, hunk.after)]
    rest = _rest(old, new, gone, came, setting)
    if rest is None:
        return findings or [
            Finding("wording", "changed", False, "words.light", hunk.before, hunk.after)
        ]
    one_word = gone.total() + came.total() == 1
    if findings and rest.kind in {"other", "scope", "number"} and one_word:
        return findings
    if not rest.old and not rest.new:
        rest.old, rest.new = hunk.before, hunk.after
    return [*findings, rest]


def _spelled(tokens: Sequence[Token], text: str) -> str:
    return "".join(re.sub(r"[\W_]", "", text[t.start : t.end]).lower() for t in tokens)


def _singles(keys: Counter[str]) -> Counter[str]:
    found: Counter[str] = Counter()
    for key, count in keys.items():
        for word in key.removeprefix("term:").split():
            found[STEMMED.get(stem(word), stem(word))] += count
    return found


def _turned(old: Sequence[Token], new: Sequence[Token]) -> bool:
    """Return whether light words changed who gives, who gets or who acts."""
    a, b = {t.key for t in old}, {t.key for t in new}
    if a & _WHO != b & _WHO:
        return True
    lost, gained = (a - b) & DIRECTIONS, (b - a) & DIRECTIONS
    return bool(lost and gained) or ("by" in lost | gained and "be" in a ^ b)


def _is_filled(hunk: Hunk) -> bool:
    """Return whether a blank was filled in with no more than a name, a value or a place."""
    blanks = sum(1 for t in hunk.before if t.kind == "blank")
    if not blanks or len(_content(hunk.before)) - blanks > blanks:
        return False
    filled = _content(hunk.after)
    if len(filled) > 12 * blanks:
        return False
    return not _loaded(hunk.before, hunk.after)


def _loaded(old: Sequence[Token], new: Sequence[Token]) -> bool:
    """Return whether the new words bring a condition, a duty or a denial of their own."""
    heavy = NEGATIONS | set(_MODALS) | _CONDITION | _EXCEPTION | {"all", "nothing", "none"}
    return bool((_words(new) - _words(old)) & heavy)


def label_shift(old: str | None, new: str | None) -> tuple[str, int] | None:
    """Return the parent number and the distance between two numbers such as 8.83 and 8.78."""
    if not old or not new or old == new:
        return None
    a, b = old.rpartition("."), new.rpartition(".")
    if not (a[2].isdigit() and b[2].isdigit()) or a[0].count(".") != b[0].count("."):
        return None
    return (f"{a[0]}>{b[0]}", int(b[2]) - int(a[2]))


def _references(
    old: Sequence[Token], new: Sequence[Token], setting: Setting
) -> tuple[list[Finding], list[Finding]]:
    """Return what became of paired references, and those only one side has."""
    olds = [t for t in old if t.kind == "reference"]
    news = [t for t in new if t.kind == "reference"]
    found: list[Finding] = []
    lone: list[Finding] = []
    for a, b in zip(olds, news, strict=False):
        same = a.key == b.key or (a.refs == b.refs and "?" in a.key)
        if not same and len(a.refs) == len(b.refs) and "?" in a.key + b.key:
            # The clause was not found, but its number moved as its neighbours did.
            moves = [
                x == y or label_shift(x, y) in setting.shifts
                for x, y in zip(a.refs[1:], b.refs[1:], strict=True)
            ]
            named = [
                re.search(r"\(([A-Z][^()]{2,60})\)$", side[t.start : t.end])
                for side, t in ((setting.old_text, a), (setting.new_text, b))
            ]
            titled = named[0] and named[1] and named[0][1].lower() == named[1][1].lower()
            same = all(moves) or bool(titled)
        printed = [setting.old_text[a.start : a.end], setting.new_text[b.start : b.end]]
        if same:
            found.append(
                Finding(
                    "reference_updated", "changed", False, "reference.follows", [a], [b], *printed
                )
            )
        else:
            stale = a.refs == b.refs
            rule = "reference.stale" if stale else "reference.target"
            found.append(Finding("reference", "changed", True, rule, [a], [b], *printed))
    for a in olds[len(news) :]:
        text = setting.old_text[a.start : a.end]
        lone.append(Finding("reference", "removed", True, "reference.only", [a], [], text))
    for b in news[len(olds) :]:
        text = setting.new_text[b.start : b.end]
        lone.append(Finding("reference", "added", True, "reference.only", [], [b], None, text))
    return found, lone


def _one_sided(old: object, new: object) -> Direction:
    if old and new:
        return "changed"
    return "removed" if old else "added"


def _rest(  # noqa: PLR0915 - one ordered list of rules reads best in one place
    old: Sequence[Token],
    new: Sequence[Token],
    gone: Counter[str],
    came: Counter[str],
    setting: Setting,
) -> Finding | None:
    """Explain the words that remain once values and references are accounted for."""
    out, into = set(gone), set(came)
    words_out = _all_words([t for t in old if t.key in out])
    words_in = _all_words([t for t in new if t.key in into])
    words = words_out | words_in
    size_out, size_in = gone.total(), came.total()
    direction: Direction
    small = max(size_out, size_in) <= 4
    way = _one_sided(out, into)
    lone = old or new
    text = setting.old_text if old else setting.new_text
    ahead = text[max(0, lone[0].start - 160) : lone[0].start]
    sentence = re.split(r"[.;](?=\s)", ahead)[-1].lower()
    behind = text[lone[-1].end : lone[-1].end + 40]
    keys = {k for k in out | into if ":" not in k}
    valued = [t for t in (*old, *new) if t.value is not None and t.key in out | into]

    def make(kind: str, direction: Direction, rule: str, note: str = "") -> Finding:
        return Finding(kind, direction, True, rule, old, new, note=note)

    filled = out and into and all(k.startswith("blank:") for k in out)
    if setting.template and filled and size_in <= 12 and not _loaded(old, new):
        return Finding("filled_blank", "changed", False, "template.blank", old, new)

    # Differences that carry nothing
    marked = any(k.startswith(_MARKS) for k in out | into)
    if (
        not valued
        and not marked
        and not ({k for k in out | into if k.startswith("term:")} - {"term:party"})
    ):
        if (keys <= {"any", "all", "each"} and (way == "changed" or "all" not in keys)) or (
            way != "changed" and keys and keys <= {"and", "or"}
        ):
            return None
        if way != "changed" and keys <= _OPENERS and len(keys) >= 2:
            return None
        if (
            keys == {"two"}
            or (way != "changed" and keys in _IDLE and not _done(old, new))
            or (out and into and keys <= _FORM and _in_writing(words_out) and _in_writing(words_in))
        ):
            return None

    # Who
    was, now = _parties(old, setting), _parties(new, setting)
    named = out | into
    who = {k for k in named if k.removeprefix("term:") in setting.parties}
    pronouns = named & set(_PARTY_SCOPE)
    if small and (who or pronouns) and was != now and not (named - who - pronouns - {"not", "any"}):
        if (now and not was) or (was and not now):
            if not pronouns and len(who) == 1 and size_out + size_in == 1:
                lone = [t for t in (*old, *new) if t.key in who]
                if not _changes_actor(lone[0], old, setting):
                    return _party_detail(lone[0], old, new, way)
            return make("party", way, "party.named")
        both_was = "party" in was
        both_now = "party" in now
        if both_was != both_now:
            return make("party", "broadened" if both_now else "narrowed", "party.mutual")
        return make("party", "changed", "party.replaced")

    # How strongly
    modal_out, modal_in = out & set(_MODALS), into & set(_MODALS)
    if small and modal_out and modal_in and not (words - set(_MODALS) - {"not"}):
        a, b = min(modal_out), min(modal_in)
        stronger = (_MODALS[b] == 2) or (_MODALS[a] == 1 and _MODALS[b] == 0)
        note = {"shall": "a duty", "may": "a right or option", "may not": "a ban"}
        opposite = {_MODALS[a], _MODALS[b]} == {0, 2}
        return Finding(
            "modality",
            "changed" if opposite else "strengthened" if stronger else "weakened",
            True,
            "modality.swap",
            old,
            new,
            note[a],
            note[b],
        )
    negates = keys & NEGATIONS and keys <= NEGATIONS | {"and", "or", "but", "obligation"}
    if small and negates and not valued and not who:
        direction = "changed"
        if re.match(r"\s*(?:the\s+)?(?:obligat|oblige|requir|duty)", behind):
            direction = "strengthened" if keys & NEGATIONS & out else "weakened"
        return make("modality", direction, "modality.negation")
    if small and keys and keys <= set(_MODALS) and not valued and not who:
        return make("modality", way, "modality.word")

    # Whole sentences that only one side has
    opens = not ahead.strip() or ahead.rstrip()[-1] in ".;:"
    closes = not behind.strip() or behind.lstrip(' )"\u201d')[:1] in {".", ";", ""}
    if way != "changed" and opens and closes and size_out + size_in >= 4:
        return make(
            "obligation_added" if way == "added" else "obligation_removed", way, "duty.sentence"
        )
    if valued and way != "changed" and size_out + size_in <= 8:
        return _lone_value(valued[0], old, new, way, setting)
    if way == "changed":
        often = words_out & _OFTEN, words_in & _OFTEN
        timed = [t for t in valued if t.kind == "duration"]
        if (often[0] and (often[1] or timed)) or (often[1] and timed):
            return make("duration", "changed", "value.frequency")
        if words & {"cost", "expens"} and (who or words & {"own", "equal", "share"}):
            return make("party", "changed", "party.cost")
        if len(timed) == 1 and words & _TIME:
            shown = show_value(timed[0].value) if timed[0].value else None
            return Finding(
                "duration", "changed", True, "value.other_term", old, new,
                shown if timed[0] in old else None, shown if timed[0] in new else None,
            )  # fmt: skip

    # What an exception covers
    if small and re.search(
        r"\b(?:except|other than|excluding|save|does not apply)\b(?![^,]*,\s[^,]*$)", sentence
    ):
        return make("exception", _SPREAD.get(way, "changed"), "exception.inside")
    timed_from = re.search(
        r"(?:day|week|month|year)s?['\u2019]?\s+(?:\w+\s+){0,3}$", sentence
    ) and re.search(
        r"\b(?:after|from|of|before|following|within)\b", sentence[-60:] + " " + " ".join(keys)
    )
    if timed_from and max(size_out, size_in) <= 6:
        return make("condition", "changed", "condition.trigger")

    # How hard, how careful, how much judgement
    effort_out = [EFFORTS[k] for k in out if k in EFFORTS]
    effort_in = [EFFORTS[k] for k in into if k in EFFORTS]
    if effort_out or effort_in:
        a_rank = max(effort_out, default=4)
        b_rank = max(effort_in, default=4)
        direction = "changed"
        unranked = words_in if effort_out and not effort_in else words_out
        vague = not (effort_out and effort_in) and re.search(
            r"\b(?:effort|endeavou?r)", " ".join(unranked) + behind.lower()
        )
        if a_rank != b_rank and not vague:
            direction = "strengthened" if b_rank > a_rank else "weakened"
        return make("standard", direction, "standard.efforts")
    comparison_out = [_COMPARE[w] for w in words_out if w in _COMPARE]
    comparison_in = [_COMPARE[w] for w in words_in if w in _COMPARE]
    if small and comparison_out and comparison_in:
        up = comparison_in[0] > comparison_out[0]
        return make("amount", "increased" if up else "decreased", "amount.greater_lesser")
    standard = words & _STANDARD
    if standard and (small or words & {"unreasonably", "discretion", "knowledge"}):
        if way == "added":
            return make("standard", "weakened" if standard & _SOFT else "changed", "standard.word")
        if way == "removed":
            return make(
                "standard", "strengthened" if standard & _SOFT else "changed", "standard.word"
            )
        if not (words & _EXCEPTION and len(standard) == 1):
            return make("standard", "changed", "standard.word")

    # Under which law
    where = _near(old or new, setting, bool(old))
    placed = re.search(r"\b(?:laws? (?:of|and)|courts?|governed by|venue)\b", where)
    if (small and (placed or words & _LAW)) or words & {"arbitration", "court", "jurisdiction"}:
        return make("law", way, "law.place")

    # Except, unless, if, and lists
    verb = keys & {"shall", "may", "may not"}
    larger = max(size_out, size_in)
    if way != "changed":
        if words & _EXCEPTION:
            return make("exception", way, "exception.words")
        if verb and larger >= 3 and not words & {"if", "unless", "provid"}:
            return make(
                "obligation_added" if way == "added" else "obligation_removed", way, "duty.whole"
            )
        first = next(iter(_words(list(old or new)[:3]) & _CONDITION), None)
        if first or words & {"if", "provid", "subject", "consent", "approval", "condition"}:
            return make("condition", way, "condition.words")
    else:
        if (words_out & _EXCEPTION) != (words_in & _EXCEPTION):
            direction = "added" if words_in & _EXCEPTION else "removed"
            return make("exception", direction, "exception.words")
        cues_out, cues_in = words_out & _CONDITION, words_in & _CONDITION
        if cues_out != cues_in and (cues_out or cues_in):
            return make("condition", "changed", "condition.words")
    if words and words <= {"and", "or"} and not who and not valued:
        return make("scope", "changed", "scope.and_or")
    unit = setting.new_unit or setting.old_unit
    if unit and unit.defines:
        return make("definition", _SPREAD.get(way, "changed"), "definition.words")
    if words & _LIABILITY and small:
        return make("scope", way, "scope.liability")
    if way == "changed" and words & _BREADTH:
        direction = "changed"
        if bool(words_out & _WIDE) != bool(words_in & _WIDE):
            direction = "narrowed" if words_out & _WIDE else "broadened"
        elif bool(words_out & _NARROW) != bool(words_in & _NARROW):
            direction = "broadened" if words_out & _NARROW else "narrowed"
        return make("scope", direction, "scope.breadth")
    before = {id(t) for t in old}
    if valued and len({id(t) in before for t in valued}) == 1:
        told: Direction = "removed" if id(valued[0]) in before else "added"
        return _lone_value(valued[0], old, new, told, setting)
    if way != "changed":
        return make("scope", "broadened" if way == "added" else "narrowed", "scope.words")
    if who and small:
        return make("party", "changed", "party.phrase")
    return make("other", "changed", "words.changed")


def _done(old: Sequence[Token], new: Sequence[Token]) -> bool:
    """Return whether "will issue" became "has issued", or the other way round."""
    past = {"has", "have", "had", "did"}
    return bool({t.key for t in old} & past) != bool({t.key for t in new} & past)


def _in_writing(words: set[str]) -> bool:
    """Return whether "written" or "not oral" is what the words ask for."""
    return bool(words & _SPOKEN) == ("not" in words)


def _party_detail(
    token: Token, old: Sequence[Token], new: Sequence[Token], way: Direction
) -> Finding | None:
    """Report a party that came or went, unless "its" or "their" stands in for the name."""
    other = new if token in old else old
    if {t.key for t in other} & {"its", "their", "it", "they"} and not any(
        t.key == "own" for t in other
    ):
        return None
    return Finding("party", way, True, "words.party", old, new)


def _lone_value(
    token: Token, old: Sequence[Token], new: Sequence[Token], way: Direction, setting: Setting
) -> Finding:
    shown = show_value(token.value) if token.value is not None else None
    before = token in old
    text = setting.old_text if before else setting.new_text
    unit = setting.old_unit if before else setting.new_unit
    return Finding(
        token.kind,
        way,
        True,
        "value.one_sided",
        old,
        new,
        shown if before else None,
        None if before else shown,
        about=role([token], text, unit),
    )


def _near(tokens: Sequence[Token], setting: Setting, old: bool) -> str:
    text = setting.old_text if old else setting.new_text
    if not tokens:
        return ""
    return text[max(0, tokens[0].start - 60) : tokens[-1].end + 30].lower()


def _changes_actor(token: Token, old: Sequence[Token], setting: Setting) -> bool:
    """Return whether a lone added or dropped party name is the one who acts or benefits."""
    text = setting.old_text if token in old else setting.new_text
    after = text[token.end : token.end + 30]
    before = text[max(0, token.start - 25) : token.start]
    ends = re.match(
        r"\s*(?:[.,;)]|$|(?:and|or|shall|will|may|must|in|on|for|under|at|with)\b)", after
    )
    joined = re.search(r"\b(?:and|or|by|to|from|with)\s+(?:the\s+)?$", before)
    return bool(ends and (joined or re.match(r"\s+(?:and|or|shall|will|may|must)\b", after)))
