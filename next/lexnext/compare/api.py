"""Compares two versions of a contract."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from lexnext import Document, Extraction, ExtractionResult, Span
from lexnext.compare.align import Side, align
from lexnext.compare.boundaries import unmoved, without
from lexnext.compare.classify import CATCH_ALL, Finding, Setting, classify
from lexnext.compare.classify import label_shift as _shift
from lexnext.compare.describe import shorten, summarize
from lexnext.compare.effects import Reader, assess
from lexnext.compare.figures import table_figures
from lexnext.compare.hunks import Hunk, diff, in_order, overlap
from lexnext.compare.known import Known, Stretch
from lexnext.compare.lexicon import NEGATIONS
from lexnext.compare.model import (
    Change,
    ClauseMatch,
    ClauseRef,
    Comparison,
    DefinitionImpact,
    Direction,
)
from lexnext.compare.rephrase import rephrased
from lexnext.compare.strikes import strikes
from lexnext.compare.structure import Unit, roman, split
from lexnext.compare.terms import apply_phrases, defined_terms, party_terms, phrase_renames, renames
from lexnext.compare.tidy import item_number, tidied, version_date
from lexnext.compare.tokens import Token, Tokenizer, term_key

_MAY_BE_FORM = CATCH_ALL | {
    "clause.unmatched", "duty.sentence", "definition.words",
    "law.place", "condition.words", "party.swapped", "reference.only",
}  # fmt: skip
_LABELLED = re.compile(r"[^:\n]{2,40}(?::| [-\u2013\u2014])\s+\S")
_SENTENCE = re.compile(r"(?:The|Each|Either|Any|All|No|Both|An?)\s+(?:\w+\s+){1,4}?[a-z]{4,}\b")
"""Lines such as "Territory: Europe" and "The Customer waives any claim" are not mere headings."""
_COMPANY = re.compile(r"\b(?:Ltd|Limited|LLC|L\.L\.C|Inc|plc|PLC|LLP|GmbH|Corp|LTD|LIMITED|INC)\b")
_FIRM = re.compile(
    r"^(?:[A-Z&][\w'\u2019.&-]*,?\s+){1,7}(?:Ltd|Limited|LLC|L\.L\.C|Inc|plc|PLC|LLP|GmbH|Corp"
    r"|LTD|LIMITED|INC)\.?$"
)
_TIDY = {
    "tidy.heading": "Only a heading or a name on its own line",
    "tidy.signature": "Only a note about the signature page",
    "tidy.version": "Only the date of this version",
    "tidy.number": "Only the number of a clause",
}
_NUMBERED = re.compile(r"(?i)\s*(?:(?:article|section|clause)\s+)?\(?\d+(?:\.\d+)*[.)]?\s*")
_LETTERS = re.compile(r"[\W_]+")
_FOLLOWS = 8
_LINE = 100
_NEAR = 2
_AROUND = 40
_TELLING = 30
_REWRITTEN = 2
_AND_OR = frozenset({"and", "or"})
_ALIKE = 0.3
_LONG = 6
"""Content words from which a passage may have moved from elsewhere."""


def compare(
    old: str | Document,
    new: str | Document,
    *,
    template: bool | None = None,
    old_facts: Iterable[Extraction[object]] = (),
    new_facts: Iterable[Extraction[object]] = (),
    same: Iterable[Stretch] = (),
    judge: Callable[[Change], bool | None] | None = None,
    second_look: Callable[[Comparison], Comparison] | None = None,
) -> Comparison:
    """Compare two versions of a contract by meaning.

    Clauses are matched by content, so they may move, be renumbered, split or
    merged. Every difference in wording is returned: those that may alter
    meaning in ``substantive``, the others in ``neutral``.

    Args:
        old: The earlier version, or the template.
        new: The later version, or the draft made from the template.
        template: Whether ``old`` has blanks that ``new`` fills in. ``None``
            decides by looking for blanks.
        old_facts: Results of ``extract()`` on the old text. Their money,
            percentage, date, duration and number values replace the built-in
            reading of the same words.
        new_facts: The same for the new text.
        same: Words known to be unchanged, each with ``old``, ``new`` and
            ``length``. A redlined Word file has them. They are then never
            taken for a wording change. A reference can still lead elsewhere
            and the words may have been struck out or restored.
        judge: Asked about each difference that no rule could explain, for
            example by a language model. ``True`` means it alters meaning,
            ``False`` that it does not, and ``None`` leaves it unexplained.
        second_look: Usually a :class:`~lexnext.compare.SecondLook`, which has
            a language model read each change of substance again.

    Raises:
        ValueError: Facts do not quote their version, or the unchanged passages
            do not fit both texts or give conflicting locations.
    """
    first = old if isinstance(old, Document) else Document(old)
    second = new if isinstance(new, Document) else Document(new)
    before = _facts(first.text, old_facts, "old_facts")
    after = _facts(second.text, new_facts, "new_facts")
    result = _Comparer(first, second, template, before, after, same).run()
    if judge:
        result = _judged(result, judge)
    return second_look(result) if second_look else result


def _facts(text: str, facts: Iterable[Extraction[object]], name: str) -> list[Extraction[object]]:
    """Check the source before a stale value can hide a change to a price."""
    if isinstance(facts, ExtractionResult) and facts.document.text != text:
        raise ValueError(f"{name} was extracted from a different text")
    checked = list(facts)
    for fact in checked:
        start, end = fact.start, fact.end
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
            or text[start:end] != fact.text
        ):
            raise ValueError(f"{name} contains a fact that does not match this version")
    return checked


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", text)


def _join_light(hunks: list[Hunk], old_text: str, new_text: str) -> list[Hunk]:
    """Join a small word to the rewriting next to it, so that it is not reported as harmless."""
    result: list[Hunk] = []
    for hunk in hunks:
        last = result[-1] if result else None
        if last and hunk.i1 - last.i2 <= _NEAR and hunk.j1 - last.j2 <= _NEAR:
            small = [all(t.light or t.key in _AND_OR for t in (*h.before, *h.after))
                     for h in (last, hunk)]  # fmt: skip
            other = last if small[1] else hunk
            words = [t for t in (*other.before, *other.after) if not t.light]
            spans = (old_text, last.old, last.i2, hunk.i1), (new_text, last.new, last.j2, hunk.j1)
            between = [text[s[a - 1].end if a else 0 : s[b].start if b < len(s) else None]
                       for text, s, a, b in spans]  # fmt: skip
            if (
                small[0] != small[1]
                and (len(words) >= _REWRITTEN or any(t.key in NEGATIONS for t in words))
                and all(t.kind == "word" for t in words)
                and not any(re.search(r"[.;:\n]", gap) for gap in between)
            ):
                result[-1] = Hunk(hunk.old, hunk.new, last.i1, hunk.i2, last.j1, hunk.j2)
                continue
        result.append(hunk)
    return result


def _join_passive(hunks: list[Hunk]) -> list[Hunk]:
    """Join the "be" and the "by" that turn "shall notify X" into "shall be notified by X"."""
    result: list[Hunk] = []
    for hunk in hunks:
        last = result[-1] if result else None
        if last and hunk.i1 - last.i2 <= 5 and hunk.j1 - last.j2 <= 5:
            for one, two in ((last.before, hunk.before), (last.after, hunk.after)):
                if any(t.key == "be" for t in one) and any(t.key == "by" for t in two):
                    result[-1] = Hunk(hunk.old, hunk.new, last.i1, hunk.i2, last.j1, hunk.j2)
                    break
            else:
                result.append(hunk)
            continue
        result.append(hunk)
    return result


def _judged(result: Comparison, judge: Callable[[Change], bool | None]) -> Comparison:
    settled: dict[int, Change] = {}
    for change in result.unexplained:
        verdict = judge(change)
        if verdict is not None:
            settled[id(change)] = replace(
                change, substantive=verdict, explained=True, rule=f"{change.rule}+judge"
            )
    impacts = [
        replace(
            i,
            changes=tuple(c for old in i.changes if (c := settled.get(id(old), old)).substantive),
        )
        for i in result.impacts
    ]
    return replace(
        result,
        changes=tuple(settled.get(id(c), c) for c in result.changes),
        impacts=tuple(i for i in impacts if i.changes),
    )


@dataclass(slots=True, eq=False)
class _Residue:
    """A passage with no counterpart where its clause went."""

    hunk: Hunk
    old_unit: Unit | None
    new_unit: Unit | None


class _Comparer:
    def __init__(
        self,
        old: Document,
        new: Document,
        template: bool | None,
        old_facts: list[Extraction[object]],
        new_facts: list[Extraction[object]],
        same: Iterable[Stretch] = (),
    ) -> None:
        self.known = Known(same, old.text, new.text)
        self.documents = old, new
        self.old_text, self.new_text = old.text, new.text
        self.old_facts, self.new_facts = old_facts, new_facts
        old_cells, new_cells = table_figures(old.text), table_figures(new.text)
        old_units = split(old, figures=frozenset(c.start for c in old_cells))
        new_units = split(new, figures=frozenset(c.start for c in new_cells))
        self.old_terms = defined_terms(old.text, old_units)
        self.new_terms = defined_terms(new.text, new_units)
        terms = self.old_terms | self.new_terms
        self.parties = party_terms(old.text, self.old_terms) | party_terms(new.text, self.new_terms)
        self.plain = [f" {_LETTERS.sub(' ', text)} ".lower() for text in (old.text, new.text)]
        self.read = (
            Tokenizer(terms, old_facts, cells=old_cells),
            Tokenizer(terms, new_facts, cells=new_cells),
        )
        self.old = self._side(old.text, old_units, self.read[0])
        self.new = self._side(new.text, new_units, self.read[1])
        blanks = Counter(
            side is self.old for side in (self.old, self.new) for u in side.tokens for t in u
            if t.kind == "blank"
        )  # fmt: skip
        self.template = blanks[True] > blanks[False] if template is None else template
        self.changes: list[Change] = []
        self.renamed: list[tuple[str, str]] = []
        self.residues: list[_Residue] = []
        self.differences: list[tuple[list[Hunk], Unit, Unit]] = []

    @staticmethod
    def _side(text: str, units: list[Unit], tokenize: Tokenizer) -> Side:
        tokens = [tokenize(text, u.body, u.end) for u in units]
        headings = [
            re.sub(r"\W+", " ", text[slice(*u.heading)]).strip().lower() if u.heading else ""
            for u in units
        ]
        return Side(text, units, tokens, headings)

    def run(self) -> Comparison:
        """Do the comparison."""
        self.match = align(self.old, self.new, self._shares())
        if self._rename():
            self.match = align(self.old, self.new, self._shares())
        self._drop_unlike()
        self.backward = {j: i for i, j in self.match.pairs.items()}
        for i, pieces in self.match.splits.items():
            self.backward.update(dict.fromkeys(pieces, i))
        self.forward = dict(self.match.pairs)
        for j, pieces in self.match.merges.items():
            self.forward.update(dict.fromkeys(pieces, j))
        shifts = Counter(
            shift
            for i, j in self.match.pairs.items()
            if (shift := _shift(self.old.units[i].full, self.new.units[j].full))
        )
        self.shifts = {shift for shift, count in shifts.items() if count >= 2}
        self._resolve_references()
        for i, j in sorted(self.match.pairs.items()):
            self._compare_pair(i, j)
        self._collect_unmatched()
        self._drop_unmoved()
        for hunks, a, b in self.differences:
            self._report_pair(hunks, a, b)
        self._settle_residues()
        self._settle_knock_on()
        self._settle_tidying()
        self._settle_repeats()
        self._note_redefined()
        self._join_neighbours()
        self._join_replaced()
        self.changes = [c for c in self.changes if c.substantive or not self._says_nothing(c)]
        matches = self._matches()
        self.changes.extend(strikes(*self.documents, matches, self.known))
        self.changes.sort(key=self._order)
        self._assess()
        return Comparison(
            self.old_text,
            self.new_text,
            matches,
            tuple(self.changes),
            tuple(self.renamed),
            self._impacts(),
        )

    def _shares(self) -> dict[tuple[int, int], float]:
        return self.known.shares(self.old.tokens, self.new.tokens) if self.known else {}

    def _drop_unlike(self) -> None:
        """Take apart clauses that were matched by place but say different things."""
        for i, j in list(self.match.pairs.items()):
            a, b = self.old.units[i], self.new.units[j]
            heads = self.old.headings[i], self.new.headings[j]
            renamed = heads[0] != heads[1] and all(heads)
            elsewhere = _plain(a.full or "") != _plain(b.full or "") and heads[0] != heads[1]
            if a.children or b.children or a.title_only or b.title_only or a.defines:
                continue
            if not (renamed or elsewhere or (i in self.match.moved and not all(heads))):
                continue
            sides = self.old.tokens[i], self.new.tokens[j]
            if min(map(self._weight, sides)) >= _LONG and overlap(*sides) < _ALIKE:
                del self.match.pairs[i]
                self.match.moved.discard(i)
                self.match.splits.pop(i, None)
                self.match.merges.pop(j, None)

    def _assess(self) -> None:
        """Say how much each change matters and to whom."""
        names = [
            {t for t in terms if term_key(t).removeprefix("term:") in self.parties}
            for terms in (self.old_terms, self.new_terms)
        ]
        for text, found in zip((self.old_text, self.new_text), names, strict=True):
            roles = {p.capitalize() for p in self.parties - {"party"}}
            found.update(r for r in roles if re.search(rf"\b{re.escape(r)}\b", text))
        old = Reader(self.old_text, names[0], self.old_facts)
        new = Reader(self.new_text, names[1], self.new_facts)
        self.changes = [assess(c, old, new) for c in self.changes]

    # Renamed terms

    def _rename(self) -> bool:
        def count(side: Side) -> Counter[str]:
            return Counter(t.key for unit in side.tokens for t in unit)

        pairs = [(self.old.tokens[i], self.new.tokens[j]) for i, j in self.match.pairs.items()]
        table = renames(
            pairs,
            count(self.old),
            count(self.new),
            {term_key(t) for t in self.old_terms},
            {term_key(t) for t in self.new_terms},
        )
        self._apply_names(table)
        hunks = [
            h
            for i, j in self.match.pairs.items()
            for h in diff(
                self.old.tokens[i], self.new.tokens[j], self.old_text, self.new_text, slide=False
            )
        ]
        phrases = phrase_renames(hunks, self.old.tokens, self.new.tokens)
        shown_old = {term_key(t): t for t in sorted(self.old_terms)}
        shown_new = {term_key(t): t for t in sorted(self.new_terms)}
        pairs_found = [(shown_old[a], shown_new[b]) for b, a in sorted(table.items())]
        for b_phrase, a_phrase in sorted(phrases.items()):
            pairs_found.append(
                (
                    self._print(self.old_text, self.old.tokens, a_phrase),
                    self._print(self.new_text, self.new.tokens, b_phrase),
                )
            )
        if not pairs_found:
            return False
        if phrases:
            self.new.tokens = [apply_phrases(unit, phrases) for unit in self.new.tokens]
        for pair in pairs_found:
            self.renamed.append(pair)
            places = [self._find(self.old_text, pair[0]), self._find(self.new_text, pair[1])]
            # Both names are defined, or one of them could mean somebody or something else.
            defined = pair[0] in self.old_terms and pair[1] in self.new_terms
            self.changes.append(
                Change(
                    kind="renamed",
                    direction="changed",
                    substantive=not defined,
                    old=places[0],
                    new=places[1],
                    old_text=pair[0],
                    new_text=pair[1],
                    old_value=None,
                    new_value=None,
                    old_clause=None,
                    new_clause=None,
                    summary=f"“{pair[0]}” is called “{pair[1]}” throughout."
                    if defined
                    else f"“{pair[1]}” replaces “{pair[0]}” throughout.",
                    rule="term.renamed" if defined else "term.replaced",
                    explained=defined,
                )
            )
        return True

    @staticmethod
    def _print(text: str, side: Sequence[Sequence[Token]], phrase: tuple[str, ...]) -> str:
        """Return the first occurrence of a phrase as printed."""
        for tokens in side:
            for n in range(len(tokens) - len(phrase) + 1):
                part = tokens[n : n + len(phrase)]
                if tuple(t.key for t in part) == phrase and all(t.capital for t in part):
                    return " ".join(text[part[0].start : part[-1].end].split())
        return " ".join(phrase)

    def _apply_names(self, table: dict[str, str]) -> None:
        self.new.tokens = [
            [replace(t, key=table[t.key]) if t.key in table else t for t in unit]
            for unit in self.new.tokens
        ]

    @staticmethod
    def _find(text: str, term: str) -> Span | None:
        m = re.search(r"\s+".join(map(re.escape, term.split())), text)
        return Span(*m.span()) if m else None

    # References

    def _resolve_references(self) -> None:
        """Give each reference a key for the clause it points to, shared by both versions."""
        for side, old in ((self.old, True), (self.new, False)):
            table: dict[tuple[str, str], int] = {}
            for unit in side.units:
                if unit.full:
                    family = unit.family or "clause"
                    table.setdefault((family, _plain(unit.full)), unit.index)
            for n in range(len(side.tokens)):
                unit_tokens = _bare_references(side.text, side.tokens[n], table)
                side.tokens[n] = [
                    replace(t, key="ref:" + "+".join(self._targets(t, table, old)))
                    if t.refs and not t.key.startswith("?title:")
                    else t
                    for t in unit_tokens
                ]

    def _targets(self, token: Token, table: dict[tuple[str, str], int], old: bool) -> list[str]:
        family, *labels = token.refs
        found = []
        base = ""
        for raw in labels:
            if raw == "to":
                found.append("to")
                continue
            label = _plain(raw)
            if label.startswith("(") and base:
                label = base + label
            elif label.startswith("("):
                found.append(label)
                continue
            base = label.split("(")[0]
            target, rest = table.get((family, label)), ""
            while target is None and "(" in label:
                label, tail = label.rsplit("(", 1)
                rest = f"({tail}{rest}"
                target = table.get((family, label))
            if target is None:
                found.append(f"?{family}{label}{rest}")
            elif old:
                found.append(f"@{target}{rest}")
            else:
                origin = self.backward.get(target)
                found.append(f"@{origin}{rest}" if origin is not None else f"new@{target}{rest}")
        return found

    # Matched clauses

    def _compare_pair(self, i: int, j: int) -> None:
        olds = sorted([i, *self.match.merges.get(j, ())])
        news = sorted([j, *self.match.splits.get(i, ())])
        whole = self._operative_heading(i, j)
        if not whole:
            self._compare_heading(i, j)
        self._compare_place(i, j)
        old = [t for n in olds for t in self._body(self.old, n, whole)]
        new = [t for n in news for t in self._body(self.new, n, whole)]
        self._note_references(old, new)
        pinned = self.known.pairs(old, new) if self.known else ()
        hunks = diff(old, new, self.old_text, self.new_text, pinned=pinned)
        self._note_synonyms(old, new, hunks)
        if hunks:
            self.differences.append((hunks, self.old.units[i], self.new.units[j]))

    def _operative_heading(self, i: int, j: int) -> bool:
        """Return whether a changed heading has to be read like any other text.

        "NO WARRANTIES" or a table row that was taken for a heading says something itself.
        """
        if not self.old.units[i].heading and not self.new.units[j].heading:
            return False
        parts = []
        for side, n in ((self.old, i), (self.new, j)):
            heading = side.units[n].heading
            parts.append([t for t in side.tokens[n] if heading and t.start < heading[1]])
        shown = [side.text[slice(*u.heading)] if (u := side.units[n]).heading else ""
                 for side, n in ((self.old, i), (self.new, j))]  # fmt: skip
        if self.old.headings[i] == self.new.headings[j]:
            if shown[0] == shown[1]:
                return False
            # Normalising a title for alignment loses minus signs, currency
            # symbols and comparisons. Compare what those signs mean as well.
            left, right = ([t.key for t in part if self._operative(t)] for part in parts)
            return left != right
        if all(_LABELLED.match(text) for text in shown) or all(_SENTENCE.match(t) for t in shown):
            return True
        a, b = (Counter(t.key for t in part) for part in parts)
        changed = (a - b) + (b - a)
        if self.old.units[i].title_only != self.new.units[j].title_only:
            return True
        return any(self._operative(t) for part in parts for t in part if t.key in changed)

    def _operative(self, token: Token) -> bool:
        return (
            token.value is not None
            or token.key in NEGATIONS
            or token.key in {"shall", "may", "may not"}
            or token.key.startswith("sign:")
            or (token.key.removeprefix("term:") in self.parties and token.key != "party")
        )

    def _note_synonyms(
        self, old: Sequence[Token], new: Sequence[Token], hunks: Sequence[Hunk]
    ) -> None:
        """List words that were replaced by others with the same meaning, such as "must"."""
        i = j = 0
        edges = [(h.i1, h.i2, h.j1, h.j2) for h in hunks] + [(len(old), 0, len(new), 0)]
        for i1, i2, j1, j2 in edges:
            for a, b in zip(old[i:i1], new[j:j1], strict=False):
                before = " ".join(self.old_text[a.start : a.end].lower().split())
                after = " ".join(self.new_text[b.start : b.end].lower().split())
                renamed = a.value is None and re.findall(r"\d+", before) != re.findall(
                    r"\d+", after
                )
                if a.kind == "term" or a.refs or renamed:
                    continue
                if _letters(before) != _letters(after):
                    self._add(
                        Finding("wording", "changed", False, "words.synonym", [a], [b]), None, None
                    )
            i, j = i2, j2

    def _body(self, side: Side, n: int, whole: bool = False) -> list[Token]:
        unit = side.units[n]
        if unit.heading is None or whole:
            return side.tokens[n]
        return [t for t in side.tokens[n] if t.start >= unit.heading[1]]

    @staticmethod
    def _could_have_moved(hunk: Hunk) -> bool:
        a = sum(1 for t in hunk.before if not t.light)
        b = sum(1 for t in hunk.after if not t.light)
        return max(a, b) >= _LONG and min(a, b) <= max(a, b) / 2

    def _note_references(self, old: Sequence[Token], new: Sequence[Token]) -> None:
        """Record references whose number changed although they mean the same clause."""
        waiting: dict[str, list[Token]] = defaultdict(list)
        for t in old:
            if t.refs:
                waiting[t.key].append(t)
        for t in new:
            if t.refs and waiting[t.key]:
                before = waiting[t.key].pop(0)
                if before.refs != t.refs:
                    finding = Finding(
                        "reference_updated", "changed", False, "reference.follows", [before], [t]
                    )
                    self._add(finding, None, None)

    def _compare_heading(self, i: int, j: int) -> None:
        a, b = self.old.units[i], self.new.units[j]
        if self.old.headings[i] != self.new.headings[j] and (a.heading or b.heading):
            old = Span(*a.heading) if a.heading else None
            new = Span(*b.heading) if b.heading else None
            before = self.old_text[old.start : old.end] if old else ""
            after = self.new_text[new.start : new.end] if new else ""
            if a.title_only and self.template and re.search(r"\[|_{3}", before):
                return
            if old and new and _COMPANY.search(before) and _COMPANY.search(after):
                self._append(
                    "party", old, new, a, b,
                    f"Party replaced: “{shorten(before)}” became “{shorten(after)}”.",
                    rule="party.entity",
                )  # fmt: skip
                return
            self._append(
                "heading",
                old,
                new,
                a,
                b,
                f"Heading “{shorten(before)}” is now “{shorten(after)}”."
                if before and after
                else f"Heading “{shorten(before or after)}” {'removed' if before else 'added'}.",
            )

    def _compare_place(self, i: int, j: int) -> None:
        a, b = self.old.units[i], self.new.units[j]
        old = Span(a.start, max(a.body, a.start + 1))
        new = Span(b.start, max(b.body, b.start + 1))
        if i in self.match.moved:
            where = self._ref(b)
            self._append(
                "moved",
                old,
                new,
                a,
                b,
                f"{self._ref(a).name} moved and is now {where.name}."
                if self._ref(a).name != where.name
                else f"{where.name} moved to another place.",
            )
        if _plain(a.full or "") != _plain(b.full or ""):
            self._append(
                "renumbered",
                old,
                new,
                a,
                b,
                f"{a.full or 'No number'} is now {b.full or 'unnumbered'}.",
            )
        self._compare_lead_in(a, b, old, new)

    def _compare_lead_in(self, a: Unit, b: Unit, old: Span, new: Span) -> None:
        """Report an item that now follows other opening words, such as "The Customer shall:"."""
        if a.parent is None or b.parent is None:
            return
        above = a.parent, b.parent
        if self.forward.get(above[0].index) == above[1].index:
            return
        if self.backward.get(above[1].index) == above[0].index:
            return
        leads = [
            text[u.body : u.end].rstrip()
            for text, u in zip((self.old_text, self.new_text), above, strict=True)
        ]
        if not all(lead.endswith(":") for lead in leads):
            return
        keys = [[t.key for t in side.tokens[u.index]]
                for side, u in zip((self.old, self.new), above, strict=True)]  # fmt: skip
        if keys[0] == keys[1]:
            return
        self._append(
            "moved",
            old,
            new,
            a,
            b,
            f"{self._ref(a).name} now follows “{shorten(leads[1])}”, not “{shorten(leads[0])}”.",
            rule="place.lead_in",
        )

    def _append(
        self,
        kind: str,
        old: Span | None,
        new: Span | None,
        a: Unit,
        b: Unit,
        summary: str,
        rule: str = "",
    ) -> None:
        self.changes.append(
            Change(
                kind=kind,
                direction="changed",
                substantive=bool(rule),
                old=old,
                new=new,
                old_text=self.old_text[old.start : old.end] if old else "",
                new_text=self.new_text[new.start : new.end] if new else "",
                old_value=None,
                new_value=None,
                old_clause=self._ref(a),
                new_clause=self._ref(b),
                summary=summary,
                rule=rule or f"layout.{kind}",
            )
        )

    # Text that went elsewhere or has no counterpart

    def _collect_unmatched(self) -> None:
        for side, matched, old in (
            (self.old, self.forward, True),
            (self.new, self.backward, False),
        ):
            for unit in side.units:
                if unit.index in matched:
                    continue
                tokens = side.tokens[unit.index]
                empty: list[Token] = []
                if old:
                    hunk = Hunk(tokens, empty, 0, len(tokens), 0, 0)
                    self.residues.append(_Residue(hunk, unit, None))
                else:
                    hunk = Hunk(empty, tokens, 0, 0, 0, len(tokens))
                    self.residues.append(_Residue(hunk, None, unit))

    def _drop_unmoved(self) -> None:
        """Take out words that only seem to have changed clause because a line broke elsewhere."""
        # A sequence of price changes from 20, 30, 40 to 10, 20, 30 can look
        # like the deletion of 40 and insertion of 10 in one long text.
        # Keep direct replacements in the clauses that have already matched.
        hunks = [h for group, _, _ in self.differences for h in group if not _replaced_values(h)]
        hunks += [r.hunk for r in self.residues]
        lost = {t.start for h in hunks for t in h.before}
        gained = {t.start for h in hunks for t in h.after}
        if not lost or not gained:
            return
        full = (self._with_labels(self.old), self._with_labels(self.new))
        pairs = unmoved(full[0], full[1], self.old_text, self.new_text)
        if self.known:
            places = {(t.start, t.end) for unit in full[1] for t in unit}
            twins = ((t, self.known.twin(t)) for unit in full[0] for t in unit if not t.refs)
            certain = {t.start: at[0] for t, at in twins if at in places and at}
            ends = set(certain.values())
            pairs = {a: b for a, b in pairs.items() if a not in certain and b not in ends}
            pairs |= certain
        # Numbers and headings are compared elsewhere. A line break can put them into the text.
        apart = [self._apart(side) for side in (self.old, self.new)]
        same = {
            a: b
            for a, b in pairs.items()
            if (a in lost and (b in gained or b in apart[1])) or (a in apart[0] and b in gained)
        }
        if not same:
            return
        back = {b: a for a, b in same.items()}
        olds, news = set(same), set(back)
        self.differences = [
            ([left for h in group for left in without(h, olds, news)], a, b)
            for group, a, b in self.differences
        ]
        starts = [[u.start for u in side.units] for side in (self.old, self.new)]
        residues = []
        for r in self.residues:
            left = without(r.hunk, olds, news)
            if left == [r.hunk]:
                residues.append(r)
                continue
            # Part of the clause is still there, so it is compared with the clause that holds it.
            a, b = r.old_unit, r.new_unit
            if b is None:
                there = next(same[t.start] for t in r.hunk.before if t.start in same)
                b = self.new.units[_locate(starts[1], there)]
            elif a is None:
                there = next(back[t.start] for t in r.hunk.after if t.start in back)
                a = self.old.units[_locate(starts[0], there)]
            residues.extend(_Residue(h, a, b) for h in left)
        self.residues = self._reunited(residues)

    @staticmethod
    def _reunited(residues: list[_Residue]) -> list[_Residue]:
        """Join what is left of a clause and of its successor, if nothing else matched them."""
        places: dict[tuple[int, int], tuple[list[_Residue], list[_Residue]]] = {}
        for r in residues:
            if r.old_unit and r.new_unit and bool(r.hunk.before) != bool(r.hunk.after):
                key = r.old_unit.index, r.new_unit.index
                places.setdefault(key, ([], []))[not r.hunk.before].append(r)
        gone: set[int] = set()
        joined = []
        for lost, gained in places.values():
            if len(lost) != len(gained):
                continue
            for x, y in zip(lost, gained, strict=True):
                gone |= {id(x), id(y)}
                a, b = x.hunk, y.hunk
                joined.append(
                    _Residue(Hunk(a.old, b.new, a.i1, a.i2, b.j1, b.j2), x.old_unit, x.new_unit)
                )
        return [r for r in residues if id(r) not in gone] + joined

    def _with_labels(self, side: Side) -> list[list[Token]]:
        """Return the tokens of each clause with those of its number in front."""
        read = self.read[side is self.new]
        return [
            [*read(side.text, u.start, u.body), *tokens] if u.body > u.start else tokens
            for u, tokens in zip(side.units, side.tokens, strict=True)
        ]

    @staticmethod
    def _apart(side: Side) -> set[int]:
        """Return where the tokens of clause numbers and headings could start."""
        return {
            n for u in side.units for n in range(u.start, u.heading[1] if u.heading else u.body)
        }

    def _settle_residues(self) -> None:
        """Pair text dropped in one place with text that turned up in another."""
        gone = [r for r in self.residues if self._weight(r.hunk.before) >= _LONG]
        came = [r for r in self.residues if self._weight(r.hunk.after) >= _LONG]
        options = []
        for a in gone:
            for b in came:
                if a is b:
                    continue
                score = overlap(a.hunk.before, b.hunk.after)
                if score >= 0.6 and in_order(a.hunk.before, b.hunk.after) >= 0.5:
                    options.append((score, a, b))
        options.sort(key=lambda o: (-o[0], o[1].hunk.before[0].start))
        done_old: set[int] = set()
        done_new: set[int] = set()
        for _, a, b in options:
            if id(a) in done_old or id(b) in done_new:
                continue
            done_old.add(id(a))
            done_new.add(id(b))
            moved = Finding("moved", "changed", False, "text.moved", a.hunk.before, b.hunk.after)
            self._add(moved, a.old_unit, b.new_unit)
            for hunk in diff(
                a.hunk.before, b.hunk.after, self.old_text, self.new_text, slide=False
            ):
                self._report(_Residue(hunk, a.old_unit, b.new_unit))
        for residue in self.residues:
            hunk = residue.hunk
            i2 = hunk.i1 if id(residue) in done_old else hunk.i2
            j2 = hunk.j1 if id(residue) in done_new else hunk.j2
            if i2 > hunk.i1 or j2 > hunk.j1:
                rest = Hunk(hunk.old, hunk.new, hunk.i1, i2, hunk.j1, j2)
                self._report(_Residue(rest, residue.old_unit, residue.new_unit))

    def _join_neighbours(self) -> None:
        """Report a run of three or more clauses that came or went together as one."""
        for kind, side in (("clause_removed", self.old), ("clause_added", self.new)):
            place = {u.start: u for u in side.units}

            def span(change: Change, old: bool = kind == "clause_removed") -> Span:
                found = change.old if old else change.new
                assert found is not None  # noqa: S101
                return found

            whole = [c for c in self.changes if c.kind == kind and c.rule == "clause.unmatched"]
            whole.sort(key=lambda c: span(c).start)
            runs: list[list[Change]] = []
            for change in whole:
                unit = place[span(change).start]
                if runs:
                    last = runs[-1][-1]
                    between = side.text[span(last).end : span(change).start]
                    if place[span(last).start].parent is unit.parent and not between.strip():
                        runs[-1].append(change)
                        continue
                runs.append([change])
            for run in runs:
                if len(run) < 3:
                    continue
                first, last = run[0], run[-1]
                joined = Span(span(first).start, span(last).end)
                text = side.text[joined.start : joined.end]
                refs = [c.old_clause or c.new_clause for c in run]
                names = [r.label for r in refs if r and r.label]
                which = f" ({names[0]} to {names[-1]})" if len(set(names)) > 1 else ""
                old = side is self.old
                merged = replace(
                    first,
                    old=joined if old else None,
                    new=None if old else joined,
                    old_text=text if old else "",
                    new_text="" if old else text,
                    summary=f"{len(run)} clauses {first.direction}{which}: “{shorten(text)}”.",
                    rule="clause.run",
                )
                self.changes = [c for c in self.changes if not any(c is r for r in run)]
                self.changes.append(merged)

    def _join_replaced(self) -> None:
        """Report a name or address that took the place of another as one change."""
        waiting: dict[int, tuple[list[Change], list[Change]]] = {}
        for c in self.changes:
            ref = c.old_clause or c.new_clause
            text = c.old_text + c.new_text
            if c.rule != "clause.unmatched" or not c.substantive or not ref or len(text) > _LINE:
                continue
            side, matched = (self.old, self.forward) if c.old else (self.new, self.backward)
            span = c.old or c.new
            assert span is not None  # noqa: S101
            n = _locate([u.start for u in side.units], span.start) - 1
            while n >= 0 and n not in matched:
                n -= 1
            anchor = matched.get(n, -1) if c.old else n
            waiting.setdefault(anchor, ([], []))[c.old is None].append(c)
        for gone, came in waiting.values():
            if len(gone) != len(came):
                continue
            for a, b in zip(gone, came, strict=True):
                firms = [bool(_COMPANY.search(t)) for t in (a.old_text, b.new_text)]
                if firms[0] != firms[1]:
                    continue
                named = a.old_clause and a.old_clause.label
                what = "Party" if firms[0] else "Clause" if named else "Line"
                self.changes[self.changes.index(a)] = replace(
                    a,
                    kind="party" if firms[0] else "other",
                    direction="changed",
                    new=b.new,
                    new_text=b.new_text,
                    new_clause=b.new_clause,
                    summary=f"{what} replaced: “{shorten(a.old_text)}” became "
                    f"“{shorten(b.new_text)}”.",
                    rule="party.entity" if firms[0] else "line.replaced",
                )
                self.changes.remove(b)

    def _settle_tidying(self) -> None:
        """Set aside labels, headings, spelling and other differences of form."""
        for n, c in enumerate(self.changes):
            at_old = c.old.start if c.old else None
            at_new = c.new.start if c.new else None
            rule = None
            if c.rule == "reference.stale" and self._same_target(c.old_text, c.new_text):
                rule = "reference.same_text"
            if not c.substantive:
                continue
            if c.kind == "date" and c.old and c.new:
                if version_date(self.old_text, c.old) and version_date(self.new_text, c.new):
                    rule = "tidy.version"
            elif c.kind == "number" and c.rule in {"value.number", "value.one_sided"}:
                if (not c.old or item_number(self.old_text, c.old)) and (
                    not c.new or item_number(self.new_text, c.new)
                ):
                    rule = "tidy.form"
            elif c.rule in _MAY_BE_FORM:
                rule = tidied(c.old_text, c.new_text, self.old_text, self.new_text, at_old, at_new)
                rule = rule or self._only_a_number(c)
            if rule:
                self.changes[n] = replace(
                    c,
                    kind="wording",
                    direction="changed",
                    substantive=False,
                    explained=True,
                    rule=rule,
                    summary=f"{_TIDY.get(rule, 'Only the form differs')}: "
                    f"“{shorten(c.old_text or c.new_text)}”.",
                )

    def _only_a_number(self, change: Change) -> str | None:
        """Recognise a clause number that the other version has in front of the same words."""
        passage = change.old_text or change.new_text
        if (change.old_text and change.new_text) or len(passage) > 40:
            return None
        if not _NUMBERED.fullmatch(passage):
            return None
        here = self.old_text if change.old else self.new_text
        span = change.old or change.new
        assert span is not None  # noqa: S101
        follows = _LETTERS.sub(" ", here[span.end : span.end + 40]).lower().strip()
        if len(follows) < _FOLLOWS:
            return None
        known = f" {_LETTERS.sub(' ', passage).lower().strip()} {follows[:20]}"
        counts = [text.count(known) for text in self.plain]
        return "tidy.number" if counts[0] == counts[1] > 0 else None

    def _says_nothing(self, change: Change) -> bool:
        """Return whether a harmless difference would show the reader the same text twice."""
        old, new = (_LETTERS.sub(" ", t).lower().strip()
                    for t in (change.old_text, change.new_text))  # fmt: skip
        if change.rule in {"reference.follows", "words.light", "words.synonym"}:
            return " ".join(change.old_text.split()) == " ".join(change.new_text.split())
        if change.rule != "layout.heading" or bool(old) == bool(new):
            return False
        # The words are still there, in the line of the clause or just before it.
        clause, side = (change.new_clause, self.new) if old else (change.old_clause, self.old)
        if clause is None:
            return False
        unit = side.units[_locate([u.start for u in side.units], clause.start)]
        room = len(old or new) + _AROUND
        near = _LETTERS.sub(" ", side.text[max(0, unit.start - room) : unit.body + room]).lower()
        return f" {old or new} " in f" {near} "

    def _note_redefined(self) -> None:
        """Report a new name for a term as more than a name if its definition changed too."""
        for n, c in enumerate(self.changes):
            if c.rule != "term.renamed":
                continue
            terms = {c.old_text.lower(), c.new_text.lower()}
            homes = {u.start for u in self.new.units if (u.defines or "").lower() in terms}
            if any(
                d.substantive and d.new_clause and d.new_clause.start in homes for d in self.changes
            ):
                self.changes[n] = replace(
                    c,
                    substantive=True,
                    rule="term.redefined",
                    summary=f"“{c.old_text}” is now “{c.new_text}”, and its definition changed.",
                )

    def _same_target(self, old: str, new: str) -> bool:
        """Return whether a number still leads to much the same words, however they were matched."""
        found = []
        starts: list[str] = []
        for side, text in ((self.old, old), (self.new, new)):
            label = re.search(r"\d[\w.]*(?:\(\w+\))*|\(\w+\)", text)
            at = next((u for u in side.units if label and u.full == label[0].rstrip(".")), None)
            if at is None:
                continue
            starts.append(_LETTERS.sub(" ", side.text[at.start : at.start + 60]).lower().strip())
            below = [t for u in (at, *at.children) for t in side.tokens[u.index]]
            found.append(below)
        if len(found) == 2 and overlap(*found) >= 0.7:
            return True
        # The clause may stand in the middle of another one, where a line break was lost.
        return any(
            len(start) >= _TELLING and all(f" {start}" in text for text in self.plain)
            for start in starts
        )

    def _settle_repeats(self) -> None:
        """Report the same unexplained difference in many places only once."""
        places: dict[tuple[str, str], list[int]] = defaultdict(list)
        for n, c in enumerate(self.changes):
            if c.substantive and not c.explained:
                places[c.old_text.lower().strip(), c.new_text.lower().strip()].append(n)
        for found in places.values():
            if len(found) < 3:
                continue
            first = self.changes[found[0]]
            more = f"{first.summary} The same in {len(found) - 1} more places."
            self.changes[found[0]] = replace(first, summary=more)
            for n in found[1:]:
                self.changes[n] = replace(
                    self.changes[n], substantive=False, explained=True, rule="words.repeated"
                )

    def _settle_knock_on(self) -> None:
        """Set aside wording that only follows from a clause having become mutual."""
        mutual = {
            c.new_clause.start for c in self.changes if c.rule == "party.mutual" and c.new_clause
        }
        for n, c in enumerate(self.changes):
            if c.rule not in {"party.phrase", "party.named"} or c.new_clause is None:
                continue
            words = f"{c.old_text} {c.new_text}".lower()
            if c.new_clause.start in mutual and re.search(r"\bother\b", words):
                self.changes[n] = replace(c, substantive=False, kind="wording")

    @staticmethod
    def _weight(tokens: Sequence[Token]) -> int:
        return sum(1 for t in tokens if not t.light)

    # Reporting

    def _report(self, residue: _Residue) -> None:
        a, b = residue.old_unit, residue.new_unit
        if a is None or b is None:
            self._report_whole(residue)
            return
        setting = Setting(
            a,
            b,
            self.old_text,
            self.new_text,
            frozenset(self.parties),
            template=self.template,
            shifts=frozenset(self.shifts),
        )
        for finding in classify(residue.hunk, setting):
            self._add(finding, a, b)

    def _report_pair(self, hunks: list[Hunk], a: Unit, b: Unit) -> None:
        """Report the differences between two matched clauses, sentence by sentence."""
        rest = hunks
        for group, finding in rephrased(hunks, self.old_text, self.new_text, self.parties):
            self._add(finding, a, b)
            rest = [h for h in rest if h not in group]
        rest = _join_light(_join_passive(rest), self.old_text, self.new_text)
        for hunk in rest:
            residue = _Residue(hunk, a, b)
            if self._could_have_moved(hunk):
                self.residues.append(residue)
            else:
                self._report(residue)

    def _report_whole(self, residue: _Residue) -> None:
        old = residue.old_unit is not None
        unit = residue.old_unit or residue.new_unit
        assert unit is not None  # noqa: S101
        side, matched = (self.old, self.forward) if old else (self.new, self.backward)
        text = side.text
        direction: Direction = "removed" if old else "added"
        # A clause is reported once, with everything below it.
        if unit.parent and unit.parent.index not in matched and _whole(unit.parent, matched):
            return
        end = unit.end
        below = list(unit.children)
        while below:
            child = below.pop()
            if child.index not in matched:
                end = max(end, child.end)
                below.extend(child.children)
        kind = f"clause_{direction}"
        substantive = True
        words = self._weight(side.tokens[unit.index])
        blank = any(t.kind == "blank" for t in side.tokens[unit.index])
        if self.template and old and blank and words <= 4:
            kind, substantive = "filled_blank", False
        if not substantive or (unit.children and _whole(unit, matched)):
            pass
        elif not words or (unit.title_only and not self._speaks(side, unit)):
            kind, substantive, end = "heading", False, unit.end
        elif unit.defines:
            kind = "definition"
        elif words <= 2 and unit.end == end:
            kind = "other"
        body = text[unit.start : end]
        ref = self._ref(unit)
        what = "Definition" if unit.defines else "Heading" if unit.title_only else "Clause"
        self.changes.append(
            Change(
                kind=kind,
                direction=direction,
                substantive=substantive,
                old=Span(unit.start, end) if old else None,
                new=None if old else Span(unit.start, end),
                old_text=body if old else "",
                new_text="" if old else body,
                old_value=None,
                new_value=None,
                old_clause=ref if old else None,
                new_clause=None if old else ref,
                summary=f"{what} {direction}: “{shorten(text[unit.start : unit.end])}”.",
                rule="clause.unmatched",
            )
        )

    def _speaks(self, side: Side, unit: Unit) -> bool:
        """Return whether a line that looks like a heading says something of its own."""
        tokens = side.tokens[unit.index]
        text = side.text[unit.start : unit.end]
        ends = text.rstrip().endswith(".")
        listed = unit.parent and side.text[unit.parent.start : unit.parent.end].rstrip()[-1:] == ":"
        signs = _COMPANY.search(text)
        points = any(t.kind == "code" for t in tokens)
        return bool(signs or points or (listed and ends)) or any(
            self._operative(t) and (ends or not self._is_party(t)) for t in tokens
        )

    def _is_party(self, token: Token) -> bool:
        return token.key.removeprefix("term:") in self.parties

    def _add(self, finding: Finding, a: Unit | None, b: Unit | None) -> None:
        old, a = self._place(finding.old, self.old, a)
        new, b = self._place(finding.new, self.new, b)
        old_text = self.old_text[old.start : old.end] if old else ""
        new_text = self.new_text[new.start : new.end] if new else ""
        if finding.kind == "moved":
            summary = f"Text moved: “{shorten(old_text)}”."
        elif not finding.substantive:
            summary = f"Same meaning: “{shorten(old_text)}” and “{shorten(new_text)}”."
        else:
            if finding.rule in CATCH_ALL and _FIRM.match(old_text) and _FIRM.match(new_text):
                finding = replace(finding, kind="party", rule="party.entity")
            summary = summarize(finding, old_text, new_text)
            if finding.rule == "party.replaced" and new and a and b:
                summary = self._shifted(new, old_text, new_text) or summary
        self.changes.append(
            Change(
                kind=finding.kind,
                direction=finding.direction,
                substantive=finding.substantive,
                old=old,
                new=new,
                old_text=old_text,
                new_text=new_text,
                old_value=finding.old_value,
                new_value=finding.new_value,
                old_clause=self._ref(a) if a else None,
                new_clause=self._ref(b) if b else None,
                summary=summary,
                rule=finding.rule,
                explained=finding.rule not in CATCH_ALL,
                about=finding.about,
            )
        )

    def _shifted(self, new: Span, old_text: str, new_text: str) -> str | None:
        """Say what passed from one party to the other, if it stands in front of the verb."""
        follows = re.match(
            r"\s+(?:(?P<ban>(?:shall|may|will|must) not)|(?P<right>may)"
            r"|(?P<duty>shall|will|must))\b",
            self.new_text[new.end : new.end + 12],
        )
        if follows is None:
            return None
        what = {"ban": "ban", "right": "right", "duty": "duty"}[str(follows.lastgroup)]
        return f"This {what} moved from “{shorten(old_text)}” to “{shorten(new_text)}”."

    @staticmethod
    def _place(
        tokens: Sequence[Token], side: Side, unit: Unit | None
    ) -> tuple[Span | None, Unit | None]:
        """Return the span of a passage and its clause. A passage never spans two clauses."""
        if not tokens:
            return None, unit
        groups: dict[int, list[Token]] = defaultdict(list)
        starts = [u.start for u in side.units]
        for t in tokens:
            groups[_locate(starts, t.start)].append(t)
        index, best = max(groups.items(), key=lambda g: len(g[1]))
        return Span(min(t.start for t in best), max(t.end for t in best)), side.units[index]

    def _ref(self, unit: Unit) -> ClauseRef:
        side = self.old if unit in self.old.units[unit.index : unit.index + 1] else self.new
        named: Unit | None = unit
        titled: Unit | None = unit
        while titled and not titled.full and not titled.heading:
            titled = titled.parent
        while named and not named.full:
            named = named.parent
        heading = side.text[slice(*unit.heading)] if unit.heading else None
        if heading is None and titled and titled.heading:
            heading = side.text[slice(*titled.heading)]
        full = named.full if named else None
        return ClauseRef(full, " ".join(heading.split()) if heading else None, unit.start, unit.end)

    def _order(self, change: Change) -> tuple[int, int]:
        if change.new:
            return change.new.start, change.new.end
        clause = change.new_clause
        if clause:
            return clause.start, clause.start
        # Removed text goes where its nearest surviving neighbour now is.
        position = change.old.start if change.old else 0
        best = 0
        for i in self.match.pairs:
            if self.old.units[i].start <= position:
                best = max(best, i)
        partner = self.match.pairs.get(best)
        return (self.new.units[partner].end if partner is not None else 0), position

    def _matches(self) -> tuple[ClauseMatch, ...]:
        found: list[ClauseMatch] = []
        for i, j in sorted(self.match.pairs.items(), key=lambda p: p[1]):
            olds = sorted([i, *self.match.merges.get(j, ())])
            news = sorted([j, *self.match.splits.get(i, ())])
            a, b = self.old.units[i], self.new.units[j]
            found.append(
                ClauseMatch(
                    tuple(self._ref(self.old.units[n]) for n in olds),
                    tuple(self._ref(self.new.units[n]) for n in news),
                    self.match.similarity[i, j],
                    moved=i in self.match.moved,
                    renumbered=a.full != b.full,
                )
            )
        found.extend(
            ClauseMatch((self._ref(u),), (), 0.0)
            for u in self.old.units
            if u.index not in self.forward
        )
        found.extend(
            ClauseMatch((), (self._ref(u),), 0.0)
            for u in self.new.units
            if u.index not in self.backward
        )
        return tuple(found)

    def _impacts(self) -> tuple[DefinitionImpact, ...]:
        """List the clauses that use a term whose definition changed."""
        names = dict(self.renamed)
        touched: dict[str, list[Change]] = {}
        for change in self.changes:
            term = self._defined_by(change) if change.substantive else None
            if term is not None:
                touched.setdefault(term, []).append(change)
        found = []
        for term, changes in touched.items():
            key = term_key(term)
            home = {c.new_clause.start for c in changes if c.new_clause}
            users = [
                self._ref(u)
                for u in self.new.units
                if u.start not in home and any(t.key == key for t in self.new.tokens[u.index])
            ]
            if users:
                found.append(DefinitionImpact(names.get(term, term), tuple(changes), tuple(users)))
        return tuple(found)

    def _defined_by(self, change: Change) -> str | None:
        """Return the term, as named in the old version, whose definition a change touches."""
        clause = change.old_clause or change.new_clause
        if clause is None:
            return None
        side = self.old if change.old_clause else self.new
        unit = next(u for u in side.units if u.start == clause.start)
        if unit.defines:
            back = {b: a for a, b in self.renamed}
            return back.get(unit.defines, unit.defines)
        place = change.old if side is self.old else change.new
        if place is None:
            return None
        ahead = re.split(r"\.\s", side.text[place.end : min(unit.end, place.end + 200)])[0]
        m = re.match(r"[^()]*\([^()\"\u201c]{0,40}[\"\u201c]([^\"\u201c\u201d]+)[\"\u201d]", ahead)
        within = re.search(
            r"\([^()\"\u201c]{0,40}[\"\u201c]([^\"\u201c\u201d]+)[\"\u201d]\s*\)",
            side.text[place.start : place.end],
        )
        hit = m or within
        term = hit[1].strip(" ,.") if hit else None
        if term is None or term.lower() in self.parties or term.lower() == "agreement":
            return None
        return term


def _replaced_values(hunk: Hunk) -> bool:
    """Return whether one set of figures replaced another in place."""
    a, b = hunk.before, hunk.after
    return (
        len(a) == len(b)
        and any(t.value is not None for t in a)
        and all(
            x.key == y.key or (x.value is not None and y.value is not None)
            for x, y in zip(a, b, strict=True)
        )
    )


def _whole(unit: Unit, matched: Mapping[int, int]) -> bool:
    """Return whether a clause went, or came, together with everything below it."""
    return all(c.index not in matched and _whole(c, matched) for c in unit.children)


_TITLED = re.compile(
    r"(?P<range>\s(?:to|and|-|\u2013)\s\d{1,2}\.\d{1,3})?\s\((?P<title>[A-Z][^()\n]{2,60})\)"
)
"""The heading after a number: 8.66 (Mediation), or 8.10 to 8.12 (Audit)."""


def _bare_references(
    text: str, tokens: list[Token], table: dict[tuple[str, str], int]
) -> list[Token]:
    """Read "8.66 (Mediation)" as a reference when the contract has a clause 8.66."""
    result: list[Token] = []
    skip_to = 0
    for t in tokens:
        if t.start < skip_to:
            continue
        printed = text[t.start : t.end]
        dotted = t.kind == "number" and re.fullmatch(r"\d{1,2}(?:\.\d{1,3})+", printed)
        named = _TITLED.match(text, t.end)
        if not dotted or (("clause", printed) not in table and not named):
            result.append(t)
            continue
        alone = named is not None and named["range"] is None
        title = " ".join(named["title"].lower().split()) if named else ""
        key = t.key
        if ("clause", printed) not in table:
            key = f"?title:{'' if alone else 'up to '}{title}"
        skip_to = named.end() if named and alone else t.end
        refs = ("clause", printed)
        result.append(replace(t, kind="reference", value=None, refs=refs, end=skip_to, key=key))
    return result


def _plain(label: str) -> str:
    """Return a label in the form used to look clauses up."""
    label = label.rstrip(".")
    if re.fullmatch(r"[IVXLC]+", label):
        return str(roman(label))
    return label.lower() if len(label) > 1 else label.upper()


def _locate(starts: list[int], position: int) -> int:
    return bisect_right(starts, position) - 1
