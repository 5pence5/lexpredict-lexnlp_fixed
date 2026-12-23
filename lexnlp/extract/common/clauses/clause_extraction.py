"""Conditions, constraints and definitions in any language which has a :class:`ClauseGrammar`."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import regex as re

from lexnlp.extract.common.annotations.condition_annotation import ConditionAnnotation
from lexnlp.extract.common.annotations.constraint_annotation import ConstraintAnnotation
from lexnlp.extract.en.clause_spans import RE_LIST_MARKER, is_sentence_end, iter_breaks, strip_span

Span = tuple[int, int]
FLAGS = re.IGNORECASE | re.UNICODE


class ConditionCue(NamedTuple):
    """
    :param kind: "condition", "exception", "override" or "temporal"
    :param pattern: the words, in which a space stands for any whitespace
    :param noun: a noun phrase follows ("subject to the approval") and not a clause with a verb
    """

    kind: str
    pattern: str
    noun: bool = False


class LimitCue(NamedTuple):
    """
    :param operator: ">=", "<=", ">", "<" or "=="
    :param pattern: the words, in which a space stands for any whitespace
    :param values: value types the cue may limit, any by default
    :param before: the value stands before the cue: "ten or more"
    """

    operator: str
    pattern: str
    values: tuple[str, ...] = ()
    before: bool = False


@dataclass(frozen=True)
class ClauseGrammar:
    """
    What the extraction of clauses has to know about a language. All patterns ignore case.

    :param condition_cues: the first cue which matches at a position counts, so longer ones go first
    :param verb: a finite verb, which starts or contains the main clause after a leading condition
    :param verb_first: words which open a condition without a conjunction ("Kommt der Mieter in Verzug, ...")
    :param value: named groups "money", "percent", "date", "duration" and "number", tried in this order
    :param lead: words between a cue and its value
    :param event_stop: words which end an event ("after the delivery and ...")
    :param abbreviation: matches at the end of a text whose last full stop does not end a sentence
    :param main_clause: subject and verb which open the main clause of a leading condition when no comma stands before it
    :param comma_stop: words which after a comma no longer belong to a clause ("lo que", "en cuyo caso")
    :param subject: words which after a comma start the subject of a main clause ("la", "toda")
    :param range_start: matches the text before a cue which closes a range, "from 1 May" of "from 1 May until 3 June"
    :param verb_second: the main clause after a leading condition starts with its verb, as in German
    """

    language: str
    condition_cues: Sequence[ConditionCue]
    limit_cues: Sequence[LimitCue]
    verb: str
    value: str
    lead: str
    event_stop: str
    abbreviation: str
    verb_first: str | None = None
    main_clause: str | None = None
    comma_stop: str = r"(?!)"
    subject: str = r"(?!)"
    range_start: str = r"(?!)"
    verb_second: bool = False
    re_abbreviation: re.Pattern = field(init=False)
    re_conditions: list[tuple[ConditionCue, re.Pattern]] = field(init=False)
    re_any_condition: re.Pattern = field(init=False)
    re_limits: list[tuple[LimitCue, re.Pattern]] = field(init=False)
    re_any_limit: re.Pattern = field(init=False)
    re_value: re.Pattern = field(init=False)
    re_value_before: re.Pattern = field(init=False)
    re_lead: re.Pattern = field(init=False)
    re_verb: re.Pattern = field(init=False)
    re_event_stop: re.Pattern = field(init=False)
    re_verb_first: re.Pattern | None = field(init=False)
    re_main_clause: re.Pattern | None = field(init=False)
    re_comma_stop: re.Pattern = field(init=False)
    re_subject: re.Pattern = field(init=False)
    re_range_start: re.Pattern = field(init=False)

    def __post_init__(self) -> None:
        def store(name: str, value: object) -> None:
            object.__setattr__(self, name, value)

        def compile_cues(cues: Sequence) -> tuple[list, re.Pattern]:
            patterns = [(cue, re.compile(_words(cue.pattern), FLAGS)) for cue in cues]
            return patterns, re.compile("|".join(_words(cue.pattern) for cue in cues), FLAGS)

        conditions, any_condition = compile_cues(self.condition_cues)
        limits, any_limit = compile_cues(self.limit_cues)
        store("re_conditions", conditions)
        store("re_any_condition", any_condition)
        store("re_limits", limits)
        store("re_any_limit", any_limit)
        store("re_abbreviation", re.compile(self.abbreviation))
        store("re_value", re.compile(self.value, FLAGS))
        store("re_value_before", re.compile(rf"(?:{self.value})(?P<unit>\s+\w+){{0,2}}\s*,?\s*$", FLAGS))
        store("re_lead", re.compile(rf"\s*,?\s*(?:(?:{self.lead})\b[\s,]*){{0,6}}", FLAGS))
        store("re_verb", re.compile(_words(self.verb), FLAGS))
        store("re_event_stop", re.compile(rf"\s+(?={_words(self.event_stop)})|\s*\(|\s+[–—-]\s", FLAGS))
        verb_first = (
            rf"(?:(?<=[;.:]\s)|(?<=\n)|^)(?:\(?\w{{1,3}}[.)]\s+)?(?P<verb>{self.verb_first})(?!\w)"
            if self.verb_first
            else None
        )
        store("re_verb_first", re.compile(verb_first) if verb_first else None)
        store("re_main_clause", re.compile(_words(self.main_clause), FLAGS) if self.main_clause else None)
        store("re_comma_stop", re.compile(rf",\s*(?:{self.comma_stop.replace(' ', r'\s+')})(?!\w)", FLAGS))
        store("re_subject", re.compile(rf",\s*(?:{self.subject})(?!\w)", FLAGS))
        store("re_range_start", re.compile(rf"(?:{self.range_start})\s*$", FLAGS))


def _words(pattern: str) -> str:
    return rf"(?<![\w\-])(?:{pattern.replace(' ', r'\s+')})(?![\w])"


def make_value_pattern(
    number_words: str,
    units: str,
    months: str,
    currencies: str,
    percent: str,
    scales: str,
    unit_adjectives: str,
    date_joiner: str = "",
    measures: str = "",
) -> str:
    """
    Build :attr:`ClauseGrammar.value` for a language which writes numbers like 1.234,56.

    All arguments are alternations of words. ``scales`` are multipliers such as "millones" and ``date_joiner`` stands
    between the parts of a date ("de"). ``measures`` are units of the type "other" ("km", "Volt").
    """
    digits = (
        r"(?:\d{1,3}(?:[.\s'’]\d{3})+(?:,\d+|,-)?|\d+(?:[.,]\d+)?(?:,-|\s?[º°ª])?|_{2,}|\[[^\]\n]{0,20}\]|\.{4,}|…+)"
    )
    words = rf"(?:(?:{number_words})(?:\s+(?:e\s+|y\s+|und\s+)?(?:{number_words}))*)"
    number = (
        rf"(?:(?:{digits}|\b{words}\b)(?:\s*[-–]?\s*\(\s*(?:{digits}|[\p{{L}}\s-]{{2,60}})\s*(?:%|{percent})?\s*\))?"
        rf"(?:\s+(?:{scales})\b\.?)?)"
    )
    money = (
        rf"(?:(?:{currencies})\s*{digits}(?:\s+(?:{scales})\b\.?)?(?:\s*\([^()\n]{{2,120}}\))?"
        rf"|{number}\s*(?:de\s+)?(?:{currencies})(?!\w)(?:\s*\([^()\n]{{2,120}}\))?)"
    )
    share = rf"{number}\s*(?:{percent})(?!\w)(?:\s*\([^()\n]{{2,60}}\))?"
    joiner = rf"\s+(?:{date_joiner})\s+" if date_joiner else r"\s*"
    date = (
        rf"(?:\d{{1,2}}(?:\.|º|\.º|°)?{joiner}(?:{months})(?!\w)(?:(?:{joiner}|\s+(?:del\s+)?)\d{{4}})?"
        r"|\d{1,2}[./\-]\s?\d{1,2}[./\-]\s?\d{2,4}(?!\d)|\d{1,2}[./]\d{1,2}\.(?=\s\p{Ll}))"
    )
    clock = r"(?:\d{1,2}(?:\s?[:.h]\s?\d{2})?\s*(?:Uhr|horas(?=\s+(?:de|do)l?\s)|hs?\b)|\d{1,2}\s?:\s?\d{2}(?:\s*(?:Uhr|horas|h)\b)?)"
    duration = rf"(?:{number}\s*[-–]?\s*(?:(?:{unit_adjectives})\s+){{0,2}}(?:{units})(?!\w)(?:\s+(?:{unit_adjectives})(?!\w))*)"
    other = rf"(?:{clock}" + (rf"|{number}\s*(?:{measures})(?!\w)" if measures else "") + ")"
    return (
        rf"(?P<money>{money})|(?P<percent>{share})|(?P<date>{date})|(?P<other>{other})"
        rf"|(?P<duration>{duration})|(?P<number>{number})(?!\w)"
    )


def iter_sentences(text: str, grammar: ClauseGrammar) -> Generator[Span]:
    """Yield the bounds of the sentences. A blank line ends a sentence only when the next line starts a new one."""
    start = 0
    for match in re.finditer(r"[.!?]|\n[^\S\n]*\n\s*|(?<!\s)\s*[-–_]{6,}\s*|\n(?=§+\s*\d+[a-z]?\b)", text):
        end = match.end()
        if end <= start:
            continue
        if match[0] == ".":
            if not is_sentence_end(text, match.start(), grammar.re_abbreviation):
                continue
        elif "§" in text[end : end + 1]:
            pass
        elif match[0].isspace() and not re.match(r"[\"“„«(\[•\-–]*(?:\p{Lu}|\d|\p{Ll}{1,4}\))", text[end : end + 8]):
            continue
        elif match[0].isspace() and grammar.verb_second:
            # nouns have capitals too, so a line which ends within a phrase decides
            if re.search(r"(?:^|\s)\p{Ll}+,?$", text[max(start, match.start() - 30) : match.start()]):
                continue
        if text[start:end].strip():
            yield _strip_left(text, start, end)
        start = end
    if text[start:].strip():
        yield _strip_left(text, start, len(text))


def _strip_left(text: str, start: int, end: int) -> Span:
    return end - len(text[start:end].lstrip()), end


# ---------------------------------------------------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------------------------------------------------
def get_condition_annotations(text: str, grammar: ClauseGrammar) -> Generator[ConditionAnnotation]:
    """
    Find what a duty, right or statement depends on, what is excepted from it and what overrides it.

    :return: annotations in text order. ``condition`` is the cue in lower case, ``clause`` what it introduces and
             ``governed`` what depends on it. ``pre`` and ``post`` reach to the neighbouring cues or to the bounds of the
             sentence, ``coords`` cover ``pre`` and the cue.
    """
    for sentence in iter_sentences(text, grammar):
        triggers = list(_iter_condition_cues(text, sentence, grammar))
        cursor = sentence[0]
        for i, (span, kind, noun) in enumerate(triggers):
            following = triggers[i + 1][0][0] if i + 1 < len(triggers) else sentence[1]
            leading = _is_leading(text, sentence[0], span[0])
            clause = _find_clause(text, span[1], sentence[1], leading, noun, grammar)
            governed = _find_governed(text, sentence, span, clause, leading, grammar)
            pre = strip_span(text, cursor, span[0])
            yield ConditionAnnotation(
                coords=(pre[0] if pre else span[0], span[1]),
                locale=grammar.language,
                condition=" ".join(text[slice(*span)].lower().split()),
                pre=text[cursor : span[0]].strip(),
                post=text[span[1] : following].strip(),
                kind=kind,
                cue_coords=span,
                clause=text[slice(*clause)] if clause else None,
                clause_coords=clause,
                governed=text[slice(*governed)] if governed else None,
                governed_coords=governed,
            )
            cursor = span[1]


def _iter_condition_cues(text: str, sentence: Span, grammar: ClauseGrammar) -> Generator[tuple[Span, str, bool]]:
    found = []
    for match in grammar.re_any_condition.finditer(text, *sentence):
        cue = next(
            (c for c, p in grammar.re_conditions if (m := p.match(text, match.start())) and m[0] == match[0]), None
        )
        if cue:
            found.append((match.span(), cue.kind, cue.noun))
    if grammar.re_verb_first:
        for verb in grammar.re_verb_first.finditer(text, *sentence):
            # "Kommt der Mieter in Verzug, kann ...": without the second verb it is a question or a list
            if _find_main_clause(text, verb.end(), sentence[1], grammar) is not None:
                found.append((verb.span("verb"), "condition", False))
    yield from sorted(found)


def _is_leading(text: str, sentence_start: int, start: int) -> bool:
    before = text[sentence_start:start]
    if text[start].isupper() and not text[start : start + 2].isupper():
        return True
    if len(before) > 200:  # far from the start of the sentence
        return bool(re.search(r"[;:.)\n]\s*$", before[-20:]))
    while marker := RE_LIST_MARKER.match(before):
        before = before[marker.end() :]
    return not before.strip() or bool(re.search(r"[;:.)\n]\s*$|^[^.;:,]{0,60}[.:–—]\s*$", before))


def _find_main_clause(text: str, start: int, stop: int, grammar: ClauseGrammar) -> int | None:
    """:return: the comma after a leading condition, where the main clause goes on"""
    first = None
    for position, kind in iter_breaks(text, start, stop, grammar.re_abbreviation):
        if kind != ",":
            if grammar.re_main_clause and first is None:
                early = grammar.re_main_clause.search(text, start + 1, position)
                return early.start() if early else None
            return first
        after = re.compile(r",\s*").match(text, position)
        if grammar.re_main_clause and (early := grammar.re_main_clause.search(text, start + 1, position)):
            # "unless agreed otherwise, all information given by one party shall ...": the subject starts at the comma
            subject = text.rfind(",", start + 1, early.start())
            if subject > 0 and not text[subject + 1 : early.start()].strip():
                subject = text.rfind(",", start + 1, subject)
            if subject > 0 and grammar.re_subject.match(text, subject):
                return subject
            return early.start()
        if grammar.verb_second:
            if after and grammar.re_verb.match(text, after.end()):
                return position
            continue
        # the main clause has a verb before its next comma
        verb = grammar.re_verb.search(text, after.end(), min(stop, position + 160))
        if verb and "," not in text[after.end() : verb.start()]:
            return position
        first = position if first is None else first
    return first


def _find_clause(text: str, start: int, stop: int, leading: bool, noun: bool, grammar: ClauseGrammar) -> Span | None:
    if leading and (main := _find_main_clause(text, start, stop, grammar)) is not None:
        return strip_span(text, start, main)
    end = start
    listed = False
    for end, kind in iter_breaks(text, start, stop, grammar.re_abbreviation):
        if kind == ":" and not noun:
            listed = True
        if not text[start:end].strip(" ,:\n"):
            continue
        if kind == ",":
            if (
                noun
                or grammar.re_comma_stop.match(text, end)
                or _ends_with_verb(text, start, end, grammar)
                or grammar.re_any_condition.match(text, re.compile(r",\s*(?:\p{L}{1,3}\s+)?").match(text, end).end())
            ):
                break
        elif kind == ":":
            if noun:
                break
        elif kind == "\n":
            following = _strip_left(text, end, stop)[0]
            if not (listed or text[end - 1] == ",") or not RE_LIST_MARKER.match(text, following, stop):
                # text copied from a PDF has blank lines within sentences
                if following >= stop or not text[following].islower():
                    break
        elif kind != ";" or not listed:
            break
    if noun:
        verb = grammar.re_verb.search(text, start + 1, end)
        aside = text.find(" (", start + 1, end)
        end = min(end, verb.start() if verb else end, aside if aside > 0 else end)
        if grammar.verb_second:
            end = _drop_predicate(text, start, end)
    return strip_span(text, start, end)


def _drop_predicate(text: str, start: int, end: int) -> int:
    """:return: the end of a German noun phrase: nouns have capitals, so small words at the end belong to the verb"""
    if match := re.search(r"(?<=\s(?:\p{Lu}[\w-]*|\d+))(?:\s+\p{Ll}+){1,3}\s*$", text[start - 1 : end]):
        return start - 1 + match.start()
    return end


def _ends_with_verb(text: str, start: int, end: int, grammar: ClauseGrammar) -> bool:
    """:return: whether a German subordinate clause is complete, because its verb stands last"""
    if not grammar.verb_second:
        return False
    last = text[start:end].split()[-1]
    return last[0].islower() and bool(grammar.re_verb.fullmatch(last) or re.search(r"(?:en|t|ern|eln)$", last))


def _find_governed(
    text: str, sentence: Span, cue: Span, clause: Span | None, leading: bool, grammar: ClauseGrammar
) -> Span | None:
    if leading and clause:
        end = clause[1]
        for end, kind in iter_breaks(text, clause[1], sentence[1], grammar.re_abbreviation):
            if kind in ";.)$\n" and text[clause[1] : end].strip(" ,"):
                break
        if span := strip_span(text, clause[1], end):
            return span
    start = max(sentence[0], text.rfind(";", sentence[0], cue[0]) + 1)
    while marker := RE_LIST_MARKER.match(text, start, cue[0]):
        start = marker.end()
    return strip_span(text, start, cue[0])


# ---------------------------------------------------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------------------------------------------------
VALUE_TYPES = ("money", "percent", "date", "other", "duration", "number")
# cues of time limit an event as well as a value: "before the delivery"
EVENT = "event"
# comparisons may name what they compare with: "less than the market value"
PHRASE = "phrase"
# what a number counts
RE_COUNTED = re.compile(r"\s+\p{L}{3,}")


def get_constraint_annotations(text: str, grammar: ClauseGrammar) -> Generator[ConstraintAnnotation]:
    """
    Find the limits on quantities, times and values.

    :return: annotations in text order. ``constraint`` is the cue in lower case, ``operator`` and ``value`` say what the
             limit is. ``pre`` and ``post`` reach to the neighbouring cues or to the bounds of the sentence, ``coords``
             cover ``pre`` and the cue.
    """
    for sentence in iter_sentences(text, grammar):
        limits = []
        for match in grammar.re_any_limit.finditer(text, *sentence):
            for cue, pattern in grammar.re_limits:
                own = pattern.match(text, match.start())
                if own and (limit := _find_limit(text, own.span(), cue, sentence, grammar)):
                    if limits and limits[-1][2] == limit[0]:
                        break  # "limited to at most ten"
                    # "within ten days after receipt" is one limit
                    if not (
                        limits and limit[1] == EVENT and _continues(text, limits[-1][2][1], match.start(), grammar)
                    ):
                        limits.append((own.span(), cue.operator, limit[0], limit[1]))
                    break
        cursor = sentence[0]
        for i, (span, operator, value, value_type) in enumerate(limits):
            following = limits[i + 1][0][0] if i + 1 < len(limits) else sentence[1]
            pre = strip_span(text, cursor, span[0])
            yield ConstraintAnnotation(
                coords=(pre[0] if pre else span[0], span[1]),
                locale=grammar.language,
                constraint=" ".join(text[slice(*span)].lower().split()),
                pre=text[cursor : span[0]].strip().lower(),
                post=text[span[1] : following].strip().lower(),
                cue_coords=span,
                operator=operator,
                value=text[slice(*value)],
                value_coords=value,
                value_type=value_type,
            )
            cursor = span[1]


def _continues(text: str, last_value: int, cue: int, grammar: ClauseGrammar) -> bool:
    """:return: whether an event says when a period starts or ends, "at least 10 days before the closing\""""
    if not text[last_value:cue].strip(" ,\n"):
        return True
    period = grammar.re_value_before.search(text, max(last_value, cue - 60), cue)
    return bool(period and period["duration"])


def _find_limit(
    text: str, span: Span, cue: LimitCue, sentence: Span, grammar: ClauseGrammar
) -> tuple[Span, str] | None:
    if cue.before:
        start = max(sentence[0], span[0] - 90)
        value = grammar.re_value_before.search(text, start, span[0])
        kind = next(name for name in VALUE_TYPES if value.groupdict().get(name)) if value else ""
        return (value.span(kind), kind) if value and (not cue.values or kind in cue.values) else None
    lead = grammar.re_lead.match(text, span[1], sentence[1])
    for start in dict.fromkeys((lead.end(), _skip_space(text, span[1], " ,\n"))):
        value = grammar.re_value.match(text, start, sentence[1])
        if value:
            kind = next(name for name in VALUE_TYPES if value.groupdict().get(name))
            if cue.values and kind not in cue.values:
                return None
            if kind == "date" and grammar.re_range_start.search(text, max(sentence[0], span[0] - 60), span[0]):
                return None  # the end of a period, not a deadline
            if kind == "number" and (counted := RE_COUNTED.match(text, value.end(), sentence[1])):
                if not grammar.re_event_stop.match(text, value.end()):
                    return (value.start(), counted.end()), kind
            return value.span(), kind
    if EVENT not in cue.values and PHRASE not in cue.values:
        return None
    start = _skip_space(text, span[1])
    end = start
    for end, _ in iter_breaks(text, start, min(sentence[1], start + 240), grammar.re_abbreviation):
        if text[start:end].strip():
            break
    stop = grammar.re_event_stop.search(text, start + 1, end)
    end = stop.start() if stop else end
    event = strip_span(text, start, _drop_predicate(text, start, end) if grammar.verb_second else end)
    return (event, EVENT if EVENT in cue.values else "other") if event else None


def _skip_space(text: str, start: int, extra: str = "") -> int:
    while start < len(text) and (text[start].isspace() or text[start] in extra):
        start += 1
    return start
