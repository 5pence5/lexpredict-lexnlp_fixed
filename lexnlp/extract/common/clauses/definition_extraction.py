"""Definitions in any language which has a :class:`DefinitionGrammar`: the term, what it means and how it is defined."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from dataclasses import dataclass, field

import regex as re

from lexnlp.extract.common.annotations.definition_annotation import DefinitionAnnotation
from lexnlp.extract.en.clause_spans import RE_LIST_MARKER, RE_OPEN_END, is_sentence_end, iter_breaks, strip_span
from lexnlp.extract.en.definition_structure import KIND_INLINE, KIND_MEANS, KIND_REFERENCE, DefinitionSpan

Span = tuple[int, int]
FLAGS = re.IGNORECASE | re.UNICODE

# German marks open low or point inwards, Spanish and Portuguese ones point outwards
QUOTED = (
    r"(?:[\"“”„«»]|''|``)\s*(?P<term>[^\s\"“”„«»()][^\"“”„«»\n]{0,90}(?:\n(?!\s*\n)[^\"“”„«»\n]{1,80})?)(?:[\"“”»«]|'')"
)
CAP_WORD = r"\p{Lu}[\p{L}\d&/\-]*"
RE_BRACKETED_NAME = re.compile(rf"\(\s*(?P<term>{CAP_WORD}(?:\s+{CAP_WORD}){{0,3}})\s*\)")
ENTRY_START = (
    r"(?:(?:^|\n)[^\S\n]*|(?<=[.;:]\s)\s*)(?:(?:\(\w{1,5}\)|\w{1,6}(?:\.\d+)*[.)]|\d+(?:\.\d+)+|[•\-–]"
    r"|(?:Art(?:\.|[ií]culo|igo|ikel)?|§)\s*\d+[\p{L}\d.°º]*(?:\s*[\-–])?)\s*)?"
)
# the number or letter of an entry, a dash or nothing
ENTRY_MARKER = r"(?:(?:\(\w{1,5}\)|[IVXLC]+\s*[\-–—](?=\s)|\w{1,6}(?:\.\d+)*[.)]|\d+(?:\.\d+)+|[•\-–—❑])\s*)"
ENTRY_TERM = (
    r"(?P<term>\p{Lu}[\p{L}\d&/\-.]*(?:\(\p{L}{1,3}\))?(?:[^\S\n]+[\p{L}\d&/\-]+(?:\(\p{L}{1,3}\))?){0,11})"
    r"(?:[^\S\n]+\([^()\n]{2,40}\))?"
)
RE_QUOTED_ENTRY = re.compile(
    rf"(?:^|\n|(?<=;)\s)[^\S\n]*(?P<marker>{ENTRY_MARKER})?{QUOTED}(?:\s*\([^()\n]{{1,80}}\)){{0,2}}\s*(?P<colon>[:—–-])?,?\s+(?=[\p{{L}}\d(])"
)
RE_GLOSSARY_ENTRY = re.compile(
    rf"(?:(?:^|\n)[^\S\n]*{ENTRY_MARKER}?|(?<=[.;]\s){ENTRY_MARKER}){ENTRY_TERM}"
    rf"(?P<mark>[^\S\n]?:|[^\S\n]+[—–-])\s+(?!{ENTRY_MARKER})"
    r"(?=[\p{L}\"“„«(\[])"
)
# "7. Service standards. Minimum levels of ...", or the meaning on a line of its own
RE_TITLE_ENTRY = re.compile(
    rf"(?:^|\n)[^\S\n]*(?:\d+(?:\.\d+)*[.)]?|\(?\p{{L}}\))[^\S\n]+{ENTRY_TERM}(?P<mark>\.[^\S\n]+|[^\S\n]*\n)\s*(?=\p{{Lu}})"
)
# "II - titular: the person ...", which only the words above the list tell from any other list
RE_LOWER_ENTRY = re.compile(
    rf"(?:^|\n)[^\S\n]*{ENTRY_MARKER}"
    r"(?P<term>\p{Ll}[\p{L}\d/\-]*(?:[^\S\n]+[\p{L}\d/\-]+){0,7})(?P<mark>:)\s+(?=[\p{L}\"“„«(])"
)
RE_EVERY = re.compile(r"(?:alle|jede[rs]?|sämtliche|tod[oa]s?|cualquier|quaisquer|qualquer)\b")
# "Article 47 ("Right to a remedy")" quotes a title
RE_NUMBERED_BEFORE = re.compile(
    r"(?:§|\b(?:Art\.|Artikel|Art[ií]culo|Artigo|Anhang|Anlage|Anexo|Ziffer))\s*\w{1,6}\s*$", re.IGNORECASE
)
RE_ENTITY = re.compile(
    r"(?<=[\p{L}\d.&)] )(?:GmbH|AG|SE|KGaA|(?:GmbH & Co\. )?KG|OHG|GbR|UG|e\.\s?V\.|S\.\s?A\.(?:\s?U\.|\s?de C\.\s?V\.)?|S\.\s?L\.(?:\s?U\.)?|SA|SL|SLU"
    r"|S\.\s?R\.\s?L\.|Ltda\.?|LTDA\.?|Lda\.?|S/A|EIRELI|SGPS|Ltd\.?|Inc\.?|B\.\s?V\.)(?=\s*(?:[,(–—-]|$|mit\b|con\b|com\b))"
)
RE_ENTITY_NAME = re.compile(
    r"(?:(?:\p{Lu}[\p{L}\d.&'’/\-]*|&|\d+|de|del|do|da|dos|das|y|e|und|für|für die|für den)\s+)+$"
)
RE_EARLIER_LABEL = re.compile(r"[\"”“»«]\s*(?:genannt|bezeichnet)?\s*\)?\s*,?\s*")
RE_ENTRY_MARKER = re.compile(r"\(?\w{1,6}[.)]\s")
RE_QUOTED_BEFORE = re.compile(rf"{QUOTED}\s*$")
RE_PARTY = re.compile(
    r"(?:^|\n)[^\S\n]*(?:zwischen|und|entre|e|y)[^\S\n]*:?[^\S\n]*\n\s*(?P<party>[^\n\"“”„«»]{3,120}?),?[^\S\n]*(?=\n)",
    re.IGNORECASE,
)
RE_BLANK = re.compile(r"\n[^\S\n]*\n\s*")


@dataclass(frozen=True)
class DefinitionGrammar:
    """
    What the search for definitions has to know about a language. All patterns ignore case, except in names.

    :param joiner: words between terms which are defined together ("o", "bzw.")
    :param article: determiners which may stand before a term or its meaning
    :param means: operators between a term and its meaning ("significa")
    :param bare_means: those which are clear enough after a term without quotation marks
    :param reference: operators which say that the meaning stands elsewhere
    :param inverted: patterns with a group ``term`` which is followed by the meaning ("se entiende por ...")
    :param named: patterns with a group ``term`` which stands after the meaning ("... gelten als Handgepäck")
    :param label: words which introduce a label ("en adelante", "nachfolgend")
    :param name_label: those after which the label may lack quotation marks ("conhecida como")
    :param not_label: words before a quoted text in brackets which make it something else ("titulado")
    :param plural_label: words which say that a label names several things together ("conjuntamente")
    :param boundary: words over which the noun phrase named by a label never reaches back
    :param small_words: words skipped when an acronym is compared with a name
    :param not_term: words which are no term, whatever their capitals
    :param either: "or" between two terms for the same thing
    :param copula: "is" and "are", which start the meaning of an entry or stand before it
    :param duty: verbs which show that a titled paragraph is a clause and not an entry of a glossary
    :param glossary_heading: words above a list of definitions
    :param abbreviation: matches at the end of a text whose last full stop does not end a sentence
    :param state: adjectives and participles which say what a thing is and name nothing ("nulo", "resuelto")
    :param compounds: names are single words, so "Flächennutzungsplan (FNP)" is an acronym too
    """

    language: str
    joiner: str
    article: str
    means: str
    bare_means: str
    reference: str
    inverted: tuple[str, ...]
    named: tuple[str, ...]
    label: str
    name_label: str
    not_label: str
    plural_label: str
    boundary: str
    small_words: str
    not_term: str
    either: str
    copula: str
    duty: str
    glossary_heading: str
    abbreviation: str
    state: str = "(?!)"
    compounds: bool = False
    re_abbreviation: re.Pattern = field(init=False)
    re_quoted_operator: re.Pattern = field(init=False)
    re_bare_operator: re.Pattern = field(init=False)
    re_inverted: tuple[re.Pattern, ...] = field(init=False)
    re_named: tuple[re.Pattern, ...] = field(init=False)
    re_brackets: re.Pattern = field(init=False)
    re_label: re.Pattern = field(init=False)
    re_name_label: re.Pattern = field(init=False)
    re_not_label: re.Pattern = field(init=False)
    re_plural_label: re.Pattern = field(init=False)
    re_boundary: re.Pattern = field(init=False)
    re_small_words: re.Pattern = field(init=False)
    re_not_term: re.Pattern = field(init=False)
    re_article: re.Pattern = field(init=False)
    re_either: re.Pattern = field(init=False)
    re_copula: re.Pattern = field(init=False)
    re_copula_entry: re.Pattern = field(init=False)
    re_duty: re.Pattern = field(init=False)
    re_glossary_heading: re.Pattern = field(init=False)
    re_state: re.Pattern = field(init=False)

    def __post_init__(self) -> None:
        def store(name: str, pattern: str, flags: int = FLAGS) -> None:
            object.__setattr__(self, name, re.compile(pattern, flags))

        def spaced(pattern: str) -> str:
            return pattern.replace(" ", r"\s+")

        article = rf"(?:(?:{self.article})\s+)?"
        terms = rf"{QUOTED}(?:\s*(?:[,;/]|\b(?:{spaced(self.joiner)})(?!\w))[\s,]*(?:(?:{spaced(self.joiner)}|{self.article})[\s,]+)*{QUOTED}){{0,20}}+"
        bare = rf"(?P<term>(?-i:{CAP_WORD})(?:\s+(?:(?-i:{CAP_WORD})|(?:{self.small_words})(?=\s))){{0,7}}?)"
        title = rf"(?P<term>(?-i:{CAP_WORD}(?:\s+(?:(?:{self.small_words}|{self.article})\s+){{0,2}}(?!N[ro]\.){CAP_WORD}){{0,8}}(?:\s+(?:Nr\.|[Nn]\.?º|No\.)\s?\d[\d/\-]*)?))"
        aside = r"(?:\s*\([^()\n]{1,80}\))?"
        operator = rf"(?:(?P<reference>{spaced(self.reference)})|(?P<means>MEANS))(?!\w)(?:\s+(?:a|al|ao|à)(?=[\s:]))?(?:\s*[:,])?"
        store("re_abbreviation", self.abbreviation, re.UNICODE)
        store(
            "re_quoted_operator",
            rf"{terms}{aside}\s*,?\s*(?:{operator.replace('MEANS', spaced(self.means))}|(?P<means>[:=](?=\s)|[—–](?=\s)))",
        )
        store(
            "re_bare_operator",
            rf"{ENTRY_START}{article}{bare}{aside}\s*,?\s+{operator.replace('MEANS', spaced(self.bare_means))}",
        )
        quoted_or_bare = rf"{article}(?:{QUOTED}|(?P<term>[\p{{L}}][\p{{L}}\d\-/]*(?:\s+[\p{{L}}\d\-/]+){{0,5}}?))"
        for name in ("inverted", "named"):
            patterns = tuple(re.compile(spaced(p).replace("TERM", quoted_or_bare), FLAGS) for p in getattr(self, name))
            object.__setattr__(self, f"re_{name}", patterns)
        filler = rf"(?:(?:{spaced(self.label)}|{self.article}|{spaced(self.joiner)})[\s,:]+)*"
        store("re_brackets", rf"\(\s*(?P<lead>[^()\"“”„«»]{{0,100}}?[,:]\s*)?{filler}{terms}[^()]{{0,80}}\)")
        store(
            "re_label",
            rf"(?:[,(–—-]\s*)?\b(?P<lead>(?:{spaced(self.label)})\b[^\"“”„«».;()]{{0,60}}?)\s*{terms}",
        )
        store(
            "re_name_label",
            rf"(?:[,(]\s*)?\b(?:{spaced(self.name_label)})\s*[,:]?\s+{article}{title}(?:\s+(?:{self.either})\s+{article}(?P<term>(?-i:\d+\.º\s+\p{{L}}+|{CAP_WORD})))?(?!\w)",
        )
        store("re_not_label", rf"(?<!\w)(?:{spaced(self.not_label)})(?!\w)")
        store("re_plural_label", rf"(?<!\w)(?:{spaced(self.plural_label)})(?!\w)")
        store(
            "re_boundary", rf"(?:(?<!\w)(?:{spaced(self.boundary)})(?!\w)|(?<!\d)[;:]|\n[^\S\n]*\n|\n[^\S\n]*[–•-])\s*"
        )
        store("re_small_words", rf"(?:{self.small_words}|{self.article})")
        store("re_not_term", rf"(?:{spaced(self.not_term)}|{self.article}|{self.small_words})")
        store("re_article", rf"(?:{self.article})(?!\w)\s*")
        store("re_either", rf"\s+(?:{self.either})\s+(?=(?-i:\p{{Lu}})|\d)|(?-i:(?<=\p{{Lu}}{{4}})/(?=\p{{Lu}}{{4}}))")
        store("re_copula", rf"(?:{spaced(self.copula)})(?!\w)")
        store(
            "re_copula_entry",
            rf"(?:^|\n)[^\S\n]*{ENTRY_MARKER}(?!{article}\b(?:{self.article})\b){ENTRY_TERM}\s+(?:{spaced(self.copula)})(?!\w)",
        )
        store("re_duty", rf"(?<!\w)(?:{spaced(self.duty)})(?!\w)")
        store("re_glossary_heading", spaced(self.glossary_heading))
        store("re_state", rf"(?:{spaced(self.state)})")


def get_definition_annotations(
    text: str, grammar: DefinitionGrammar, language: str | None = None
) -> Generator[DefinitionAnnotation]:
    """
    Find the definitions of a document.

    :return: one annotation for every place where a term is defined, in text order. ``coords`` cover the term without
             its quotation marks, ``text`` covers the term and its meaning.
    """
    for item in find_definition_spans(text, grammar):
        places = [item.term_span, *([item.meaning_span] if item.meaning_span else [])]
        start = min(p[0] for p in places)
        if text[start - 1 : start] in tuple('"“”„«»'):
            start -= 1
        end = max(p[1] for p in places)
        if end == item.term_span[1] and text[end : end + 1] in tuple('"“”„«»'):
            end += 1
        yield DefinitionAnnotation(
            coords=item.term_span,
            locale=language or grammar.language,
            name=item.term,
            text=text[start:end],
            kind=item.kind,
            definition=text[slice(*item.meaning_span)] if item.meaning_span else None,
            definition_coords=item.meaning_span,
            aliases=item.aliases,
        )


def find_definition_spans(text: str, grammar: DefinitionGrammar) -> list[DefinitionSpan]:
    """:return: the definitions of the text in the order of their terms"""
    found: dict[Span, DefinitionSpan] = {}
    taken = bytearray(len(text))
    for source in (_iter_inverted, _iter_operators, _iter_glossary, _iter_labels, _iter_acronyms):
        for item in source(text, grammar):
            start, end = item.term_span
            if not any(taken[start:end]):
                found[item.term_span] = item
                taken[start:end] = b"\1" * (end - start)
    return [found[span] for span in sorted(found)]


# ---------------------------------------------------------------------------------------------------------------------
# The meaning follows the term
# ---------------------------------------------------------------------------------------------------------------------
def _get_terms(match: re.Match, grammar: DefinitionGrammar) -> list[tuple[str, Span]]:
    terms = []
    for start, end in match.spans("term"):
        span = strip_span(match.string, start, end)
        if not span:
            continue
        if re.search(r"\.\p{Lu}$", match.string[span[0] : span[1]]) and match.string[span[1] : span[1] + 1] == ".":
            span = (span[0], span[1] + 1)
        # "the Concession or CONCESSION AREA" gives two names
        cuts = [cut.span() for cut in grammar.re_either.finditer(match.string, *span)]
        for first, last in zip([span[0], *(c[1] for c in cuts)], [*(c[0] for c in cuts), span[1]], strict=True):
            name = " ".join(match.string[first:last].split())
            if _is_term(name, grammar):
                terms.append((name, (first, last)))
    return terms


def _is_term(name: str, grammar: DefinitionGrammar) -> bool:
    if name[-1] in "!?…" or _has_no_word(name) or re.fullmatch(r"[IVXLC]+", name):
        return False
    words = name.split()
    return not (
        grammar.re_not_term.fullmatch(name)
        or (grammar.re_not_term.fullmatch(words[0]) and not grammar.re_article.match(name))
        or grammar.re_small_words.fullmatch(words[-1])
    )


def _has_no_word(name: str) -> bool:
    return sum(char.isalpha() for char in name) < 2 and not re.fullmatch(r"\p{Lu}\d{1,2}", name)


def _iter_operators(text: str, grammar: DefinitionGrammar) -> Generator[DefinitionSpan]:
    for pattern in (grammar.re_quoted_operator, grammar.re_bare_operator):
        for match in pattern.finditer(text):
            kind = KIND_REFERENCE if match["reference"] else KIND_MEANS
            meaning = _find_meaning(text, match.end(), grammar)
            if meaning:
                yield from _make(
                    _get_terms(match, grammar),
                    kind,
                    meaning,
                    match.span("reference" if match["reference"] else "means"),
                )


def _iter_inverted(text: str, grammar: DefinitionGrammar) -> Generator[DefinitionSpan]:
    for pattern in grammar.re_inverted:
        for match in pattern.finditer(text):
            term = match["term"]
            if grammar.re_state.fullmatch(term) and term.islower() and text[match.end("term")] not in "\"”“»«'":
                continue  # "se considerará resuelto el contrato"
            if meaning := _find_meaning(text, match.end(), grammar):
                yield from _make(_get_terms(match, grammar), KIND_MEANS, meaning)
    for pattern in grammar.re_named:
        for match in pattern.finditer(text):
            start = _find_sentence_start(text, match.start(), grammar)
            yield from _make(_get_terms(match, grammar), KIND_INLINE, strip_span(text, start, match.start()))


def _iter_glossary(text: str, grammar: DefinitionGrammar) -> Generator[DefinitionSpan]:
    """Entries such as ``b) Plant — the building`` count only among others which look the same."""
    for pattern, is_glossary in (
        (
            RE_QUOTED_ENTRY,
            lambda run: (
                (len(run) >= 2 and sum(bool(m["marker"] or m["colon"]) for m in run) * 2 > len(run))
                or (len(run) == 1 and run[0]["marker"] and RE_EVERY.match(text, run[0].end()))
            ),
        ),
        (RE_LOWER_ENTRY, lambda run: bool(run) and _follows_heading(text, run[0], grammar)),
        (RE_GLOSSARY_ENTRY, lambda run: _is_glossary(text, run, grammar)),
        (RE_TITLE_ENTRY, lambda run: _is_glossary(text, run, grammar)),
        (grammar.re_copula_entry, lambda run: len({match["term"].lower() for match in run}) >= 3),
    ):
        run: list[re.Match] = []
        for match in [*pattern.finditer(text), None]:
            if match and (not run or (_get_mark(match) == _get_mark(run[-1]) and match.start() - run[-1].end() < 1500)):
                run.append(match)
                continue
            if is_glossary(run):
                for i, entry in enumerate(run):
                    stop = run[i + 1].start() if i + 1 < len(run) else len(text)
                    if meaning := _find_meaning(text, entry.end(), grammar, stop):
                        yield from _make(_get_terms(entry, grammar), KIND_MEANS, meaning)
            run = [match] if match else []


def _get_mark(match: re.Match) -> str:
    return (match.groupdict().get("mark") or "").strip()


def _is_glossary(text: str, run: list[re.Match], grammar: DefinitionGrammar) -> bool:
    """Clauses with titles, ``4. Rent: The tenant shall pay``, and forms, ``Name: Acme``, look much like a glossary."""
    if len(run) < 3:
        return len(run) == 2 and _follows_heading(text, run[0], grammar)
    openings = [text[match.end() : match.end() + 60] for match in run]
    duties = sum(bool(grammar.re_duty.search(re.split(r"[,;(]|\bque\b", opening)[0])) for opening in openings)
    if duties * 4 > len(run):
        return False
    if grammar.re_glossary_heading.search(text, max(0, run[0].start() - 400), run[0].start()):
        return True
    explained = sum(bool(grammar.re_article.match(o) or grammar.re_copula.match(o)) for o in openings)
    return explained * 3 >= len(run)


def _follows_heading(text: str, entry: re.Match, grammar: DefinitionGrammar) -> bool:
    """:return: whether the entry stands right below words such as "se entiende por:\""""
    before = text[max(0, entry.start() - 60) : entry.start()].rstrip()
    return before.endswith(":") and bool(grammar.re_glossary_heading.search(before))


def _make(
    terms: list[tuple[str, Span]], kind: str, meaning: Span | None, operator: Span | None = None
) -> Generator[DefinitionSpan]:
    for term, span in terms:
        yield DefinitionSpan(term, span, kind, meaning, operator, None, tuple(t for t, _ in terms if t != term))


def _find_meaning(text: str, start: int, grammar: DefinitionGrammar, stop: int | None = None) -> Span | None:
    """:return: the rest of the sentence, or of the entry in a list which ends with a semicolon"""
    end = start
    for end, kind in iter_breaks(text, start, len(text) if stop is None else stop, grammar.re_abbreviation):
        if kind in ".)$":
            break
        before = text[start:end].strip()
        listed = bool(RE_ENTRY_MARKER.match(before)) or ":" in before
        if kind == ";" and re.match(r";\s*(?:\n|$|(?:[eyo]|und|oder|ou)\s*\n)", text[end : end + 12]) and not listed:
            break
        if kind == "\n" and before:
            following = RE_BLANK.match(text, end)
            if listed and following and before[-1] in ";:," and RE_ENTRY_MARKER.match(text, following.end()):
                continue  # "...: i) the program; ii) its parts"
            if not following or following.end() >= len(text) or RE_ENTRY_MARKER.match(text, following.end()):
                break
            if not RE_OPEN_END.search(before[-8:]) and not text[following.end()].islower():
                break
    return strip_span(text, start, end)


# ---------------------------------------------------------------------------------------------------------------------
# The term is a label for the words before it
# ---------------------------------------------------------------------------------------------------------------------
def _iter_labels(text: str, grammar: DefinitionGrammar) -> Generator[DefinitionSpan]:
    for pattern in (grammar.re_brackets, grammar.re_label, grammar.re_name_label):
        for match in pattern.finditer(text):
            lead = text[max(0, match.start() - 14) : match.start("term")]
            if grammar.re_not_label.search(lead):
                continue
            if re.match(r"\(\s*[\"“„«]", match[0]) and RE_NUMBERED_BEFORE.search(text[: match.start()][-20:]):
                continue
            terms = _get_terms(match, grammar)
            if terms:
                plural = bool(grammar.re_plural_label.search(text, match.start(), match.end()))
                yield from _make(
                    terms, KIND_INLINE, _find_named_phrase(text, match.start(), terms[0][0], plural, grammar)
                )
    for match in RE_BRACKETED_NAME.finditer(text):
        # a name in brackets is a label when the document goes on to use it
        name = rf"(?<![\w(\-]){re.escape(match['term'])}(?![\w)\-])"
        used = re.search(name, text[match.end() :])
        if (
            len(match["term"]) > 4
            and used
            and text.count(match[0]) == 1
            and text[: match.start()].rstrip()[-1:].isalpha()
        ):
            phrase = _find_named_phrase(text, match.start(), match["term"], False, grammar)
            yield from _make(_get_terms(match, grammar), KIND_INLINE, phrase)


def _iter_acronyms(text: str, grammar: DefinitionGrammar) -> Generator[DefinitionSpan]:
    for match in re.finditer(
        r"(?:\(\s*|\s[-–—]\s)(?P<term>\p{Lu}[\p{Lu}\p{Ll}.&/\-]{1,9}(?:\s(?:19|20)\d\d(?=\)))?)(?=\s*\)|[\s,;.])", text
    ):
        if match[0][0] == "(" and not re.match(r"\s*\)", text[match.end() :]):
            continue
        letters = re.sub(r"\s\d+$", "", match["term"])  # "AWG 2002"
        if sum(char.isupper() for char in letters) < 2:
            continue
        end = strip_span(text, max(0, match.start() - 160), match.start())
        start = _find_acronym(letters, text[slice(*end)], grammar) if end else None
        if start is None and end and letters.isupper() and (quoted := RE_QUOTED_BEFORE.search(text, *end)):
            start = quoted.start("term") - end[0]
            end = (end[0], quoted.end("term"))
        if start is None and letters.isupper() and 3 <= len(letters) <= 6:
            start = _find_loose_acronym(letters, text[slice(*end)], grammar) if end else None
        if start is not None:
            yield from _make(_get_terms(match, grammar), KIND_INLINE, (end[0] + start, end[1]))


def _find_acronym(acronym: str, phrase: str, grammar: DefinitionGrammar) -> int | None:
    """:return: the first word of the name which the letters abbreviate"""
    letters = "".join(char for char in acronym if char.isalpha())
    words = list(re.finditer(r"\p{L}[\p{L}'’\-]*", phrase))
    if not words:
        return None
    # nothing but small words may stand between the letters: "Banco de España", "Agência Nacional do Petróleo"
    for first in range(len(words) - 1, max(-1, len(words) - len(letters) - 7), -1):
        if not words[first][0][0].isupper() or words[first][0][0] != letters[0].upper():
            continue
        reached = {0}  # how many letters the words so far may stand for
        for word in words[first:]:
            small = bool(grammar.re_small_words.fullmatch(word[0]))
            taken = {
                i + 1
                for i in reached
                if i < len(letters)
                and word[0][0].upper() == letters[i].upper()
                and (small or word[0][0].isupper() or letters[i].islower())
            }
            reached = taken | reached if small else taken
        if len(letters) in reached:
            return words[first].start()
    if grammar.compounds and acronym.isupper():
        # "Flächennutzungsplan (FNP)": the letters stand in the word itself, mostly where its parts start
        last = words[-1]
        pattern = letters[0] + "".join(rf"\p{{Ll}}{{2,}}?{letter.lower()}" for letter in letters[1:])
        if last[0][0].isupper() and re.match(pattern, last[0]):
            return last.start()
    return None


def _find_loose_acronym(acronym: str, phrase: str, grammar: DefinitionGrammar) -> int | None:
    """:return: the start of the name before a dash when it has half of the letters: "Seguridade Social - INSS\""""
    name = re.search(rf"{CAP_WORD}(?:\s+(?:(?:{grammar.small_words})\s+){{0,2}}{CAP_WORD})+$", phrase)
    if not name:
        return None
    i = shared = 0
    for initial in re.findall(r"(?<!\p{L})\p{Lu}", name[0]):
        if (at := acronym.find(initial, i)) >= 0:
            i, shared = at + 1, shared + 1
    return name.start() if shared >= 2 and shared * 2 >= len(acronym) else None


def _find_sentence_start(text: str, position: int, grammar: DefinitionGrammar) -> int:
    start = max(0, position - 1500)
    for match in re.finditer(r"\.(?=[\s\"”»)])|\n[^\S\n]*\n\s*", text[start:position]):
        at = max(0, position - 1500) + match.start()
        if match[0] != "." or (is_sentence_end(text, at, grammar.re_abbreviation) and text[at + 1 : position].strip()):
            start = max(0, position - 1500) + match.end()
    while text[start : start + 1].isspace():
        start += 1
    if marker := re.compile(rf"{RE_LIST_MARKER.pattern}|\(\w{{1,3}}\)").match(text, start, position):
        start = marker.end()
    return start


def _find_named_phrase(text: str, position: int, term: str, plural: bool, grammar: DefinitionGrammar) -> Span | None:
    """:return: the noun phrase which ends before a label"""
    end = position
    while end > 0 and (text[end - 1].isspace() or text[end - 1] in ",.(–—-•"):
        if text[end - 1] == "." and re.search(
            r"(?:\b\p{Lu}|\b(?:Ltda|Lda|Ltd|Inc|Cía|Cia))\.$", text[max(0, end - 6) : end]
        ):
            break
        end -= 1
    if party := _find_party(text, end):
        return party
    start = _find_sentence_start(text, end, grammar)
    phrase = text[start:end]
    acronym = _find_acronym(term, phrase, grammar) if term.isupper() and " " not in term else None
    if acronym is not None:
        return strip_span(text, start + acronym, end)
    # what has a label of its own is not named again
    skip = 0
    for earlier in [*RE_EARLIER_LABEL.finditer(phrase), *grammar.re_name_label.finditer(phrase)]:
        if earlier.end() < len(phrase) and (
            earlier.re is not RE_EARLIER_LABEL or grammar.re_label.search(phrase, 0, earlier.end())
        ):
            skip = max(skip, earlier.end())
    if joined := re.compile(rf"(?:(?:{grammar.joiner})\s+)+", FLAGS).match(phrase, skip):
        skip = joined.end()
    if skip and not plural:
        start += skip
        phrase = phrase[skip:]
    # "the Law No. 5 (as amended by ...)": brackets belong to the phrase, but nothing in them starts it
    flat = re.sub(r"\([^()]*\)", lambda match: "_" * len(match[0]), phrase)
    for match in grammar.re_boundary.finditer(flat):
        if match.end() == len(flat) and match.start() > 0:  # "the parties | are"
            flat = flat[: match.start()]
            end = start + len(flat)
    if plural and re.search(rf"(?<!\w)(?:{grammar.joiner})(?!\w)", flat):
        lead = re.match(rf"(?:(?:{grammar.label.replace(' ', r'\s+')})[\s,]+)*", flat, FLAGS)
        return strip_span(text, start + lead.end(), end)
    for entity in reversed(list(RE_ENTITY.finditer(flat))):
        if name := RE_ENTITY_NAME.search(flat, 0, entity.start()):
            lead = re.match(rf"(?:(?:{grammar.joiner}|{grammar.article})\s+)+", name[0], FLAGS)
            return strip_span(text, start + name.start() + (lead.end() if lead else 0), end)
    begin = 0
    for match in grammar.re_boundary.finditer(flat):
        if match.end() < len(flat):
            begin = match.end()
    # a repeated word shows the head: "las condiciones generales presentes (las «Condiciones Generales»)"
    head = re.escape(term.split()[0].lower()[:6])
    heads = [match.start() for match in re.finditer(rf"\b{head}", flat.lower())]
    if heads:
        begin = next((at for at in heads if at >= begin), heads[-1])
    elif term.isupper() and " " not in term:
        begin = _find_initial(term, flat, begin)
    return strip_span(text, start + begin, end)


def _find_party(text: str, end: int) -> Span | None:
    """:return: the first line of a party's block at the top of a contract, where a label follows the address"""
    lines = None
    for lines in RE_PARTY.finditer(text, max(0, end - 500), end):
        pass
    if not lines or re.search(r"[\"“”„«».]\s*\n", text[lines.end("party") : end]):
        return None
    return strip_span(text, *lines.span("party"))


def _find_initial(acronym: str, phrase: str, begin: int) -> int:
    """:return: where a name starts of which an acronym takes only some words, or ``begin``"""
    for first in reversed(list(re.finditer(rf"\b{re.escape(acronym[0])}\p{{L}}+", phrase))):
        initials = "".join(re.findall(r"\b\p{Lu}", phrase[first.start() :]))
        if re.match(".*?".join(map(re.escape, acronym)), initials):
            return first.start()
    return begin
