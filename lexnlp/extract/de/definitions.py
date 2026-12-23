"""Definition extraction for German.

The annotation covers the defined term without its quotes, ``name`` is the term, and ``text`` is the sentence it is
defined in. Found are

* names given in passing: "(nachfolgend „Verkäufer“ genannt)", "(im Folgenden: Rahmenbeschluss)", "– nachstehend
  Auftragnehmer genannt –", "(die „Parteien“)";
* quoted terms with an explanation: "„Arbeitstag“ bedeutet jeden Tag ...", "Als „Mangel“ gilt ...", "Unter „Wartung“
  verstehen die Parteien ...", "„personenbezogene Daten“ alle Informationen ...";
* the definitions of statutes: "Vermögensgegenstände im Sinne dieses Gesetzes sind ...", "ist Diensteanbieter jede
  natürliche oder juristische Person ...", "Verbraucher ist jede natürliche Person, die ...";
* abbreviations behind the words they stand for: "Bundesamt für Justiz (BfJ)".

A sentence that merely says something about a thing ("Der Vertrag ist nichtig", "Gerichtsstand ist Berlin") is not a
definition.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.definition_annotation import DefinitionAnnotation
from lexnlp.extract.common.numbers.currency_data import ACTIVE_CODES, WITHDRAWN_CODES

_FLAGS = re.IGNORECASE | re.VERBOSE

_QUOTED_RE = re.compile(
    r"""
    „(?P<term>[^„“”"«»]{1,100}+)[“”"]
    | »(?P<term>[^„“”"«»]{1,100}+)«
    | «(?P<term>[^„“”"«»]{1,100}+)»
    | “(?P<term>[^„“”"«»]{1,100}+)[”“]
    | "(?P<term>[^„“”"«»]{1,100}+)"
    """,
    re.VERBOSE,
)

_CUE = r"""(?<!\w)(?:
    nachfolgend|nachstehend|folgend|fortan|künftig|hiernach|hierin|kurz|abgekürzt|zusammenfassend
    |im\s+(?:folgenden|nachfolgenden|nachstehenden|weiteren)(?:\s+text)?
    |in\s+(?:der|weiterer)\s+folge|in\s+diesem\s+(?:vertrag|dokument)
    )(?!\w)"""
_FILL = r"""(?:[\s,:–-]|(?<!\w)(?:
    der|die|das|den|dem|des|eine?[nmrs]?|als|auch|nur|kurz|oder|und|sowie|gemeinsam|gemeinschaftlich|zusammen|einzeln
    |jeweils|je|insgesamt|beide|alle|einheitlich|gemeinschaftlich|genannt|bezeichnet|abgekürzt|vertrag|nachfolgend|nachstehend
    )(?!\w))"""
_NAMED = r"(?:genannt|bezeichnet|definiert|abgekürzt)(?!\w)"

_CUE_BEFORE_RE = re.compile(rf"{_CUE}{_FILL}{{0,12}}+$", _FLAGS)
_PARENTHESIS_BEFORE_RE = re.compile(rf"\({_FILL}{{0,12}}+$", _FLAGS)
# "Art. 47 („Recht auf ...“)", "§ 256 StGB („...“)": headings
_HEADING_BEFORE_RE = re.compile(
    r"(?:(?:Art\.|Artikel|§{1,2}|Kapitel|\w{0,5}abschnitt|Anhang|Teil|Titel|Buch)\s?[\dIVXa-z.]{1,8}(?:\s\w{2,8})?|\p{Lu}\w{0,8}(?:G|GB|O))\s{1,3}\([^(]*$",
    re.IGNORECASE,
)
_PARENTHESIS_AFTER_RE = re.compile(rf"(?:{_FILL}|{_CUE}|[„“”\"«»][^„“”\"«»()]{{1,60}}[“”\"«»]){{0,12}}+\)", _FLAGS)
_NAMED_AFTER_RE = re.compile(rf"\s{{0,3}}(?:{_CUE}\s+)?{_NAMED}|\s{{0,3}}{_CUE}\s+{_NAMED}", _FLAGS)
_CHAIN_RE = re.compile(rf"[“”\"«»]?{_FILL}{{0,12}}+[„“\"«»]?", _FLAGS)

_ARTICLE = r"(?:jede[nmrs]?|alle|solche|diejenige[nr]?|wer|eine?[nmrs]?|der|die|das|den)(?!\w)"
_VERB_AFTER_RE = re.compile(
    rf"""\s{{1,20}}(?:im\s+Sinne\s[^„“”";.]{{1,100}}?\s)?(?:
        bedeute[nt]n?|bezeichne[nt]n?|mein(?:t|en)|umfass(?:t|en)|versteh(?:t|en)|steht\s+für|stehen\s+für|heißt
        |ha(?:t|ben)\s+die\s+(?:\w+\s+){{0,6}}(?:bedeutung|in|im|nachstehend|nachfolgend|ihnen|ihm|ihr|dort|oben|unten)
        |(?:ist|sind)\s+(?:{_ARTICLE}|diese[rs]?|im\s+Sinne)
        )(?!\w)
    """,
    _FLAGS,
)
_VERB_BEFORE_RE = re.compile(
    r"(?<!\w)(?:als|unter|mit)\s+(?:de[rnm]\s+(?:begriff|ausdruck|bezeichnung)\s+)?$", re.IGNORECASE
)
_VERB_BEHIND_RE = re.compile(
    r"""\s{1,20}(?:im\s+Sinne\s[^„“”";.]{1,100}?\s)?
    (?:gilt|gelten|versteh(?:t|en)|(?:ist|sind|wird|werden)\s[^„“”";.]{0,120}?(?:verstehen|verstanden|bezeichnet|gemeint|definiert))(?!\w)
    """,
    _FLAGS,
)

# "1.", "(3b)", "a)", "2a.", "§ 2", "–"
_ENUMERATOR = r"(?:(?:\(?\d{1,3}[a-z]?\)|\d{1,3}(?:\.\d{1,3}){0,4}[a-z]?\.?|\(?[a-z]{1,3}\)|[–•*-])[ \t]{1,8}|\d{1,3}[a-z]?\.\s{1,8})"
_LINE_START_RE = re.compile(rf"(?:^|\n)[ \t]{{0,40}}+(?P<enumerator>{_ENUMERATOR})?$", _FLAGS)
_EXPLANATION_RE = re.compile(
    r"\s{1,20}(?:(?i:jede[nmrs]?|alle|eine?[nmrs]?|den|die|das|der|diejenige[nr]?|solche)(?!\w)|\p{Lu}\p{Ll}+)"
)
_LIST_VERB_RE = re.compile(
    rf"(?:(?:^|\n)[ \t]{{0,40}}+(?:{_ENUMERATOR})?|im\s+Sinne\s[^.;:„“”\"]{{1,100}}?\s)"
    r"(?:ist|sind|bedeute[tn]|bezeichne[tn])\s{1,20}$",
    _FLAGS,
)

# A noun with its adjectives and complements, without a verb or a clause of its own
_WORD = r"[\p{L}\d][\p{L}\d/.-]{0,50}+"
_NOUN = r"\p{Lu}[\p{L}\d/-]{1,50}+"
_TERM = rf"(?!(?:Unter|Als|Soweit|Sofern|Wenn)\s)(?:\p{{Ll}}[\p{{L}}-]{{1,40}}+\s){{0,3}}{_NOUN}(?:\s(?:und|oder|für|von|der|des|mit|auf|an|im|in|zur|zum|\d{{1,3}}|{_NOUN})){{0,6}}"
_SENTENCE = (
    rf"(?:(?<=\n[ \t]{{0,40}})|(?<![^\n])|(?<=(?<!\d)[.;:!?]\s)|(?<=\n[ \t]{{0,40}}{_ENUMERATOR})|(?<=^{_ENUMERATOR}))"
)
_SENSE = r"\s{1,20}im\s+Sinne\s(?:dies|de[rs]|von|des)[^;:\n„“”\"]{0,120}?"

_STATUTE_RE = re.compile(
    rf"""
    {_SENTENCE}[ \t]{{0,40}}+(?:(?i:eine?|der|die|das)\s)?(?P<term>{_TERM}){_SENSE}\s(?:ist|sind|bedeute[tn]|bezeichne[tn]|gelten|gilt)(?!\w)(?!\s{{1,3}}(?:in|im|an|am|bei|davon|nicht|nur|gegeben|daher|somit|dann|für|nach|zu|unter|hier|von|vor|mit|aus|durch|erst|stets)(?!\w))
    |
    {_SENTENCE}[ \t]{{0,40}}+(?P<term>{_TERM})\s(?:
        (?:ist|sind)\s(?:jede[rs]?|wer|alle|diejenige[nr]?)(?!\w)
        |(?:bedeute[tn]|bezeichne[tn])\s(?:{_ARTICLE}|{_NOUN})
        |(?P<weak>ist|sind)\s(?:(?:eine?|der|die|das|solche)\s)?(?:(?:\p{{Ll}}[\p{{L}}-]{{1,40}}e[nrs]?|und|oder)\s){{0,4}}(?=\p{{Lu}})[^.;:\n]{{3,200}}?,\s(?:die|der|das|deren|dessen|welche[rs]?|bei\sde\w+|(?:durch|mit|in|an|auf|von)\s(?:die|der|das|den|dem|deren))\s
    )
    |
    (?<!\w)(?:ist|sind)\s{{1,20}}(?P<term>(?:\p{{Ll}}[\p{{L}}-]{{3,40}}+\s){{0,3}}{_NOUN})\s(?:jede[rs]?|wer|alle)(?!\w)
    |
    (?:(?<=\n[ \t]{{0,40}})|(?<![^\n])|(?<=\n[ \t]{{0,40}}{_ENUMERATOR}))[ \t]{{0,40}}+(?:ist|sind)\s{{1,20}}
    (?P<term>(?:\p{{Ll}}[\p{{L}}-]{{3,40}}+\s){{0,3}}{_NOUN})\s(?:(?:eine?|der|die|das)(?!\w)|\p{{Lu}})
    |
    (?<!\w)(?:Als|Unter)\s(?P<term>{_TERM})(?:{_SENSE})?\s(?:gilt|gelten|versteht\sman|verstehen\sdie|(?:ist|sind)\s[^.;:\n]{{0,150}}?zu\sverstehen)(?!\w)
    |
    (?:(?<=\n[ \t]{{0,40}})|(?<![^\n])|(?<=\n[ \t]{{0,40}}{_ENUMERATOR}))[ \t]{{0,40}}+(?P<term>{_TERM}):\s(?:jede[rs]?|alle|diejenige[nr]?)(?!\w)
    """,
    re.VERBOSE,
)
# Subjects of sentences that look like a definition: "Voraussetzung ist ein Antrag, der ..."
_NO_TERM_RE = re.compile(
    r"""(?:voraussetzung|grundlage|gegenstand|ziel|zweck|folge|grund|ursache|ergebnis|ausgangspunkt|beispiel|problem|aufgabe
    |maßstab|bedingung|hintergrund|anlass|inhalt|beginn|ende|teil|bestandteil|ausnahme|quelle|sache|rechtsfolge
    |kläger|beklagte|antragsteller|antragsgegner|beschwerdeführer|beigeladene|schuldner|gläubiger|vorsitzende|geschäftsführer
    |gerichtsstand|erfüllungsort|leistungsort|zahlungsort|vertragssprache|dies|das|es|was|sie|er|hier|dort|damit|dabei
    |entscheidend|maßgeblich|maßgebend|zuständig|kraft|wesentlich|unstreitig|streitig|unklar|richtig|zutreffend|nicht|auch
    |danach|insoweit|daher|vorliegend|allein|jedoch|ferner|zudem|außerdem|nach|bei|in|für|mit|im|zu|zur|zum|an|am|auf|
    |vertragsgegenstand|streitgegenstand|bedenken|insofern|somit|eine?|art|artikel|absatz|abs|nummer|satz
    )\w{0,4}
    # adverbs and participles at the start of a sentence: "Zusätzlich ist", "Antragsberechtigt ist"
    |\w+(?:lich|weise|falls|dies|mehr|zeitig|end|ens|haft|bar|isch|igt|iert|chert|ßert|los|sam|ters|hievon|gemeint)""",
    _FLAGS,
)

_UNQUOTED_RE = re.compile(
    rf"""
    (?P<open>[(\[]|[–-]\s?|,\s)?(?:(?:der|die|das|beide|alle)\s)?
    {_CUE}(?:\s(?:auch|nur|kurz|gemeinsam|zusammen|einheitlich|jeweils|als))*+
    \s?(?P<colon>:)?\s?(?:(?:nur|auch|kurz|als|der|die|das|den|dem)\s)*+
    (?P<term>[\p{{L}}\d][^()\[\]„“”"«»\n;:,–]{{0,90}}?(?:\n\s{{0,20}}[^()\[\]„“”"«»\n;:,–]{{1,60}}?)?)
    (?:(?P<named>\s{{1,3}}{_NAMED})|(?P<close>\s?(?:[)\]]|,|;|–|\s-\s)))
    """,
    _FLAGS,
)
_ABBREVIATION_RE = re.compile(
    r"\((?:[^()\n]{3,80}\s[-–]\s)?(?:(?i:kurz|abgekürzt|abk\.|abkürzung)\s?:?\s?)?(?P<term>\p{Lu}[\p{L}]{0,2}(?:[\p{L}&-]{0,8}\p{Lu})[\p{L}]{0,2}(?:\s\d{4})?)\s?\)"
)
_CODES = {
    *ACTIVE_CODES,
    *WITHDRAWN_CODES,
    "EU",
    "EG",
    "EWG",
    "GASP",
    "II",
    "III",
    "IV",
    "VI",
    "VII",
    "VIII",
    "IX",
    "XI",
    "XII",
    "JI",
}


def _find_terms(text: str) -> Generator[tuple[int, int]]:
    yield from _find_quoted_terms(text)
    for match in _STATUTE_RE.finditer(text):
        if _NO_TERM_RE.fullmatch(match.group("term").split()[0]):
            continue
        if not match.group("weak") or _starts_paragraph(text, match.start("term")):
            yield match.span("term")
    for match in _UNQUOTED_RE.finditer(text):
        term = match.group("term")
        words = term.split()
        if len(words) > 10 or not re.search(r"\p{Lu}", term):
            continue
        enclosed = (
            match.group("open")
            and match.group("close")
            and (
                (match.group("open") in "([")
                or (match.group("open")[0] in "–-" and match.group("close").strip()[0] in "–-")
            )
        )
        if (match.group("named") and term[0].isupper()) or enclosed or (match.group("colon") and match.group("close")):
            yield match.span("term")
    for match in _ABBREVIATION_RE.finditer(text):
        if match.group("term") not in _CODES and _abbreviates(
            match.group("term"), text[max(0, match.start("term") - 160) : match.start("term")].rstrip("(")
        ):
            yield match.span("term")


def _find_quoted_terms(text: str) -> Generator[tuple[int, int]]:
    previous_end = -1
    for match in _QUOTED_RE.finditer(text):
        start, end = match.span()
        before = text[max(0, start - 160) : start]
        after = text[end : end + 240]
        term = match.group("term")
        if not re.search(r"\p{L}", term) or len(term.split()) > 12 or re.search(r"[.!?;]\s|\n\s*\n", term):
            continue
        noun = bool(re.search(r"(?<!\w)[\p{Lu}\d]", term))
        line_start = _LINE_START_RE.search(before)
        found = (
            _CUE_BEFORE_RE.search(before)
            or (
                noun
                and _PARENTHESIS_BEFORE_RE.search(before)
                and not _HEADING_BEFORE_RE.search(before)
                and _PARENTHESIS_AFTER_RE.match(after)
            )
            or _NAMED_AFTER_RE.match(after)
            or _VERB_AFTER_RE.match(after)
            or (_VERB_BEFORE_RE.search(before) and _VERB_BEHIND_RE.match(after))
            or (_LIST_VERB_RE.search(before) and _EXPLANATION_RE.match(after))
            or (line_start and re.match(r"\s?[:=]\s|\s[–-]\s", after))
            or (line_start and line_start.group("enumerator") and _EXPLANATION_RE.match(after))
            or (line_start and line_start.group("enumerator") and re.match(r"\s(?:ist|sind|bedeute[tn])\s", after))
            or (
                noun
                and previous_end >= 0
                and start - previous_end < 80
                and _CHAIN_RE.fullmatch(text, previous_end, start)
            )
        )
        if found:
            previous_end = end
            yield match.span("term")


def _starts_paragraph(text: str, start: int) -> bool:
    """Whether the sentence stands at the start of a paragraph and not of a wrapped line."""
    match = _LINE_START_RE.search(text[max(0, start - 60) : start])
    if not match or match.group("enumerator"):
        return bool(match)
    before = text[max(0, start - 60) : start].rstrip(" \t")
    return before.endswith("\n\n") or not before.strip() or before.rstrip()[-1] in ".;:!?)"


def _abbreviates(abbreviation: str, before: str) -> bool:
    """Whether the letters of the abbreviation occur in this order in the last words, the first one as an initial."""
    letters = [c.lower() for c in abbreviation if c.isalpha()]
    words = re.findall(r"[\p{L}-]+", re.split(r"[.;:()\n]\s", before)[-1].lower())[-10:]
    words = [w for w in words if w.strip("-")]
    if not before[-1:].isspace() or not words:
        return False
    for first in range(len(words) - 1, -1, -1):
        if words[first][0] != letters[0]:
            continue
        rest = iter(" ".join(words[first:]))
        if all(letter in rest for letter in letters):
            # two letters fit nearly every long word
            return len(letters) > 2 or [w[0] for w in words[first:] if len(w) > 3] == letters
    return False


def _get_sentence(text: str, start: int, end: int) -> str:
    first = max(0, start - 400)
    breaks = [m.end() for m in re.finditer(r"\n\s*\n|(?<=[\p{Ll})“”\"]{2})[.!?;]\s", text[first:start])]
    last = re.search(r"\n\s*\n|(?<=[\p{Ll})“”\"]{2})[.!?;](?=\s|$)", text[end : end + 600])
    return text[first + (breaks[-1] if breaks else 0) : end + (last.start() if last else 600)].strip()


def get_definition_annotations(text: str, language: str = "de") -> Generator[DefinitionAnnotation]:
    """
    Yield definitions in the order of the text. ``coords`` are those of the defined term, without quotes.
    :param language: value for ``locale`` of the annotations
    """
    end = 0
    for start, term_end in sorted(set(_find_terms(text)), key=lambda c: (c[0], -c[1])):
        while term_end > start and text[term_end - 1] in " ,.:\n\t\xa0" and text[start:term_end][-3:-2] != ".":
            term_end -= 1
        while start < term_end and text[start].isspace():
            start += 1
        if start < end or start >= term_end:
            continue
        end = term_end
        yield DefinitionAnnotation(
            coords=(start, term_end),
            locale=language,
            name=" ".join(text[start:term_end].split()),
            text=_get_sentence(text, start, term_end),
        )


def get_definition_annotation_list(text: str, language: str = "de") -> list[DefinitionAnnotation]:
    return list(get_definition_annotations(text, language))


def get_definitions(text: str, language: str = "de") -> Generator[dict]:
    for definition in get_definition_annotations(text, language):
        yield definition.to_dictionary()


def get_definition_list(text: str, language: str = "de") -> list[dict]:
    return list(get_definitions(text, language))
