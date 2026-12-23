"""Structured English definitions: the term, what it means, how it is defined and where that applies.

The older functions of :mod:`lexnlp.extract.en.definition_parsing_methods` return a term and the sentence around it.
This module reads a definition as a drafter writes it:

* ``"Affiliate" means any entity ...``: a term, an operator and a meaning which may run over several paragraphs;
* ``"Lien" has the meaning set forth in Section 1.1``: the meaning is somewhere else;
* ``Acme Corp., a Delaware corporation (the "Company")``: a label for the words before it.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from bisect import bisect_right
from collections.abc import Generator
from dataclasses import dataclass

import regex as re

from lexnlp.extract.en.clause_spans import (
    FINITE_VERB,
    RE_LIST_MARKER,
    RE_OPEN_END,
    is_sentence_end,
    iter_breaks,
    marker_class,
    strip_span,
)

KIND_MEANS = "means"
KIND_REFERENCE = "reference"
KIND_INLINE = "inline"

Span = tuple[int, int]


@dataclass(slots=True)
class DefinitionSpan:
    """All positions refer to the text which was searched."""

    term: str
    term_span: Span
    kind: str  # KIND_MEANS, KIND_REFERENCE or KIND_INLINE
    meaning_span: Span | None = None
    operator_span: Span | None = None
    scope: str | None = None  # "this Section 5" of "for purposes of this Section 5"
    aliases: tuple[str, ...] = ()  # other terms which are given the same meaning in the same place


# ---------------------------------------------------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------------------------------------------------
_QUOTED = (
    r"(?:(?:[\"“”„«]{{1,3}}|''|``)\s*(?P<{0}>[^\s\"“”„«»()'`][^\"“”„«»\n]{{0,90}}(?:\n(?!\s*\n)[^\"“”„«»\n]{{1,80}})?)(?:[\"”“»]{{1,3}}|''(?!\w))[\p{{No}}\p{{Lm}}]*"
    r"|(?<!\w)[‘'`]{{1,2}}(?P<{0}>[A-Z0-9][^'‘’`\n]{{0,80}}(?:[’'](?=\w)[^'‘’`\n]{{0,60}})?)[’']{{1,2}}(?!\w)"
    # scanned texts pair a double quote with a single one
    r"|(?<!\w)(?:[\"“]\s*(?P<{0}>[A-Za-z][^\"“”‘’'\n]{{1,60}}(?:\n[^\"“”‘’'\n]{{1,60}})?)[’']|[‘'](?P<{0}>[A-Za-z][^\"“”‘’'\n]{{1,60}})[\"”])(?!\w))"
)
QUOTED_TERM = _QUOTED.format("term")
# one quoted term or several: "A", "B" or the "C"
_JOINER = (
    r"\s*(?:[,/;]\s*|\band/or\b\s*|\b(?:and|or)\b\s*|[,;]?\s*\((?:and|or)\s+)+"
    r"(?:(?:collectively|together|individually|each(?:\s+such\s+\w+)?|any|sometimes|also|in the singular|in the plural)\b,?\s*)?"
    r"(?:(?:with|constitute|constituting)\s+(?:(?!and\b|or\b)[\w.&'’]+,?\s+){0,6}?)?(?:as\s+)?(?:(?:the|an?|its|words?|terms?|phrases?)\s+)*"
)
# a search starts at every term of a list again, so a list without any limit would take quadratic time
QUOTED_TERMS = rf"(?P<terms>{QUOTED_TERM}(?:{_JOINER}{QUOTED_TERM}){{0,30}}+)"

_CAP_WORD = r"(?:[A-Z][\w&'’/\-]*(?:\(s\)|\([A-Z]\))?)"
# longer than _is_bare_term() accepts, but not without a limit, for the same reason
CAPITALIZED_TERM = rf"(?P<bare>{_CAP_WORD}(?:\s+(?:of|the|and|in|to|for|or|on|by|with)(?:\s+the)?(?=\s+[A-Z])|\s+{_CAP_WORD}|\s+\d+){{0,12}}+)"

NOT_A_TERM = {
    "this", "that", "it", "he", "she", "they", "we", "you", "i", "and", "or", "the", "a", "an", "such", "each", "any",
    "agreement", "this agreement", "these", "those", "there", "what", "which", "company", "no", "all",
    "section", "article", "exhibit", "schedule", "if", "where", "when", "for", "in", "note",
}  # fmt: skip

# a "term" of nothing but these is a quotation: "as is", "and/or"; "we" and "you" do name parties
SERVICE_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "and/or",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "if",
        "in",
        "including",
        "is",
        "it",
        "no",
        "not",
        "of",
        "on",
        "or",
        "shall",
        "such",
        "than",
        "that",
        "the",
        "then",
        "this",
        "to",
        "when",
        "where",
        "which",
        "with",
        "without",
        "may",
        "must",
        "will",
        "include",
        "includes",
    ]
)

# ---------------------------------------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------------------------------------
_PARENTHESIS = r"(?:\((?!as\s+defined)[^()\n]{1,120}\)\s*)?"
_AUXILIARY = r"(?:(?:shall|will|must|is|are|does|do)\s+)?(?:(?:only|also|each|not|always|here(?:in|by)?)\s+)*"
_USED_HERE = (
    r"(?:,?\s*(?:when(?:ever)?\s+|as\s+|where(?:ver)?\s+)?(?:used|appearing|referred to)\s+"
    r"(?:herein|hereunder|hereafter|(?:in|under|throughout|for)\s+(?:[^,\"“”.;]|(?<=\d)\.(?=\d)){1,80}?),?\s*(?=(?:shall|will|means?|includes?|has|have|refers?)\b))?"
)
_FOR_PURPOSES = r"(?:,?\s*for (?:the )?purposes? of [^,\"“”.;]{1,80},\s*)?"
OPERATOR_MEANS = (
    rf"(?P<means>{_AUXILIARY}(?:"
    r"means?(?:,?\s+and(?:/or)?\s+(?:shall\s+)?(?:includes?|refers?\s+to))?(?:\s+(?:the following|as follows))?"
    r"|have\s+the\s+following\s+(?:respective\s+)?meanings?|has\s+the\s+following\s+meanings?"
    r"|(?:be\s+)?deemed\s+to\s+(?:mean|include|refer\s+to)|(?:be\s+)?defined\s+(?:as|to\s+mean|to\s+include)"
    r"|(?:be\s+)?(?:understood|interpreted|construed)\s+(?:as|to\s+mean|to\s+include)"
    r"|refers?\s+to|references?\s+to|includes?|denotes?|stands?\s+for|signif(?:y|ies)|(?:consist|comprise)s?\s+of"
    r")(?=[\W])\s*(?:,|:|\bcollectively\b,?)?)"
)
OPERATOR_COLON = r"(?P<means>[:=](?=\s))"
OPERATOR_REFERENCE = (
    r"(?P<reference>(?:shall\s+|will\s+|each\s+)*(?:has|have|having|bear|be\s+given|(?:is|are)\s+given|with)\s+(?:the\s+|its\s+|their\s+|such\s+|an?\s+)?"
    r"(?:respective\s+|same\s+|corresponding\s+)*meanings?\b"
    r"(?:\s*(?:,|that\s+is|which\s+is|as|is|are|respectively|so))*"
    r"(?:\s*(?:set\s+forth|set\s+out|given|ascribed|assigned|provided|specified|stated|described|defined|attributed|indicated"
    r"|contained|accorded|designated|found|established|referred\s+to|prescribed|therefor|thereto|for\s+(?:it|such\s+terms?)"
    r"|to\s+(?:it|them|such\s+terms?|that\s+term|those\s+terms|the\s+term|this\s+term|each\s+term|such\s+terms?)|respectively|,))*"
    r"(?:\s+(?:in|by|under|on|at|pursuant\s+to)\b)?"
    r"|(?:shall\s+be|is|are|(?:shall\s+)?(?:has|have)\s+been)\s+defined\s+(?:in|by|under|pursuant\s+to)\b)"
)

RE_QUOTED_WITH_OPERATOR = re.compile(
    rf"{QUOTED_TERMS}\s*(?:\)\s*)?{_PARENTHESIS}{_USED_HERE}{_FOR_PURPOSES},?\s*(?:{OPERATOR_REFERENCE}|{OPERATOR_MEANS}|{OPERATOR_COLON})",
    re.IGNORECASE,
)
# The "Term" shall begin on ...; An "Event of Default" is ...
RE_QUOTED_SUBJECT = re.compile(
    rf"(?:(?<=[.;:]\s)|(?<=\n)|(?<=[.;:]\s\s)|^)[^\S\n]{{0,80}}(?:\(?\w{{1,4}}[.)]\s+)?(?:the|an?)\s+(?P<terms>{QUOTED_TERM})\s*,?\s*"
    r"(?P<means>(?=shall\s+(?:begin|commence|be|run|continue))|is|are)\b",
    re.IGNORECASE,
)
_ENTRY_START = r"(?:(?:^|\n)[^\S\n]*|(?<=[.;:]\s)\s*)(?:(?:\(\w{1,5}\)|\w{1,5}(?:\.\d+)*[.)]|\d+(?:\.\d+)+)\s+)?"
RE_BARE_WITH_OPERATOR = re.compile(
    rf"{_ENTRY_START}(?:(?:The|An?)\s+(?:(?:term|word|phrase|expression)s?\s+)?)?{CAPITALIZED_TERM}\s*{_PARENTHESIS},?\s*"
    rf"(?:{OPERATOR_REFERENCE}|(?P<means>(?:shall\s+|will\s+)?means?(?:\s+and\s+includes?)?|(?:is|are|shall\s+be)\s+defined\s+(?:as|to\s+mean)|shall\s+refer\s+to))(?=\W)",
)
# in the middle of a sentence, or after a lost line break, only the clearest wording counts
RE_BARE_INSIDE = re.compile(
    rf"(?<=[a-z,]\s){CAPITALIZED_TERM}\s+(?P<means>shall\s+mean|means?)(?=\s*,|\s+(?:an?|the|any|all|each|with\s+respect|as\s+of|for\s+any|in\s+relation)\b)"
)
RE_DEFINED_ELSEWHERE = re.compile(
    rf"(?:{QUOTED_TERMS}|{CAPITALIZED_TERM})\s*(?P<open>[(,]\s*)?(?P<reference>(?:each\s+)?(?:as|such\s+terms?\s+(?:is|are))\s+"
    r"(?:(?:such|that|those)\s+terms?\s+(?:is|are)\s+)?(?:hereinafter\s+|hereafter\s+)?defined(?:\s+(?:in|by|under))?)\s*",
)
RE_ABBREVIATED_ELSEWHERE = re.compile(r"\s*(?:above|below|herein(?:after|above|below)?|hereafter|there(?:in|under))\b")

_LABEL_LEAD = (
    r"(?:(?:the|an?|this|that|these|those|such|each|any|every|all|both|its|our|your|their|also|and|or|as|of|which|who|whom"
    r"|individually|collectively|together|jointly|severally|singly|respectively|sometimes|hereinafter|hereafter|herein|hereunder|hereby|here|thereafter"
    r"|hereinbelow|referred|refer|to|known|called|defined|designated|described|abbreviated|being|be|is|are|may|shall|will|for|short|convenience"
    r"|collective|capacity|case|event|period|date|with|in|from|time|now|on|one|other|foregoing|parties|entity|entities|individual"
    r"|term|terms|purposes|section|agreement|either|if|more|than|only|used|simply|by|have|been)\b[\s,:;\-–—]*)*"
)
RE_PARENTHESIS = re.compile(
    rf"\(\s*(?P<lead>{_LABEL_LEAD}|(?:each|any|every)\s+(?:such\s+)?(?:\w+\s+){{1,5}}(?:an?|the)\s+|[^()\"“”]{{0,140}}?[,;:]\s*(?:(?:and|or|as|the|an?|each|collectively|together|hereinafter|referred to|called|this|such|individually)[\s,]+)*)"
    rf"{QUOTED_TERMS}\s*(?P<tail>[^()]{{0,80}})(?P<close>\)|$)",
    re.IGNORECASE,
)
RE_UNCLOSED_QUOTE = re.compile(r"\((?:the|an?|this)\s+[\"“](?P<term>[A-Z][^\"“”()\n]{1,60})\)")
RE_BARE_LABEL = re.compile(
    rf"\(\s*(?P<lead>(?:(?i:hereinafter|hereafter|herein|collectively|together|individually|each|called|referred\s+to|as|known|also|sometimes|the|an?|or|and|of|which|may|be|is|to)\b[\s,]*)+){CAPITALIZED_TERM}\s*\)"
)
RE_NAMED_LATER = re.compile(
    rf"(?i:hereinafter|hereafter|collectively)\s+(?i:called\s+|as\s+|referred\s+to\s+(?:collectively\s+)?as\s+)(?i:the\s+)?{CAPITALIZED_TERM}\s*[).,;]"
)
RE_ACRONYM = re.compile(r"\(\s*(?:the\s+)?(?P<term>[A-Z][A-Z&.\-/]{1,9}s?)[®™]?\s*\)")
RE_ANCHORED_LABEL = re.compile(
    r"(?P<lead>\b(?:so[\s-]called|together\s+with(?=\s[^.;\"“”()]{1,80},\s*[\"“])|hereinafter|hereafter|herein|hereunder|collectively|individually|referred\s+to|known|called|designated|defined|described|styled|termed"
    r"|(?:constitute|(?:serve|act|appoint\w*|engage\w*)\s[^.;\"“”()]{0,40}\bas)(?=\s+(?:an?|the|its)\s+[\"“])|(?:is|are|be|being)(?=\s+(?:an?|the)\s+[\"“]))\b[^.\"“”;()]{0,60}?)(?<=\s|,)"
    + QUOTED_TERMS,
    re.IGNORECASE,
)
RE_APPOSITION_LABEL = re.compile(
    rf"[,–—-]\s*(?P<lead>(?:(?:each|collectively|together|individually|(?:in\s+)?each\s+case),?\s+)?(?:the|an?)\s+){QUOTED_TERMS}\s*(?=[,.;:)]|and\b|or\b|$)",
    re.IGNORECASE,
)
RE_BRAND_LEAD = re.compile(
    r"(?:currently|formerly|previously|presently|commonly|publicly|generally|also)\s+(?:known|called|referred\s+to)|entitled|titled|\bon\s+an?|marked|named|labell?ed|within\s+the\s+meaning|including|such\s+as|based|legend",
    re.IGNORECASE,
)
RE_NOT_A_LABEL_TAIL = re.compile(r"\s*(?:is|are|has|have|shall|was|were|as\s+defined)\b", re.IGNORECASE)

RE_SCOPE = re.compile(
    r"(?:(?:as\s+used|when\s+used|used|for\s+(?:all\s+|the\s+)?purposes?\s+of|solely\s+for\s+purposes\s+of)\s+(?:in\s+)?)"
    r"(?P<scope>(?:this|these|the|section|article|clause|paragraph|exhibit|schedule|annex)\b[^,\"“”.;:]{0,80}?)"
    r"(?=\s*[,:]|\s+(?:the\s+)?(?:following\s+)?(?:terms?|words?|phrases?|expressions?|shall|means?|includes?|has|have)\b)|(?P<herein>\bas\s+used\s+herein\b)",
    re.IGNORECASE,
)
RE_GLOSSARY_ENTRY = re.compile(
    r"(?:^|\n)[^\S\n]*(?P<term>[A-Z][\w/&'’()\-]*(?:[^\S\n]+[\w/&'’()\-]+){0,5}):[^\S\n]*(?:\n\s*)?(?=(?P<article>(?:An?|The|Any|All|Each)\s)|[A-Z\"“(])"
)


# ---------------------------------------------------------------------------------------------------------------------
# Meanings
# ---------------------------------------------------------------------------------------------------------------------
def _marker_before(text: str, start: int) -> str | None:
    """:return: the class of the list marker of the entry which starts at ``start``, e.g. of ``(a) "Person" means``"""
    line_start = text.rfind("\n", max(0, start - 60), start) + 1
    match = RE_LIST_MARKER.match(text, max(line_start, start - 60), start)
    return marker_class(match["marker"]) if match else None


def _skip_space(text: str, start: int, stop: int) -> int:
    while start < stop and text[start].isspace():
        start += 1
    return start


def _meaning_after(text: str, start: int, own_marker: str | None, stop: int) -> Span | None:
    """The meaning ends with its sentence, but a list of sub-items belongs to it although it fills other paragraphs."""
    end = pos = start
    while pos < stop:
        kind = "$"
        for end, kind in iter_breaks(text, pos, stop):
            if kind in ".)$":
                break
            if kind == "\n":
                before = text[pos:end].rstrip()
                if not before:
                    continue  # the meaning starts in the next paragraph
                following = _skip_space(text, end, stop)
                marker = RE_LIST_MARKER.match(text, following, stop)
                if marker and own_marker and marker_class(marker["marker"]) == own_marker:
                    break
                if marker and not marker["marker"][0].isdigit() and RE_OPEN_END.search(before[-8:]):
                    continue
                if (
                    RE_OPEN_END.search(before[-8:])
                    and before[-1] != ";"
                    and text[following : following + 1] not in '"“'
                ):
                    continue
                if before[-1].isalpha() and text[following : following + 1].islower():
                    continue  # a page break inside a sentence
                break
        # "...: (a) one thing. (b) another thing." is still the same meaning
        if kind == "." and ":" in text[start:end]:
            following = _skip_space(text, end + 1, stop)
            marker = RE_LIST_MARKER.match(text, following, stop)
            first = re.search(r":\s*(\([A-Za-z\d]{1,4}\))", text[start:end])
            if marker and first and marker_class(marker["marker"]) == marker_class(first[1]) != own_marker:
                pos = following
                continue
        break
    return strip_span(text, start, end)


RE_ENTITY = re.compile(
    r"\b(?:Inc|Corp(?:oration)?|LLC|L\.L\.C|Ltd|Limited|LP|L\.P|LLP|L\.L\.P|Company|Co|N\.A|Bank|GmbH|AG|S\.A|B\.V|N\.V|PLC|plc|Pty|Trust"
    r"|Partnership|Association|CORP(?:ORATION)?|INC|LIMITED|COMPANY)\b"
)
RE_ENTITY_DESCRIPTION = re.compile(
    r"[.\s]*(?:$|,?\s*\(?(?:an?|the|with|having|incorporated|organi[sz]ed|whose|located|of|in|represented|acting|on\s+behalf|\d|[A-Z]))"
)
RE_ENTITY_NAME = re.compile(r"(?:(?:[A-Z\d][\w.&'’\-]*|\([\w ]+\)|&|of|and(?=\s+[A-Z][\w.&'’\-]*\s)|the|,)\s*)+$")
# a noun phrase never reaches back over these words
RE_HARD_BOUNDARY = re.compile(
    r"(?:\b(?:between|among|as\s+of|dated|effective|whereas|that|which|who|whereby|wherein|namely|then|if|when|where|unless|because|while|than|not|been|be"
    rf"|{FINITE_VERB}|entered|entering|enter|owns?|operates?|wish(?:es)?|desires?|amend|purchase|sell|provide|deliver|execute|appoint|engage|pay|receive|use"
    r"|develop(?:ing)?|perform(?:ing)?|providing|manage|obtain|furnish|licensing|make|making|give|establish|market|promote|distribut(?:e|ing)|create|creating|form"
    r"|issue|issuing|join|joining|see|known\s+as|called|follow(?:ing)?|specifying|attached|executed|prior|pursuant)\b"
    r"|(?<!\d)[;:]|[\"”]?\s*\)\s*(?:,|and\b|or\b|to\b)|\n\s*\n|\s{3,}(?=(?i:this|the)\s)|(?<=[a-z]),\s+(?=(?:an?|the|any|all|its|their|certain|each|this)\s))\s*",
    re.IGNORECASE,
)
# it does so only when the words behind them name the thing: "the agreement with the Buyer (the "Agreement")"
RE_SOFT_BOUNDARY = re.compile(
    r"\b(?:to|by|with|from|under|at|on|upon|through|into|until|via|against|regarding|concerning|including|only|solely|also|such\s+as"
    r"|(?:and|or)(?=\s+(?:an?|the|any|all|its|their|certain|each|this|such))|(?<=\.,\s)and(?=\s+[A-Z]))\b\s*",
)
RE_DETERMINER = re.compile(
    r"\b(?:an?|the|this|these|any|all|each|every|its|their|his|her|our|your|certain|such|one|two|three|other)\b(?=\s)|\b[A-Z][\w.&\-]*(?:'s|s'|’s|s’)(?=\s)",
    re.IGNORECASE,
)
RE_COPULA_END = re.compile(
    r"(?:[\s,]+(?:is|are|be|been|being|may|shall|will|to|sometimes|hereby|collectively|each|also|and|or|as|both|singularly|the|an?|together|hereinafter|individually))+[\s,]*$",
    re.IGNORECASE,
)
RE_LABEL_END = re.compile(r"[\"”]\s*\)\s*(?:,?\s*(?:and|or|to)\b|,)?\s*")
RE_LEADING_SOFT = re.compile(
    r"(?:(?:collectively|together|of|and|or|in|for|to|by|with|on|at|from|,)[\s,]+)+", re.IGNORECASE
)
# between a determiner and its noun: neither a verb nor a preposition, and a comma only in "the Food, Drug, and Cosmetic Act"
RE_NOT_BEFORE_HEAD = re.compile(
    rf"\b(?:{FINITE_VERB}|to|by|with|of|that|which)\b|\band\s+[a-z]|[;:]|,\s*(?!and\s+[A-Z])[^A-Z\s]"
)
RE_PLURAL_LABEL = re.compile(r"collectively|together|both|jointly", re.IGNORECASE)


def _sentence_start(text: str, position: int) -> int:
    floor = max(0, position - 1500)
    start = floor
    for match in re.finditer(r"\.(?=[\s\"”)])|\n\s*\n", text[floor:position]):
        at = floor + match.start()
        if match[0] != "." or is_sentence_end(text, at):
            start = floor + match.end()
    return start


def _blank_brackets(phrase: str) -> str:
    """Hide what is in brackets, as in ``the "Agent" (or its successor) and``, but keep the positions."""
    hidden = re.sub(r"\([^()]*\)", lambda m: "(" + "_" * (len(m[0]) - 2) + ")" if len(m[0]) > 6 else m[0], phrase)
    return hidden if len(hidden) == len(phrase) else phrase


# "the later of (a) the Closing and (b) June 1", "the Business Day following the Trade Date": the head stands before
RE_HEAD_BEFORE = re.compile(
    r"\bthe\s+(?:(?:later|latest|earlier|earliest|greater|greatest|lesser|least|lower|higher|sum|aggregate|product|excess|total|number|amount|percentage|portion"
    r"|(?:[\w\-]+\s+){0,2}(?:day|date|month|year|quarter|anniversary|period|end|close|beginning|commencement|expiration))\s+"
    r"(?:to\s+occur\s+)?(?:of|following|after|before|preceding))\s*:?\s*(?:\(\w{1,3}\)\s*)?$",
    re.IGNORECASE,
)


def _named_phrase(text: str, label_start: int, lead: str, term: str) -> Span | None:
    """
    Find the words which a label like ``(the "Company")`` names: the noun phrase which ends right before it.

    :param label_start: position of the bracket or of the words which introduce the label
    :param lead: words between ``label_start`` and the label, "collectively, the"
    """
    end = label_start
    while end > 0 and (text[end - 1].isspace() or text[end - 1] in ",(–—-"):
        end -= 1
    start = _sentence_start(text, end)
    if start >= end:
        return None
    phrase = text[start:end]
    copula = RE_COPULA_END.search(phrase)
    if copula and copula.start() > 0:
        phrase = phrase[: copula.start()]
        end = start + len(phrase)
    opened = _unclosed_bracket(phrase)
    if opened is not None and re.match(r"\(\s*(?:each\s+)?such\b", phrase[opened:]):
        # "... January 1, 2002 (such earlier date is the "Hire Date")"
        phrase = phrase[:opened].rstrip()
        end = start + len(phrase)
        opened = None
    marker = RE_LIST_MARKER.match(phrase)
    offset = marker.end() if marker else 0
    if opened is not None:
        offset = opened + 1
    flat = _blank_brackets(phrase)

    if term.isupper() and (acronym := _acronym_start(term, phrase)) is not None:
        return strip_span(text, start + acronym, end)
    begin = None
    if RE_PLURAL_LABEL.search(lead) or term.lower() in ("party", "parties"):
        begin = _enumeration_start(flat, offset)
    if begin is None:
        for label in RE_LABEL_END.finditer(phrase, offset):
            if label.end() < len(phrase):
                offset = label.end()  # what has a label of its own is not named again
        begin = _entity_start(flat, offset)
    if begin is None:
        begin = _noun_phrase_start(flat, offset, term)
    leading = RE_LEADING_SOFT.match(phrase, begin)
    if leading and leading.end() < len(phrase):
        begin = leading.end()
    while begin > offset and (head := RE_HEAD_BEFORE.search(phrase, max(offset, begin - 80), begin)):
        begin = head.start()
    return strip_span(text, start + begin, end)


def _unclosed_bracket(phrase: str) -> int | None:
    """:return: the position of the last bracket which is still open at the end of the phrase"""
    depth = 0
    for i in range(len(phrase) - 1, -1, -1):
        if phrase[i] == ")":
            depth += 1
        elif phrase[i] == "(":
            if depth == 0:
                return i
            depth -= 1
    return None


def _acronym_start(acronym: str, phrase: str) -> int | None:
    """:return: the first word of the name which the letters abbreviate, or of the determiner before it"""
    letters = re.sub(r"[^A-Z]", "", acronym)
    if not 2 <= len(letters) <= 10:
        return None
    words = list(re.finditer(r"[A-Za-z][\w'’]*", phrase))[-(len(letters) + 5) :]
    for first in range(len(words) - 1, -1, -1):
        i = 0
        for word in words[first:]:
            if i < len(letters) and word[0][0].upper() == letters[i]:
                i += 1
            elif word[0].lower() not in ("of", "and", "the", "for", "in", "on", "to"):
                break
        else:
            if i == len(letters):
                determiner = re.search(r"\bthe\s+$", phrase[: words[first].start()], re.IGNORECASE)
                return determiner.start() if determiner else words[first].start()
    return None


def _enumeration_start(phrase: str, offset: int) -> int | None:
    """The label covers a whole enumeration, not only its last member."""
    parties = None
    for parties in re.finditer(r"\b(?:between|among)\s+", phrase[offset:]):
        pass
    if parties:
        return offset + parties.end()
    conjunction = phrase.rfind(" and ", offset)
    if conjunction < 0:
        return None
    boundary = offset
    for match in RE_HARD_BOUNDARY.finditer(phrase, offset, conjunction):
        if not match[0].lstrip().startswith((",", ")", '"', "”")):
            boundary = match.end()
    return boundary


def _entity_start(phrase: str, offset: int) -> int | None:
    """``Acme Corp., a Delaware corporation with offices at ...``: back to the start of the name."""
    for entity in reversed(list(RE_ENTITY.finditer(phrase, offset))):
        rest = phrase[entity.end() :]
        if not RE_ENTITY_DESCRIPTION.match(rest) or re.search(rf"\b{FINITE_VERB}\b|\)\s*(?:and|,)", rest):
            continue
        name = RE_ENTITY_NAME.search(phrase, offset, entity.start())
        if not name or not re.search(r"[A-Z]", name[0]):
            continue
        begin = name.start()
        lead = re.match(r"(?:(?:and|or|the\s+parties|of|,)\s+)+", phrase[begin : entity.start()])
        return begin + (lead.end() if lead else 0)
    return None


def _noun_phrase_start(phrase: str, offset: int, term: str) -> int:
    hard = offset
    for match in RE_HARD_BOUNDARY.finditer(phrase, offset):
        if match.end() < len(phrase):
            hard = match.end()
    # the thing is often called by its name: "an agency agreement ... (the "Agency Agreement")"
    words = [w for w in re.findall(r"[A-Za-z]{3,}", term)]
    if words:
        stem = words[-1].lower()[: max(4, len(words[-1]) - 3)]
        heads = [m.start() for m in re.finditer(rf"\b{re.escape(stem)}", phrase, re.IGNORECASE)]
        for head in reversed(heads):
            determiners = [m.start() for m in RE_DETERMINER.finditer(phrase, max(offset, head - 80), head)]
            determiners = [d for d in determiners if not RE_NOT_BEFORE_HEAD.search(phrase, d, head)]
            if determiners:
                return determiners[0]
            if head >= hard:
                break
    begin = hard
    for match in RE_SOFT_BOUNDARY.finditer(phrase, hard):
        if match.end() < len(phrase) and not re.match(
            r"(?:to|by|with|from|on|at)\s+(?:be|date|time)\b", phrase[match.start() :]
        ):
            begin = match.end()
    return begin


# ---------------------------------------------------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------------------------------------------------
def _terms(match: re.Match) -> list[tuple[str, Span]]:
    found = [
        (term, span)
        for group in ("term", "bare")
        if group in match.re.groupindex
        for term, span in zip(match.captures(group), match.spans(group), strict=True)
    ]
    cleaned = []
    for term, (start, end) in found:
        while (
            end > start
            and (text_char := term[end - start - 1 : end - start])
            and (text_char.isspace() or text_char in ",.;:")
        ):
            if text_char == "." and re.search(r"\b(?:[A-Z]|Inc|Corp|Co|Ltd)\.$", term[: end - start]):
                break
            end -= 1
        name = " ".join(term[: end - start].split())
        if name and not SERVICE_WORDS.issuperset(name.lower().split()):
            cleaned.append((name, (start, end)))
    return cleaned


def _scope_before(text: str, start: int) -> str | None:
    window_start = max(0, start - 160)
    window = text[window_start:start]
    cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("; "))
    match = None
    for match in RE_SCOPE.finditer(window, max(cut, 0)):
        pass
    if not match:
        return None
    return " ".join((match["scope"] or "herein").split())


def _is_bare_term(term: str) -> bool:
    words = term.split()
    if term.lower() in NOT_A_TERM or len(words) > 8 or len(term) < 2:
        return False
    return words[0].lower() not in (
        "subject",
        "under",
        "pursuant",
        "this",
        "these",
        "such",
        "each",
        "if",
        "any",
        "that",
        "it",
        "no",
        "all",
        "neither",
        "nothing",
        "which",
    )


RE_LINE_BEFORE_TERM = re.compile(r"\n[^\n\"“]{0,40}[\"“‘']?$")


def _iter_operator_definitions(text: str) -> Generator[DefinitionSpan]:
    entries = []
    for pattern in (RE_QUOTED_WITH_OPERATOR, RE_BARE_WITH_OPERATOR, RE_BARE_INSIDE, RE_QUOTED_SUBJECT):
        for match in pattern.finditer(text):
            terms = _terms(match)
            if pattern in (RE_BARE_WITH_OPERATOR, RE_BARE_INSIDE):
                terms = [t for t in terms if _is_bare_term(t[0])]
            if terms:
                entries.append((terms[0][1][0], match, terms))
    entries.sort(key=lambda entry: entry[0])
    # those which begin a line
    starts = [start for start, _, _ in entries if RE_LINE_BEFORE_TERM.search(text[max(0, start - 45) : start])]
    last_operator = -1
    for start, match, terms in entries:
        groups = match.groupdict()
        kind = KIND_REFERENCE if groups.get("reference") else KIND_MEANS
        operator = match.span("reference" if kind == KIND_REFERENCE else "means")
        if operator[1] <= last_operator:
            continue
        last_operator = operator[1]
        operator_text = text[slice(*operator)]
        if kind == KIND_REFERENCE and re.search(r"following\b", text[operator[0] : operator[1] + 12]):
            kind = KIND_MEANS
        # the next entry of a glossary bounds this one
        following = bisect_right(starts, operator[1])
        stop = starts[following] if following < len(starts) else len(text)
        meaning = _meaning_after(text, operator[1], _marker_before(text, start), stop)
        if kind == KIND_REFERENCE:
            meaning = _source_after(text, operator[1], meaning)
        if meaning is None and operator_text.strip() in ":=":
            continue
        for term, span in terms:
            yield DefinitionSpan(
                term, span, kind, meaning, operator, _scope_before(text, start), tuple(t for t, _ in terms if t != term)
            )


def _source_after(text: str, start: int, sentence: Span | None) -> Span | None:
    if sentence is None:
        return None
    end = start
    for end, kind in iter_breaks(text, start, sentence[1]):
        if kind == "," and re.match(
            r",\s*(?:as|and|but|provided|except|which|whether|unless|if)\b", text[end : end + 14]
        ):
            break
        if kind in ";)":
            break
    return strip_span(text, start, end)


def _iter_defined_elsewhere(text: str) -> Generator[DefinitionSpan]:
    for match in RE_DEFINED_ELSEWHERE.finditer(text):
        operator = match.span("reference")
        nearby = RE_ABBREVIATED_ELSEWHERE.match(text, match.end())
        if nearby:
            source = strip_span(text, *nearby.span())
        elif re.search(r"(?:in|by|under)$", match["reference"]):
            bounds = strip_span(text, match.end(), min(len(text), match.end() + 300))
            source = _source_after(text, match.end(), bounds)
        else:
            continue
        terms = _terms(match)
        for term, span in terms:
            if not match["terms"]:
                term, span = _without_determiner(term, span)
                if not _is_bare_term(term):
                    continue
            yield DefinitionSpan(
                term, span, KIND_REFERENCE, source, operator, None, tuple(t for t, _ in terms if t != term)
            )


def _without_determiner(term: str, span: Span) -> tuple[str, Span]:
    match = re.match(
        r"(?:(?:Subject|Pursuant)\s+to\s+|Under\s+|In\s+)?(?:(?:The|the|An?|Any|Each|All|Such|This|No|Every)\s+)?", term
    )
    return (term[match.end() :], (span[0] + match.end(), span[1])) if match else (term, span)


def _iter_labels(text: str) -> Generator[DefinitionSpan]:
    for match in RE_PARENTHESIS.finditer(text):
        lead = match["lead"]
        if RE_BRAND_LEAD.search(lead) or RE_NOT_A_LABEL_TAIL.match(match["tail"]):
            continue
        yield from _labels(text, match.start(), lead, match)
    for match in RE_UNCLOSED_QUOTE.finditer(text):
        yield from _labels(text, match.start(), "", match)
    for match in RE_BARE_LABEL.finditer(text):
        if re.search(
            r"hereinafter|hereafter|herein|collectively|together|called|referred|known", match["lead"], re.IGNORECASE
        ):
            yield from _labels(text, match.start(), match["lead"], match)
    for match in RE_NAMED_LATER.finditer(text):
        yield from _labels(text, match.start(), match[0], match)
    for match in RE_ACRONYM.finditer(text):
        if _acronym_start(match["term"].rstrip("s"), text[max(0, match.start() - 150) : match.start()]) is not None:
            yield from _labels(text, match.start(), "", match)
    for match in RE_ANCHORED_LABEL.finditer(text):
        around = text[max(0, match.start() - 12) : match.end("lead")]
        if not RE_BRAND_LEAD.search(around):
            yield from _labels(text, match.start(), match["lead"], match)
    for match in RE_APPOSITION_LABEL.finditer(text):
        yield from _labels(text, match.start(), match["lead"], match)


def _labels(text: str, start: int, lead: str, match: re.Match) -> Generator[DefinitionSpan]:
    terms = _terms(match)
    meaning = None
    for i, (term, span) in enumerate(terms):
        lead_here = lead if i == 0 else text[terms[i - 1][1][1] : span[0]]
        if i == 0 or RE_PLURAL_LABEL.search(lead_here):
            meaning = _named_phrase(text, start, lead_here, term)
        yield DefinitionSpan(term, span, KIND_INLINE, meaning, None, None, tuple(t for t, _ in terms if t != term))


def _iter_glossary(text: str) -> Generator[DefinitionSpan]:
    """``Patch:`` on a line of its own defines a term only among other entries of the same kind."""
    entries = list(RE_GLOSSARY_ENTRY.finditer(text))
    run: list[re.Match] = []
    for match in [*entries, None]:
        if match and (not run or match.start() - run[-1].end() < 600):
            run.append(match)
            continue
        if len(run) >= 4 and sum(bool(m["article"]) for m in run) * 2 > len(run):
            for i, entry in enumerate(run):
                stop = run[i + 1].start() if i + 1 < len(run) else len(text)
                meaning = _meaning_after(text, entry.end(), None, stop)
                yield DefinitionSpan(" ".join(entry["term"].split()), entry.span("term"), KIND_MEANS, meaning)
        run = [match] if match else []


def find_definition_spans(text: str) -> list[DefinitionSpan]:
    """
    Find the definitions of a document.

    :param text: the whole document, or as much of it as there is: a meaning may span several paragraphs
    :return: definitions in the order of their terms, one for every place where a term is defined
    """
    found: dict[Span, DefinitionSpan] = {}
    taken = bytearray(len(text))  # characters which belong to a term already
    for source in (_iter_operator_definitions, _iter_defined_elsewhere, _iter_labels, _iter_glossary):
        for definition in source(text):
            start, end = definition.term_span
            if not any(taken[start:end]):
                taken[start:end] = b"\1" * (end - start)
                found[definition.term_span] = definition
    return [found[span] for span in sorted(found)]
