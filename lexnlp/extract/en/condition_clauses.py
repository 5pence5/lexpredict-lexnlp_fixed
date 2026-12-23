"""What a trigger of a condition introduces: its kind, the clause which belongs to it and the clause it governs."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import regex as re

from lexnlp.extract.en.clause_spans import FINITE_VERB, MODAL, RE_LIST_MARKER, iter_breaks, strip_span

KIND_CONDITION = "condition"
KIND_EXCEPTION = "exception"
KIND_OVERRIDE = "override"
KIND_TEMPORAL = "temporal"

RE_EXCEPTION = re.compile(r"unless|except|other than|excluding|exclusive of|save|with the exception")
RE_OVERRIDE = re.compile(r"notwithstanding|without (?:limiting|prejudice)|regardless|irrespective|even if")
RE_TEMPORAL = re.compile(r"(?:not )?(?:until|as soon as|while|during|throughout|once|pending)\b")

# a clause after "if" has a verb of its own, what follows "during" or "subject to" is a noun phrase
RE_TAKES_NOUN = re.compile(
    r"subject|during|throughout|upon|other than|excluding|exclusive of|notwithstanding|without|regardless|irrespective"
    r"|in the (?:event|case) of|in case of|except(?: for| as to| with respect to)?$|save for|with the exception|pending|in default of|condition(?:ed|al) (?:up)?on|contingent"
)
_SUBJECT_START = (
    r"(?:the|an?|any|each|every|all|no|such|this|these|that|those|either|neither|both|it|he|she|they|we|you|its|their|our|your"
    r"|nothing|there|please|(?-i:[A-Z])[\w.&'’\-]*|\[[^\]]*\])"
)
# the main clause goes on after the comma
RE_MAIN_CLAUSE = re.compile(
    rf",\s*(?:then\b|please\b|and\s+in\s+(?:such|that|any)\b|in\s+which\s+(?:case|event)|(?:{MODAL}|is|are|was|were|has|have|agrees?|hereby|to)\b"
    rf"|(?:{_SUBJECT_START})\b[^,;:]{{0,160}}?\b{FINITE_VERB}\b|(?:{_SUBJECT_START})\b[^;:]{{0,200}}?\b{MODAL}\b)",
    re.IGNORECASE,
)
RE_NEXT_TRIGGER = re.compile(
    r",\s*(?:and\s+|or\s+|but\s+)?(?:unless|except|provided|subject\s+to|notwithstanding|if\b|in\s+(?:the|which)\s+(?:event|case)|which|whichever|but\b|as\s+(?:specified|set\s+forth|provided|determined|described|part)|in\s+each\s+case|whether|including|during|when|until|so\s+long)",
    re.IGNORECASE,
)
# "if X or if Y": two conditions
RE_OWN_TRIGGER = re.compile(
    r"\s+(?:and|or|but)\s+(?=(?:only\s+)?(?:if|unless|when|where|until|subject\s+to|during|upon|provided|in\s+the\s+event|for\s+a\s+period|to\s+the\s+extent|except|so\s+long)\b)",
    re.IGNORECASE,
)
RE_COORDINATED = re.compile(r",\s*(?:and|or|and/or)\s+", re.IGNORECASE)
# where a noun phrase without a comma stops
RE_NOUN_PHRASE_END = re.compile(
    rf"\s+(?=(?:{MODAL}|is|are|was|were|has|have|agrees?|hereby|to\s+(?!the\b|an?\b|any\b|such\b|its\b|this\b|[A-Z])\w+|if|unless|when|maintain|provide|purchase|as\s+follows)\b)"
)
RE_IF_ANY = re.compile(
    r"\s*(?:any|applicable|so|not|possible|practicable|necessary|requested|required|appropriate|needed|invoiced|asked)(?=\s*[,.;)]|\s+(?:and|or)\b)"
)


RE_TAKES_THAT = re.compile(r"(?:extent|provided|provided,? however|provided,? further|event|case|assuming)$")
RE_THAT = re.compile(r"\s*,?\s*that\s+", re.IGNORECASE)


def get_condition_kind(phrase: str) -> str:
    """:return: "condition", "exception", "override" or "temporal" for a trigger phrase in lower case"""
    for kind, pattern in ((KIND_EXCEPTION, RE_EXCEPTION), (KIND_OVERRIDE, RE_OVERRIDE), (KIND_TEMPORAL, RE_TEMPORAL)):
        if pattern.match(phrase):
            return kind
    return KIND_CONDITION


def _is_leading(text: str, sentence_start: int, start: int) -> bool:
    """:return: whether the clause stands before the clause it governs: "If X, Y", "Y; and if X, Z", "that, if X, Y\""""
    before = text[sentence_start:start]
    marker = RE_LIST_MARKER.match(before)
    if marker:
        before = before[marker.end() :]
    return not before.strip() or bool(
        re.search(
            r"(?:[.;:]|,|\)|\b(?:and|but|or|that|however,?|provided,?))\s*(?:\(?\w{1,4}\)\s*)?$",
            before[-40:],
            re.IGNORECASE,
        )
        or re.fullmatch(r"[^.;:]{0,80}[.:–—-]\s*", before)  # a heading: "13.8 Force Majeure. Except ..."
    )


def find_condition_clause(
    text: str, phrase: str, trigger: tuple[int, int], sentence: tuple[int, int]
) -> tuple[int, int] | None:
    """
    Find the clause which a trigger introduces: "the Tenant fails to pay" of "If the Tenant fails to pay, the Landlord ...".

    :param text: the whole text
    :param phrase: the trigger in lower case
    :param trigger: positions of the trigger
    :param sentence: bounds of its sentence
    """
    start = trigger[1]
    stop = max(sentence[1], start)
    short = RE_IF_ANY.match(text, start, stop)
    if short and phrase in ("if", "as soon as", "when", "where", "unless", "as"):
        return strip_span(text, *short.span())
    if RE_TAKES_THAT.search(phrase) and (that := RE_THAT.match(text, start, stop)):
        start = that.end()  # "to the fullest extent that ..."
    leading = _is_leading(text, sentence[0], trigger[0])
    noun = bool(RE_TAKES_NOUN.match(phrase))
    end = start
    listed = False
    proviso = phrase.startswith("provided")
    for end, kind in iter_breaks(text, start, stop):
        if not text[start:end].strip(" ,:\n"):
            continue
        if kind == "," and proviso:
            continue
        if kind == ",":
            if RE_NEXT_TRIGGER.match(text, end, stop):
                break
            coordinated = RE_COORDINATED.match(text, end, stop)
            if coordinated and not leading:
                continue
            main = RE_MAIN_CLAUSE.match(text, end, stop)
            if main and (leading or noun or re.match(rf",\s*(?:{MODAL}|is|are|has|have|to)\b", main[0])):
                break
        elif kind == ":":
            if noun:
                break
            listed = True
        elif kind == ";":
            if not listed:
                break
        elif kind == "\n":
            following = end + len(text[end:stop]) - len(text[end:stop].lstrip())
            if not (listed or text[end - 1] == ",") or not RE_LIST_MARKER.match(text, following, stop):
                break
        else:
            break
    if not proviso:
        other = RE_OWN_TRIGGER.search(text, start, end)
        if other and text.count("(", start, other.start()) == text.count(")", start, other.start()):
            end = other.start()
    if noun:
        # "the Term (the "Period")", "the Agreement (as defined below)"
        aside = re.compile(r"\s+\((?!\w{1,4}\))(?=\W*(?:the|an?|as|collectively|each|such|this|[A-Z\"“]))").search(
            text, start + 1, end
        )
        if aside:
            end = aside.start()
    if noun and not leading:
        first_comma = text.find(",", start, end)
        verb = RE_NOUN_PHRASE_END.search(text, start + 2, first_comma if first_comma >= 0 else end)
        if verb:
            end = verb.start()
    elif noun:
        verb = RE_NOUN_PHRASE_END.search(text, start + 2, end)
        if verb and "," not in text[start : verb.start()] and re.match(MODAL, text[verb.end() : verb.end() + 8]):
            end = verb.start()
    return strip_span(text, start, end)


def find_governed_clause(
    text: str, trigger: tuple[int, int], clause: tuple[int, int] | None, sentence: tuple[int, int]
) -> tuple[int, int] | None:
    """
    Find what depends on the condition: "the Landlord may terminate" of "If the Tenant fails to pay, the Landlord may terminate".

    It is the rest of the sentence after a leading clause and the words before a trailing one.
    """
    if _is_leading(text, sentence[0], trigger[0]) and clause:
        start = end = clause[1]
        for end, kind in iter_breaks(text, start, sentence[1]):
            if kind in ";.)$\n" and text[start:end].strip(" ,"):
                break
        span = strip_span(text, start, end)
        if span and re.match(r"then\b[\s,]*", text[span[0] : span[1]], re.IGNORECASE):
            span = strip_span(text, span[0] + re.match(r"then\b[\s,]*", text[span[0] :], re.IGNORECASE).end(), span[1])
        if span:
            return span
    start = sentence[0]
    for boundary in re.finditer(r";\s+(?:and\s+|or\s+)?", text[sentence[0] : trigger[0]]):
        start = sentence[0] + boundary.end()
    marker = RE_LIST_MARKER.match(text, start, trigger[0])
    return strip_span(text, marker.end() if marker else start, trigger[0])
