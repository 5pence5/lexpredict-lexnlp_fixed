"""Find where a clause or a noun phrase of a contract sentence ends.

The functions work on character positions of the original text and only move forward, so the time is linear in
the length of the clause. They know nothing about definitions, conditions or constraints: the callers do.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

MAX_CLAUSE_CHARS = 3000

MODAL = r"(?:shall|will|may|must|can|could|should|would|might|cannot)"
FINITE_VERB = (
    rf"(?:{MODAL}|is|are|was|were|has|have|had|does|do|did|agrees?|hereby|acknowledges?|represents?|warrants?"
    r"|undertakes?|ends?|begins?|commences?|lapses?|covenants?|remains?|becomes?|constitutes?|includes?|means?|makes?|contains?|accepts?|grants?"
    r"|applies|apply|expires?|terminates?|continues?|survives?|appoints?|assigns?|reserves?|requires?|provides?)"
)

RE_ABBREVIATION_END = re.compile(
    r"(?:\b(?:[A-Za-z]|Inc|Corp|Co|Ltd|Ste|St|Ave|Blvd|Rd|No|Nos|Sec|Secs|Art|Arts|Mr|Mrs|Ms|Dr|Jr|Sr|vs?|cf|al|etc|approx"
    r"|Esq|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec|U\.S|i\.e|e\.g|a\.m|p\.m)|^)\.$"
)
RE_SENTENCE_RESUMES = re.compile(r"[\"“‘'(\[]*(?:[A-Z]|\d|\[)|\([a-z]{1,4}\)\s")
# "(a)", "(iii)", "1.2", "4." at the start of a line
RE_LIST_MARKER = re.compile(
    r"[^\S\n]*(?P<marker>\([A-Za-z]{1,5}\)|\(\d{1,3}\)|\d{1,3}(?:\.\d{1,3})+\.?|\d{1,3}\.|[A-Za-z]\)|[•\-–o·])\s+"
)
RE_BLANK_LINE = re.compile(r"\n[^\S\n]*(?:\n\s*|$)")
RE_OPEN_END = re.compile(r"(?:[:,;–—-]|\b(?:and|or|the|of|to|by|a|an|in|for|with|that|any|on))\s*$")


def marker_class(marker: str) -> str:
    """:return: a key shared by the markers of one list: "(a)" and "(b)", "1.1" and "1.12", "(i)" and "(iv)\""""
    body = marker.strip("().")
    if marker[0] not in "(" and marker[-1] == ")":
        return "a)"
    if "." in body:
        return "1." * (body.count(".") + 1)
    if body.isdigit():
        return "(1)" if marker[0] == "(" else "1."
    if not body.isalpha():
        return body
    roman = len(body) > 1 and not body.lower().strip("ivx")
    kind = "i" if roman or body.lower() in ("i", "v", "x") else "a"
    return f"({kind.upper() if body.isupper() else kind})"


def is_sentence_end(text: str, dot: int, abbreviation: re.Pattern = RE_ABBREVIATION_END) -> bool:
    """:return: whether the full stop at ``dot`` closes a sentence rather than an abbreviation or a number"""
    after = dot + 1
    while after < len(text) and text[after] in "\"”’')":
        after += 1
    if after >= len(text):
        return True
    if not text[after].isspace():
        return False
    if abbreviation.search(text[max(0, dot - 12) : dot + 1]):
        # "... laws of the U.S. The Buyer" stays ambiguous; a new paragraph does not
        return bool(RE_BLANK_LINE.match(text, after))
    resume = after
    while resume < len(text) and text[resume].isspace():
        resume += 1
    return resume >= len(text) or bool(RE_SENTENCE_RESUMES.match(text, resume))


def iter_breaks(
    text: str, start: int, end: int, abbreviation: re.Pattern = RE_ABBREVIATION_END
) -> Generator[tuple[int, str]]:
    """
    Yield the places outside any brackets where a clause which starts at ``start`` may end.

    :return: (position, kind), kind is "," ";" ":" "." "\\n" (blank line) or ")" (closes a bracket opened before
        ``start``). The generator stops after "." and ")", and reports ``end`` as "$".
    """
    depth = 0
    pos = start
    end = min(end, len(text), start + MAX_CLAUSE_CHARS)
    while pos < end:
        char = text[pos]
        if char in "([":
            depth += 1
        elif char in ")]":
            # "(a)" and "a)" open nothing, but a lone ")" closes the bracket around the clause
            if depth == 0:
                if not re.search(r"(?:^|\s)\(?\w{1,3}$", text[max(start - 1, pos - 4) : pos]):
                    yield pos, ")"
                    return
            else:
                depth -= 1
        elif char == "\n":
            blank = RE_BLANK_LINE.match(text, pos, end)
            if blank:
                depth = 0  # a bracket is not left open across paragraphs
                yield pos, "\n"
                pos = max(blank.end(), pos + 1)
                continue
        elif depth == 0 and char in ",;:":
            # not "1,000" and "9:30"
            if not (text[pos - 1 : pos].isdigit() and text[pos + 1 : pos + 2].isdigit()):
                yield pos, char
        elif char == "." and depth == 0 and is_sentence_end(text, pos, abbreviation):
            yield pos, "."
            return
        pos += 1
    yield end, "$"


def strip_span(text: str, start: int, end: int, extra: str = "") -> tuple[int, int] | None:
    """:return: the span without surrounding whitespace, trailing ``.,;:`` and ``extra``; None when nothing is left"""
    while start < end and (text[start].isspace() or text[start] in ",:" + extra):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ",;:" + extra):
        end -= 1
    if end > start and text[end - 1] == "." and not RE_ABBREVIATION_END.search(text[max(start, end - 12) : end]):
        end -= 1
    return (start, end) if end > start else None
