"""Term candidates for the definition model, and the features the model judges them by.

The model never draws boundaries. It only accepts or rejects spans which are already well formed,
so a term it returns always starts and ends where the drafter's quotes or brackets do.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from dataclasses import dataclass

import regex as re

from lexnlp.extract.en.definition_structure import DefinitionSpan, find_definition_spans

MAX_TERM_LENGTH = 120
# neighbouring tokens the model sees on each side of a candidate
WINDOW = 4
CONTEXT_LENGTH = 200

# a pair which closes and then opens, ” ... “, encloses what stands between two quotations
RE_QUOTED = re.compile(r"(?:[\"“„]|”(?=[^\"“”„\n]*[”\"]))\s*(?P<term>[^\"“”„\n]{1,120}?)[\s,.;]*[\"“”]")
RE_BRACKETED = re.compile(
    r"\(\s*(?:(?:the|each|collectively|together|individually|hereinafter|an?)[\s,]+){0,3}"
    r"(?P<term>\p{Lu}[\w&'’\-]*(?:[ ][\w&'’\-]+){0,6})\s*\)"
)
RE_TOKEN = re.compile(r"\w+|[^\w\s]|\n[ \t]*\n")
RE_DIGIT = re.compile(r"\d")
RE_LETTER = re.compile(r"\p{L}")


@dataclass(frozen=True, slots=True)
class DefinitionCandidate:
    """
    A span which may be a defined term.

    ``source`` is ``quoted`` or ``bracketed`` for a span found by its punctuation, or ``rule`` for one
    only the rules found. ``structure`` is what the rules know about the term, if they accept it.
    """

    span: tuple[int, int]
    source: str
    structure: DefinitionSpan | None = None


def find_candidates(text: str) -> list[DefinitionCandidate]:
    """List every span in ``text`` which is punctuated like a defined term, in text order."""
    by_rules = {item.term_span: item for item in find_definition_spans(text)}
    found: dict[tuple[int, int], DefinitionCandidate] = {}
    for source, pattern in (("quoted", RE_QUOTED), ("bracketed", RE_BRACKETED)):
        for match in pattern.finditer(text, overlapped=source == "quoted"):
            span = match.span("term")
            term = match["term"]
            if len(term) <= MAX_TERM_LENGTH and RE_LETTER.search(term) and span not in found:
                found[span] = DefinitionCandidate(span, source, by_rules.pop(span, None))
    for span, item in by_rules.items():
        found[span] = DefinitionCandidate(span, "rule", item)
    return [found[span] for span in sorted(found)]


def _shape(token: str) -> str:
    return RE_DIGIT.sub("0", token.lower()) if token.strip() else "<blank>"


def get_features(text: str, candidate: DefinitionCandidate) -> dict[str, float | str]:
    """
    Describe a candidate by its own form and by the words around it.

    What the rules say about it is left out, so the model is a second opinion and not an echo.
    """
    start, end = candidate.span
    term = text[start:end]
    words = term.split()
    before = [_shape(m[0]) for m in RE_TOKEN.finditer(text, max(0, start - CONTEXT_LENGTH), start)]
    after = [_shape(m[0]) for m in RE_TOKEN.finditer(text, end, end + CONTEXT_LENGTH)]
    preceding = text[max(0, start - CONTEXT_LENGTH) : start]
    features: dict[str, float | str] = {
        "source": candidate.source,
        "words": str(min(len(words), 8)),
        "capitals": round(sum(w[0].isupper() for w in words) / max(len(words), 1), 1),
        "first_capital": float(term[0].isupper()),
        "all_capitals": float(term.isupper()),
        "has_digit": float(bool(RE_DIGIT.search(term))),
        "first_word": _shape(words[0]),
        "bracketed": float(preceding.rfind("(") > preceding.rfind(")")),
    }
    for i in range(1, WINDOW + 1):
        features[f"before_{i}"] = before[-i] if len(before) >= i else "<start>"
        features[f"after_{i}"] = after[i - 1] if len(after) >= i else "<end>"
    features["before_12"] = f"{features['before_2']} {features['before_1']}"
    features["after_12"] = f"{features['after_1']} {features['after_2']}"
    features["after_23"] = f"{features['after_2']} {features['after_3']}"
    for token in set(before[-10:]):
        features[f"near_before={token}"] = 1.0
    for token in set(after[:10]):
        features[f"near_after={token}"] = 1.0
    return features
