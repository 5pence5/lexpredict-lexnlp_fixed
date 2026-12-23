"""Search for trigger phrases ("subject to", "no later than") together with the text around them."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Callable, Generator, Iterable
from typing import NamedTuple

import regex as re

from lexnlp.nlp.en.segments.sentences import get_sentence_span_list


class TriggerMatch(NamedTuple):
    phrase: str  # as written, in lower case, with single spaces between the words
    pre: str  # text between the previous trigger (or the start of the sentence) and this one
    post: str  # text between this trigger and the next one (or the end of the sentence)
    coords: tuple[int, int]  # span of ``pre`` and the trigger in the document
    span: tuple[int, int]  # span of the trigger alone
    sentence: tuple[int, int]  # span of the sentence


def join_phrases(phrases: Iterable[str]) -> str:
    """
    :return: alternation of the phrases, the longest first; any whitespace may stand between the words
    """
    ordered = sorted(set(phrases), key=lambda p: (-len(p), p))
    return "|".join(r"\s+".join(re.escape(word) for word in phrase.split()) for phrase in ordered)


def find_triggers(
    text: str, trigger_re: re.Pattern, group: str, accept: Callable[[str, int, int], bool] | None = None
) -> Generator[TriggerMatch]:
    """
    :param accept: called with the text and the span of a match, returns False when it is not a trigger there

    Triggers are matched one sentence at a time. The pattern contains nothing but the phrases and
    their boundaries, so the search time is linear in the length of the text.
    """
    for sentence_start, sentence_end, _ in get_sentence_span_list(text):
        spans = [m.span(group) for m in trigger_re.finditer(text, sentence_start, sentence_end)]
        if accept:
            spans = [span for span in spans if accept(text, *span)]
        next_starts = [*(start for start, _ in spans[1:]), sentence_end][: len(spans)]
        cursor = sentence_start
        for (start, end), next_start in zip(spans, next_starts, strict=True):
            before = text[cursor:start]
            pre = before.strip()
            coords_start = cursor + len(before) - len(before.lstrip()) if pre else start
            yield TriggerMatch(
                phrase=" ".join(text[start:end].lower().split()),
                pre=pre,
                post=text[end:next_start].strip(),
                coords=(coords_start, end),
                span=(start, end),
                sentence=(sentence_start, sentence_end),
            )
            cursor = end
