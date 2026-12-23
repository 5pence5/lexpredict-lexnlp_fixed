"""Web addresses in German text.

Found are addresses with a scheme ("https://www.bgbl.de/xaver"), with "www." and bare domains under the top-level domains
that are common in the German-speaking countries ("gesetze-im-internet.de/bgb"). The punctuation of the sentence and the
domain of an email address are not reported.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.url_annotation import UrlAnnotation

_TLD = (
    r"(?:de|at|ch|li|lu|eu|com|org|net|info|biz|gov|edu|int|io|berlin|hamburg|koeln|cologne|bayern|nrw|saarland|ruhr|wien|tirol"
    r"|swiss|zuerich|gmbh|online|shop|legal)"
)
_REST = r"[^\s<>\"»«„“”‚‘|]"
URL_PTN_RE = re.compile(
    rf"(?<![\w@./-])(?:(?i:https?|ftp)://{_REST}++|(?i:www)\d{{0,2}}\.{_REST}++"
    rf"|(?:[\p{{L}}\d][\p{{L}}\d-]{{0,62}}+\.){{0,4}}[\p{{L}}\d][\p{{L}}\d-]{{1,62}}+\.{_TLD}(?![\w@-]|\.\w)(?:/{_REST}*+)?)"
)
_PAIRS = {")": "(", "]": "[", "}": "{"}


def _trim(url: str) -> str:
    """Remove the punctuation behind an address, but keep "(b)" at its end."""
    while url:
        last = url[-1]
        if last not in ".,;:!?'’*…" and (last not in _PAIRS or url.count(last) <= url.count(_PAIRS[last])):
            break
        url = url[:-1]
    return url


def get_url_annotations(text: str) -> Generator[UrlAnnotation]:
    for match in URL_PTN_RE.finditer(text):
        url = _trim(match.group())
        if "." in url.removeprefix("www."):
            yield UrlAnnotation(coords=(match.start(), match.start() + len(url)), url=url, text=url, locale="de")


def get_url_annotation_list(text: str) -> list[UrlAnnotation]:
    return list(get_url_annotations(text))


def get_urls(text: str) -> Generator[str]:
    for annotation in get_url_annotations(text):
        yield annotation.url


def get_url_list(text: str) -> list[str]:
    return list(get_urls(text))
