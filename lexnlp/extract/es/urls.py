"""URL extraction for Spanish texts.

Finds addresses with a scheme ("https://www.boe.es/eli/es/lo/2018/12/05/3"), with "www." and bare domains under the
top-level domains common in Spanish documents ("sede.agenciatributaria.gob.es"). The punctuation of the sentence is not
part of an address, and the domain of an email address is not a URL.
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

_TLD_PTN = r"(?:com|org|net|edu|gob|gov|gub|mil|int|info|eu|es|cat|gal|eus|mx|ar|cl|co|pe|uy|py|bo|ec|ve|cr|pa|gt|hn|ni|sv|cu|do)"
URL_PTN_RE = re.compile(
    r"(?<![\w@./-])"
    r"(?:(?:https?|ftp)://[^\s<>\"«»“”]++"
    r"|www\d{0,2}\.[^\s<>\"«»“”]++"
    rf"|(?=[\w.-]{{0,300}}?[a-z]{{2}}[\w-]*+\.{_TLD_PTN}(?!\w))(?:[a-z0-9][a-z0-9-]{{0,62}}+\.){{1,5}}{_TLD_PTN}(?![\w@-]|\.\w)(?:/[^\s<>\"«»“”]*+)?)",
    re.IGNORECASE,
)
_PAIRS = {")": "(", "]": "[", "}": "{"}


def _trim(url: str) -> str:
    """Remove the punctuation behind an address, but keep "(b)" at its end."""
    while url:
        last = url[-1]
        if last in ".,;:!?'’‘*…" or (last in _PAIRS and url.count(last) > url.count(_PAIRS[last])):
            url = url[:-1]
        else:
            break
    return url


def get_url_annotations(text: str) -> Generator[UrlAnnotation]:
    """Yield the URLs of a text."""
    for match in URL_PTN_RE.finditer(text):
        url = _trim(match.group())
        if "." not in url:
            continue
        yield UrlAnnotation(coords=(match.start(), match.start() + len(url)), url=url, text=url, locale="es")


def get_url_annotation_list(text: str) -> list[UrlAnnotation]:
    """Return the URLs of a text; see :func:`get_url_annotations`."""
    return list(get_url_annotations(text))


def get_urls(text: str) -> Generator[str]:
    """Yield the URLs of a text as strings."""
    for annotation in get_url_annotations(text):
        yield annotation.url


def get_url_list(text: str) -> list[str]:
    """Return the URLs of a text as strings."""
    return list(get_urls(text))
