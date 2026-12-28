"""An engine that asks a second reader about pages that are hard to read.

The second reader is a small model that looks at the whole page. It runs in a
server on the same computer, such as ``llama-server`` of llama.cpp, and needs no
graphics card, but it takes about a minute a page without one.
"""

from __future__ import annotations

import base64
import codecs
import io
import json
import math
import struct
import urllib.error
import urllib.request
import zlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Protocol
from urllib.parse import urlsplit

from ._second import said_words, settle
from .doubt import DOUBTFUL, word_risk
from .ocr import OcrEngine, OcrWord, default_engine

if TYPE_CHECKING:
    from .ocr import Picture

_HARD: Final = 0.02
"""A page is read twice when more than this share of its words is doubtful."""
_LARGEST_REPLY: Final = 64 * 1024 * 1024
_HERE: Final = frozenset({"localhost", "127.0.0.1", "::1"})


class SecondReaderError(RuntimeError):
    """The second reader did not answer, or not in a way that can be used."""


class PageModel(Protocol):
    """Writes down what is on the picture of a page."""

    name: str

    def transcribe(self, picture: Picture) -> Sequence[tuple[str, float]]:
        """Return the text of an RGB picture in pieces, each with a probability."""
        ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_: Any, **__: Any) -> None:
        """Follow nothing. ``urllib`` then reports an error."""


class LocalModel:
    """A model behind a server with the chat interface of OpenAI, such as ``llama-server``.

    The page is sent to ``url`` and nowhere else: redirects are refused, and a proxy is never
    used for this computer or for an address without encryption, because it could read the page.
    """

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        *,
        prompt: str = "OCR:",
        seconds: float = 600,
        most_tokens: int = 4000,
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        parts = urlsplit(url)
        handlers: list[urllib.request.BaseHandler] = [_NoRedirect()]
        if parts.scheme == "http" or parts.hostname in _HERE:
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)
        self.name = f"model at {url}"
        self._url = url.rstrip("/") + "/v1/chat/completions"
        self._prompt = prompt
        self._seconds = seconds
        self._most = most_tokens

    def transcribe(self, picture: Picture) -> list[tuple[str, float]]:
        """Send the picture to the server and return its tokens.

        Raises:
            SecondReaderError: The server cannot be reached, or gives no probabilities.
        """
        image = "data:image/png;base64," + base64.b64encode(_png(picture)).decode()
        content = [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": self._prompt},
        ]
        question = {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": self._most,
            "logprobs": True,
        }
        request = urllib.request.Request(  # noqa: S310 - the scheme is checked above
            self._url, json.dumps(question).encode(), {"Content-Type": "application/json"}
        )
        try:
            with self._opener.open(request, timeout=self._seconds) as reply:
                raw = reply.read(_LARGEST_REPLY + 1)
            if len(raw) > _LARGEST_REPLY:
                raise ValueError("the reply is far too large")
            answer: Any = json.loads(raw)
            choice = answer["choices"][0]
            if not isinstance(choice, dict) or choice.get("finish_reason") in {
                "length",
                "content_filter",
            }:
                raise ValueError("the transcription was cut short")
            return _tokens(choice["logprobs"]["content"])
        except (
            OSError,
            ValueError,
            LookupError,
            TypeError,
            OverflowError,
            RecursionError,
        ) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()  # it holds the connection open
            raise SecondReaderError(f"no usable answer from the {self.name}: {error}") from error


def _tokens(tokens: Any) -> list[tuple[str, float]]:
    """Decode characters split across tokens with the least confidence of their bytes."""
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("the model returned no tokens")
    decoder = codecs.getincrementaldecoder("utf-8")()
    out: list[tuple[str, float]] = []
    pending = 1.0
    for piece in tokens:
        token, score = piece["token"], piece["logprob"]
        if (
            not isinstance(token, str)
            or type(score) not in (int, float)
            or not -math.inf < score <= 0
        ):
            raise ValueError("expected a token with a finite, nonpositive log probability")
        probability = math.exp(score)
        data = piece.get("bytes")
        if data is None:
            data = token.encode()
        elif not isinstance(data, list) or any(type(n) is not int for n in data):
            raise ValueError("invalid token bytes")
        text = decoder.decode(bytes(data))
        if text and pending < 1:
            out.append((text[0], min(pending, probability)))
            pending = 1.0
            text = text[1:]
        if text:
            out.append((text, probability))
        if decoder.getstate()[0]:
            pending = min(pending, probability)
    decoder.decode(b"", final=True)
    if not out:
        raise ValueError("the model returned no text")
    return out


class SecondOpinion:
    """Reads with one engine, and lets a model check the pages that are hard to read.

    The model never adds a word where the engine saw none. Where both agree, a word
    counts as sure. Where they differ, the better reading is taken, and the other one is
    kept in the attribute ``other_reading`` of the word's origin.
    """

    def __init__(
        self, model: PageModel, engine: OcrEngine | None = None, *, always: bool = False
    ) -> None:
        self._model = model
        self._engine = engine or default_engine()
        self._always = always
        self.name = f"{self._engine.name} and {model.name}"

    def read(self, picture: Picture) -> list[OcrWord]:
        """Return the words of a picture, as the engine alone reads them."""
        return self._engine.read(picture)

    def review(self, picture: Picture, words: Sequence[OcrWord]) -> Sequence[OcrWord]:
        """Let the model check the words of a picture that is the right way up."""
        doubtful = sum(word_risk(w.confidence) >= DOUBTFUL for w in words)
        if not words or (not self._always and doubtful <= _HARD * len(words)):
            return words
        return settle(words, said_words(self._model.transcribe(picture)))


def _png(picture: Picture) -> bytes:
    """Write an RGB picture as a PNG file."""
    high, wide = picture.shape[:2]
    # A page at reading resolution can be tens of megabytes. Compress the rows as
    # they arrive so we need only one uncompressed row in addition to the picture.
    encoder = zlib.compressobj(1)
    compressed = io.BytesIO()
    for row in picture:
        compressed.write(encoder.compress(b"\0" + row[:, :3].tobytes()))
    compressed.write(encoder.flush())
    parts = (
        (b"IHDR", struct.pack(">IIBBBBB", wide, high, 8, 2, 0, 0, 0)),
        (b"IDAT", compressed.getvalue()),
        (b"IEND", b""),
    )
    output = [b"\x89PNG\r\n\x1a\n"]
    for kind, data in parts:
        crc = zlib.crc32(data, zlib.crc32(kind))
        output.extend((struct.pack(">I", len(data)), kind, data, struct.pack(">I", crc)))
    return b"".join(output)
