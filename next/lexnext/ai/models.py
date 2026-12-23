"""What a model is, where it runs, and what may be sent to it."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from lexnext.ai.errors import SendingNotAllowedError


@dataclass(frozen=True, slots=True)
class Destination:
    """Where the text goes when a model is called."""

    host: str
    """Host name, such as ``api.example.com``."""
    on_this_machine: bool
    """True only for loopback addresses. Another machine on the office network is not this one."""


@dataclass(frozen=True, slots=True)
class Request:
    """One question to a model. Models have no tools and see nothing else."""

    system: str
    document: str
    """The part that repeats between requests, so that it can be cached."""
    task: str
    schema: Mapping[str, Any]
    """JSON Schema the reply must follow."""
    max_output_tokens: int

    def __repr__(self) -> str:
        return f"Request(characters={self.characters})"

    @property
    def characters(self) -> int:
        """How much text is sent."""
        return len(self.system) + len(self.document) + len(self.task)

    @property
    def fingerprint(self) -> str:
        """SHA-256 of everything that is sent."""
        parts = [self.system, self.document, self.task, self.schema, self.max_output_tokens]
        text = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


@dataclass(frozen=True, slots=True)
class Reply:
    """What a model returned."""

    text: str
    model: str
    """The exact model that answered, as the server names it."""
    finish: Literal["done", "length", "refusal"] = "done"
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __repr__(self) -> str:
        return f"Reply(model={self.model!r}, finish={self.finish!r}, characters={len(self.text)})"


@runtime_checkable
class Model(Protocol):
    """Anything that can answer a :class:`Request`."""

    @property
    def name(self) -> str:
        """The model's name."""
        ...

    @property
    def destination(self) -> Destination:
        """Where the text goes."""
        ...

    @property
    def allow_send_to(self) -> str | None:
        """The host the caller agreed to, if it is not this machine."""
        ...

    @property
    def context_tokens(self) -> int:
        """How many tokens fit in one request, the reply included."""
        ...

    def generate(self, request: Request) -> Reply:
        """Answer, or raise :class:`~lexnext.ai.errors.ModelError`."""
        ...


# Letters of any script, for international names, but nothing that parsers disagree about.
_HOST: Final = re.compile(r"[\w.:-]{1,253}")


def destination_of(url: str) -> Destination:
    """Read the destination from a base URL. Nothing is looked up on the network."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("the address must start with http:// or https:// and name a host")
    if "@" in parts.netloc:
        raise ValueError("the address must not contain a user name or password")
    if not _HOST.fullmatch(parts.hostname):
        raise ValueError("the host name in the address is not valid")
    return Destination(parts.hostname.lower(), _is_loopback(parts.hostname))


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_allowed(destination: Destination, allow_send_to: str | None) -> None:
    """Raise unless the text stays here or the caller named exactly this host."""
    if destination.on_this_machine:
        return
    if allow_send_to is not None and allow_send_to.lower() == destination.host:
        return
    raise SendingNotAllowedError(
        f"this model runs on {destination.host}, so using it sends your document there. "
        f"If you want that, pass allow_send_to={destination.host!r}"
    )


_WORST_CHARACTERS_PER_TOKEN: Final = 3


def estimate_tokens(text: str) -> int:
    """Return a cautious, high guess of how many tokens a text takes."""
    if text.isascii():
        return len(text) // _WORST_CHARACTERS_PER_TOKEN + 1
    plain = sum(char.isascii() for char in text)
    return plain // _WORST_CHARACTERS_PER_TOKEN + 1 + (len(text) - plain)


def was_cut_short(request: Request, input_tokens: int | None) -> bool:
    """Return whether a server read clearly less than it was sent.

    Some servers drop the start of a long prompt without saying so. Every word
    takes at least about one token, so a much lower count means text was lost.
    """
    if not input_tokens:
        return False
    words = sum(len(part.split()) for part in (request.system, request.document, request.task))
    return input_tokens < words * 0.8
