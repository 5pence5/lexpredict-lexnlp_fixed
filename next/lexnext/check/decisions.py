"""Ask an open decision model that runs on this computer.

Decision models pick one of a few given answers and say how sure they are of each.
llama.cpp's ``llama-server`` runs them and answers at ``/v1/systemone``. This file only
needs the standard library. See the README for the model that was measured.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Final
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .checker import Reading

STRICTLY: Final = (
    "Read the statement strictly against the passage, checking who, what, how much, when, "
    "under which condition, and whether it is really a duty, right, ban, sum, party or "
    "definition as the statement says."
)
_QUESTION: Final = f"{STRICTLY} Does the passage bear the statement out?"
ANSWERS: Final = {
    "supported": "Every part of the statement is what the passage says",
    "open": (
        "The passage does not settle it, or part of the statement is missing from the passage"
    ),
    "contradicted": (
        "The passage says something else: a wrong person, amount, time, kind or meaning"
    ),
}
_HERE: Final = frozenset({"localhost", "127.0.0.1", "::1"})


def plain(text: str) -> str:
    """Take the force out of words such as ``<|im_end|>``, which steer the model."""
    return text.replace("<|", "＜|").replace("|>", "|＞")  # noqa: RUF001


def question(passage: str, statement: str) -> dict[str, Any]:
    """Return what is sent for one passage and statement."""
    passage = plain(passage).replace("<<", "⟦").replace(">>", "⟧")
    return {
        "state": (
            f"CONTRACT PASSAGE (the words at issue are inside ⟦ ⟧):\n{passage}\n\n"
            f"STATEMENT ABOUT THE WORDS AT ISSUE:\n{plain(statement)}"
        ),
        "questions": {
            "q": {"type": "choice", "instructions": _QUESTION, "criteria": dict(ANSWERS)}
        },
    }


class DecisionServer:
    """A decision model behind ``llama-server``, asked one claim at a time.

    Contracts are private, so an address outside this computer is refused unless
    ``allow_remote`` is set.
    """

    def __init__(
        self,
        address: str = "http://127.0.0.1:8080",
        *,
        timeout: float = 120,
        allow_remote: bool = False,
    ) -> None:
        parts = urlsplit(address)
        if parts.scheme not in {"http", "https"}:
            msg = f"The address must start with http:// or https://, not {address!r}"
            raise ValueError(msg)
        if parts.hostname not in _HERE and not allow_remote:
            msg = f"{parts.hostname} is not this computer. Contract text would leave it."
            raise ValueError(msg)
        self.address = address.rstrip("/") + "/v1/systemone"
        self.timeout = timeout
        # A proxy from the environment would carry the text away from this computer.
        self._opener = build_opener() if allow_remote else build_opener(ProxyHandler({}))

    def read(self, pairs: Sequence[tuple[str, str]]) -> list[Reading | None]:
        """Return one reading for each pair, or None where it is too long for the server."""
        return [self._ask(passage, statement) for passage, statement in pairs]

    def _ask(self, passage: str, statement: str) -> Reading | None:
        body = json.dumps(question(passage, statement)).encode()
        request = Request(self.address, body, {"Content-Type": "application/json"})  # noqa: S310
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                shares = json.load(response)["answers"]["q"]["probabilities"]
        except HTTPError as e:
            with e:
                said = e.read().decode(errors="replace")
            if "too large to process" in said or "exceed" in said:
                return None
            e.add_note(f"The server said: {said[:500]}")
            raise
        return Reading(*(float(shares[name]) for name in Reading._fields))
