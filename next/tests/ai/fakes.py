"""A model whose replies are written in the test."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable

from lexnext.ai import Destination, Reply, Request, prompts

type Said = str | dict | list | Reply | Exception
type Script = Callable[[Request], Said]

BLINDS = (prompts.BLIND, prompts.BLIND_OPEN)
HERE = Destination("localhost", on_this_machine=True)


class Fake:
    """Answers from functions. Records every request.

    ``read`` answers requests that show the document, ``judge`` those of the second look.
    ``adds`` answers what was left out. By default nothing was.
    ``writes`` writes the answer again. By default it gives nothing, and the first one stays.
    ``blind`` answers the look that does not see the claim. By default it agrees with ``judge``.
    """

    def __init__(
        self,
        read: Script | Said,
        judge: Script | Said = "yes",
        *,
        blind: Script | Said | None = None,
        adds: Script | Said | None = None,
        writes: Script | Said | None = None,
        name: str = "fake",
        context_tokens: int = 8192,
        destination: Destination = HERE,
        allow_send_to: str | None = None,
    ) -> None:
        self.name = name
        self.context_tokens = context_tokens
        self.destination = destination
        self.allow_send_to = allow_send_to
        self.requests: list[Request] = []
        self._read = read
        self._judge = judge
        self._adds = says() if adds is None else adds
        self._writes = says() if writes is None else writes
        self._blind = blind
        self._lock = threading.Lock()

    def generate(self, request: Request) -> Reply:
        with self._lock:
            self.requests.append(request)
        if request.system in BLINDS:
            return self._answer_blind(request)
        judging = request.system == prompts.JUDGE
        script = self._judge if judging else self._adds if is_completing(request) else self._read
        if request.system == prompts.WRITING:
            script = self._writes
        said = script(request) if callable(script) else script
        if judging and said in ("yes", "no", "unclear"):
            said = {"verdicts": [said] * request.document.count("Asked: ")}
        if isinstance(said, Exception):
            raise said
        if isinstance(said, Reply):
            return said
        return Reply(said if isinstance(said, str) else json.dumps(said), f"{self.name}-1")

    def _answer_blind(self, request: Request) -> Reply:
        said = self._blind(request) if callable(self._blind) else self._blind
        if said is None:
            said = self._judge if self._judge in ("no", "unclear") else self._agreeing(request)
            said = "unclear" if said == "no" else said
        if said in ("yes", "no", "unclear"):
            said = {"reason": "Because.", "answer": said}
        if isinstance(said, Exception):
            raise said
        if isinstance(said, Reply):
            return said
        return Reply(said if isinstance(said, str) else json.dumps(said), f"{self.name}-1")

    def _agreeing(self, request: Request) -> str:
        """The answer that fits what was claimed about this clause."""
        for judged in self.judged:
            for item in judged.document.split("Item ")[1:]:
                asked, said = item.split("Asked: ")[1].split("\nSaid: ")
                if asked in request.task and said.lower().startswith("no\n"):
                    return "no"
        return "yes"

    @property
    def reads(self) -> list[Request]:
        others = (prompts.JUDGE, prompts.WRITING, *BLINDS)
        return [r for r in self.requests if r.system not in others and not is_completing(r)]

    @property
    def completed(self) -> list[Request]:
        return [r for r in self.requests if is_completing(r)]

    @property
    def written(self) -> list[Request]:
        return [r for r in self.requests if r.system == prompts.WRITING]

    @property
    def judged(self) -> list[Request]:
        return [r for r in self.requests if r.system == prompts.JUDGE]

    @property
    def blinded(self) -> list[Request]:
        return [r for r in self.requests if r.system in BLINDS]


def in_turn(*replies: Script | Said) -> Script:
    """Give one reply after another. Asking once more is an error."""
    waiting = iter(replies)

    def script(request: Request) -> Said:
        reply = next(waiting, None)
        assert reply is not None, "one request too many"
        return reply(request) if callable(reply) else reply

    return script


def says(*statements: tuple[str, str | list[str]]) -> dict:
    """An answer to an open question, as (statement, quotes)."""
    return {"statements": [{"quotes": _list(q), "statement": s} for s, q in statements]}


NOTHING = says()


def points(*statements: tuple[str, str | list[str]]) -> Script:
    """An answer that points at the numbered pieces in which these words stand."""

    def script(request: Request) -> Said:
        lines = [line for line in request.document.splitlines() if line.startswith("[")]

        def number(words: str) -> int:
            return next(int(line[1 : line.index("]")]) for line in lines if words in line)

        return {
            "statements": [
                {"pieces": [number(q) for q in _list(quotes)], "statement": said}
                for said, quotes in statements
            ]
        }

    return script


def gives(**fields: list[tuple[object, str | list[str]]]) -> dict:
    """Values of fields, as (value, quotes)."""
    return {
        name: [{"quotes": _list(quotes), "value": value} for value, quotes in items]
        for name, items in fields.items()
    }


def _list(quotes: str | list[str]) -> list[str]:
    return [quotes] if isinstance(quotes, str) else quotes


def wanted(request: Request) -> list[str]:
    """The names of the fields a request asks for."""
    return list(request.schema["properties"])


def is_correction(request: Request) -> bool:
    return "An earlier attempt was thrown away" in request.task


def is_completing(request: Request) -> bool:
    return "This answer was given:" in request.task


def filler(topic: str, characters: int = 700) -> str:
    """A paragraph about nothing in particular."""
    line = f"The parties have discussed {topic} at length and in good faith. "
    return (line * (characters // len(line) + 1)).strip()


def long_document(*facts: str) -> str:
    """Each fact in a paragraph of its own, far enough apart for separate small windows."""
    words = ("gardens", "rivers", "mountains", "lanterns", "harbours", "meadows", "orchards")
    parts = []
    for number, fact in enumerate(facts):
        parts += [
            fact,
            *(filler(f"{words[number % len(words)]} {word}") for word in ("in", "on", "by")),
        ]
    return "\n\n".join(parts)
