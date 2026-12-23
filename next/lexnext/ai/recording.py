"""Record a model's replies and play them back, for tests and repeatable results."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Final

from lexnext.ai.errors import ModelError
from lexnext.ai.models import Destination, Model, Reply, Request


class Recorder:
    """Passes requests on and appends each reply to a file.

    The file holds the replies, which quote the document. Treat it as
    confidential as the document. The requests are stored only as hashes.
    """

    def __init__(self, model: Model, path: str | Path) -> None:
        self._model: Final = model
        self._path: Final = Path(path)
        self._lock: Final = threading.Lock()

    @property
    def name(self) -> str:
        """The name of the recorded model."""
        return self._model.name

    @property
    def destination(self) -> Destination:
        """Where the recorded model runs."""
        return self._model.destination

    @property
    def allow_send_to(self) -> str | None:
        """The host the caller agreed to."""
        return self._model.allow_send_to

    @property
    def context_tokens(self) -> int:
        """The context of the recorded model."""
        return self._model.context_tokens

    def generate(self, request: Request) -> Reply:
        """Answer and record."""
        reply = self._model.generate(request)
        line = json.dumps({"request": request.fingerprint, **asdict(reply)}, ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8", errors="surrogatepass") as file:
            file.write(line + "\n")
        return reply


class Replay:
    """Answers from a recording. Never contacts anything."""

    def __init__(
        self, path: str | Path, *, name: str = "replay", context_tokens: int = 8192
    ) -> None:
        self._name: Final = name
        self._context_tokens: Final = context_tokens
        self._replies: Final[dict[str, Reply]] = {}
        with Path(path).open(encoding="utf-8", errors="surrogatepass") as file:
            for line in filter(str.strip, file):
                data = json.loads(line)
                fingerprint = data.pop("request")
                self._replies[fingerprint] = Reply(**data)

    @property
    def name(self) -> str:
        """The name given to the recording."""
        return self._name

    @property
    def destination(self) -> Destination:
        """Return this machine."""
        return Destination("localhost", on_this_machine=True)

    @property
    def allow_send_to(self) -> str | None:
        """Not needed."""
        return None

    @property
    def context_tokens(self) -> int:
        """Must equal that of the recorded model, or the requests will differ."""
        return self._context_tokens

    def generate(self, request: Request) -> Reply:
        """Return the recorded reply."""
        reply = self._replies.get(request.fingerprint)
        if reply is None:
            raise ModelError("not_recorded", "this request is not in the recording", fatal=True)
        return reply
