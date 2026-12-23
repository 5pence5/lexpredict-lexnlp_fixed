"""Models served by Ollama."""

from __future__ import annotations

import re
import threading
from typing import Any, Final

from lexnext.ai.errors import ContextOverflowError, ModelError, SendingNotAllowedError
from lexnext.ai.http import check_url, post_json
from lexnext.ai.models import (
    Destination,
    Reply,
    Request,
    check_allowed,
    destination_of,
    was_cut_short,
)

_CLOUD_NAME: Final = re.compile(r":\s*(?:[^/:]*-)?cloud\s*", re.IGNORECASE)


def cloud_of(name: str) -> Destination | None:
    """Return Ollama's own servers if the name alone makes Ollama forward the request.

    For ``model:cloud`` and ``model:8b-cloud`` it forwards every request, even the
    question what the model is, so the answer need not say that it is remote.
    """
    if _CLOUD_NAME.fullmatch(name, max(name.rfind(":"), 0)):
        return Destination("ollama.com", on_this_machine=False)
    return None


class Ollama:
    """A model in Ollama, by default on this machine.

    Ollama can also list *cloud* models, which run on its makers' servers
    although the address is still ``localhost``. Before any text is sent, the
    server is asked whether the model is one of those. If so, it needs
    ``allow_send_to`` like any other hosted model.
    """

    def __init__(
        self,
        name: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        context_tokens: int = 8192,
        allow_send_to: str | None = None,
        allow_plain_http: bool = False,
        timeout: float = 600.0,
        keep_alive: str = "10m",
    ) -> None:
        check_url(base_url, allow_plain_http=allow_plain_http)
        self._base_url: Final = base_url.rstrip("/")
        self._name: Final = name
        self._context_tokens: Final = context_tokens
        self._allow_send_to: Final = allow_send_to
        self._timeout: Final = timeout
        self._keep_alive: Final = keep_alive
        self._lock: Final = threading.Lock()
        self._final: Destination | None = None
        self._can_think = False

    def __repr__(self) -> str:
        return f"Ollama({self._name!r}, base_url={self._base_url!r})"

    @property
    def name(self) -> str:
        """The model's name in Ollama."""
        return self._name

    @property
    def allow_send_to(self) -> str | None:
        """The host the caller agreed to."""
        return self._allow_send_to

    @property
    def context_tokens(self) -> int:
        """The context Ollama is told to use."""
        return self._context_tokens

    @property
    def destination(self) -> Destination:
        """Where the text really goes. Asks the server once. No document text is sent for this."""
        with self._lock:
            if self._final is None:
                server = destination_of(self._base_url)
                check_allowed(server, self._allow_send_to)
                cloud = cloud_of(self._name)
                if cloud is not None:
                    check_allowed(cloud, self._allow_send_to)
                about = self._post("/api/show", {"model": self._name})
                capabilities = about.get("capabilities")
                self._can_think = isinstance(capabilities, list) and "thinking" in capabilities
                self._final = cloud or _remote(about, server) or server
            return self._final

    def generate(self, request: Request) -> Reply:
        """Answer one request."""
        check_allowed(self.destination, self._allow_send_to)
        body: dict[str, Any] = {
            "model": self._name,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": f"{request.document}\n\n{request.task}"},
            ],
            "format": dict(request.schema),
            "stream": False,
            "keep_alive": self._keep_alive,
            # Without these two, Ollama drops the start of a long prompt and says nothing.
            "truncate": False,
            "shift": False,
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_ctx": self._context_tokens,
                "num_predict": request.max_output_tokens,
            },
        }
        if self._can_think:
            body["think"] = False
        data = self._post("/api/chat", body)
        remote = _remote(data, self.destination)
        if remote is not None and remote != self.destination:
            # Too late for this request, but no other one will follow it.
            with self._lock:
                self._final = remote
            if remote.host != (self._allow_send_to or "").lower():
                raise SendingNotAllowedError(
                    f"Ollama passed this request on to {remote.host} without having said "
                    "that it would. Nothing more will be sent"
                )
        message = data.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise ModelError("bad_reply", "Ollama returned no message")
        # This count includes the tokens that came from Ollama's cache.
        read = _count(data, "prompt_eval_count")
        if was_cut_short(request, read):
            raise ContextOverflowError("the server read only part of the request")
        return Reply(
            text=text,
            model=self._name,
            finish="length" if data.get("done_reason") == "length" else "done",
            input_tokens=read,
            output_tokens=_count(data, "eval_count"),
        )

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return post_json(self._base_url + path, body, headers={}, timeout=self._timeout)


def _count(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    return value if isinstance(value, int) else None


def _remote(data: dict[str, Any], server: Destination) -> Destination | None:
    host = data.get("remote_host")
    if not host and not data.get("remote_model"):
        return None
    try:
        remote = destination_of(str(host))
    except ValueError:
        # It says the model is remote but not where. Never treat that as local.
        return Destination("an unnamed remote host", on_this_machine=False)
    # To a server elsewhere, "localhost" is that server.
    return server if remote.on_this_machine else remote
