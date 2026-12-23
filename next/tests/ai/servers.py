"""Real web servers on this machine that play a model server, for tests."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Got:
    """A request that a server received."""

    method: str
    path: str
    headers: dict[str, str]
    raw: bytes

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.raw)


@dataclass
class Answer:
    """What a server sends back. A dict becomes JSON."""

    body: dict | bytes = b""
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def raw(self) -> bytes:
        return self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode()


class Server:
    """Answers with a function and records every request. Use it in a ``with`` block."""

    def __init__(self, answer: Callable[[Got], Answer] | Answer) -> None:
        self.got: list[Got] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def handle_one(self) -> None:
                size = int(self.headers.get("Content-Length") or 0)
                got = Got(self.command, self.path, dict(self.headers), self.rfile.read(size))
                server.got.append(got)
                said = answer(got) if callable(answer) else answer
                self.send_response(said.status)
                for name, value in {"Content-Length": str(len(said.raw)), **said.headers}.items():
                    self.send_header(name, value)
                with contextlib.suppress(OSError):  # The client may have given up.
                    self.end_headers()
                    self.wfile.write(said.raw)

            do_GET = do_POST = do_CONNECT = handle_one  # noqa: N815

            def log_message(self, *_: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def __enter__(self) -> Server:
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.01,))
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()

    @property
    def paths(self) -> list[str]:
        return [got.path for got in self.got]

    def saw(self, text: str) -> bool:
        """Whether a text reached this server in any part of a request."""
        return any(text in f"{got.path} {got.headers} {got.raw!r}" for got in self.got)


def in_turn(*answers: Answer) -> Callable[[Got], Answer]:
    """Give one answer after another."""
    waiting = iter(answers)
    return lambda _: next(waiting)


# Anthropic's streaming format


def event(name: str, **data: Any) -> bytes:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode()


def claude_events(text: str = '{"statements": []}', stop: str | None = "end_turn") -> list[bytes]:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test-1",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 5,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 100,
            "output_tokens": 1,
        },
    }
    half = len(text) // 2
    return [
        event("message_start", message=message),
        event("content_block_start", index=0, content_block={"type": "text", "text": ""}),
        *(
            event("content_block_delta", index=0, delta={"type": "text_delta", "text": part})
            for part in (text[:half], text[half:])
        ),
        event("content_block_stop", index=0),
        event(
            "message_delta",
            delta={"stop_reason": stop, "stop_sequence": None},
            usage={"output_tokens": 7},
        ),
        event("message_stop"),
    ]


def sse(*events: bytes) -> Answer:
    return Answer(b"".join(events), headers={"Content-Type": "text/event-stream"})
