"""Models behind the widely copied ``/chat/completions`` interface.

It is spoken by OpenAI and by local servers such as llama.cpp, vLLM and LM Studio.
"""

from __future__ import annotations

import re
from typing import Any, Final, Literal, TypeGuard

from lexnext.ai.errors import ContextOverflowError, ModelError
from lexnext.ai.http import check_url, post_json
from lexnext.ai.models import (
    Destination,
    Reply,
    Request,
    check_allowed,
    destination_of,
    was_cut_short,
)
from lexnext.ai.ollama import cloud_of


class OpenAICompatible:
    """A model at a ``/chat/completions`` address.

    A server on this machine counts as local. If it is a gateway that forwards
    requests to someone else, this class cannot know that. It does know the names
    that Ollama forwards to its own servers, such as ``model:cloud``.
    """

    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        context_tokens: int,
        api_key: str | None = None,
        allow_send_to: str | None = None,
        allow_plain_http: bool = False,
        timeout: float = 600.0,
        temperature: float | None = None,
        token_limit_field: Literal["max_tokens", "max_completion_tokens"] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        check_url(base_url, allow_plain_http=allow_plain_http)
        self._base_url: Final = base_url.rstrip("/")
        server = destination_of(base_url)
        cloud = cloud_of(name) if server.on_this_machine else None
        self._destination: Final = cloud or server
        if api_key and not (api_key.isascii() and api_key.isprintable()):
            # Python's own error for this would show the key.
            raise ValueError("the key contains a line break or another character no key has")
        self._name: Final = name
        self._context_tokens: Final = context_tokens
        self._api_key: Final = api_key
        self._allow_send_to: Final = allow_send_to
        self._timeout: Final = timeout
        self._temperature: Final = temperature
        self._extra: Final = dict(extra_body or {})
        is_openai = self._destination.host == "api.openai.com"
        self._limit_field: Final = token_limit_field or (
            "max_completion_tokens" if is_openai else "max_tokens"
        )
        if is_openai:
            self._extra.setdefault("store", False)

    def __repr__(self) -> str:
        return f"OpenAICompatible({self._name!r}, base_url={self._base_url!r})"

    @property
    def name(self) -> str:
        """The model's name on the server."""
        return self._name

    @property
    def destination(self) -> Destination:
        """The host in the address."""
        return self._destination

    @property
    def allow_send_to(self) -> str | None:
        """The host the caller agreed to."""
        return self._allow_send_to

    @property
    def context_tokens(self) -> int:
        """How much the model can read at once."""
        return self._context_tokens

    def generate(self, request: Request) -> Reply:
        """Answer one request."""
        check_allowed(self._destination, self._allow_send_to)
        body: dict[str, Any] = {
            **self._extra,
            "model": self._name,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": f"{request.document}\n\n{request.task}"},
            ],
            self._limit_field: request.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": dict(request.schema)},
            },
        }
        if self._temperature is not None:
            body["temperature"] = self._temperature
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        data = post_json(
            f"{self._base_url}/chat/completions", body, headers=headers, timeout=self._timeout
        )
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(choice, dict) or not isinstance(message, dict):
            raise ModelError("bad_reply", "the server returned no message")
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        read, written = usage.get("prompt_tokens"), usage.get("completion_tokens")
        read = read if isinstance(read, int) else None
        if was_cut_short(request, read):
            raise ContextOverflowError("the server read only part of the request")
        reason = choice.get("finish_reason")
        finish: Literal["done", "length", "refusal"] = "done"
        if message.get("refusal") or reason == "content_filter":
            finish = "refusal"
        elif reason == "length":
            finish = "length"
        content = message.get("content")
        answered_by = data.get("model")
        return Reply(
            text=content if isinstance(content, str) else "",
            model=answered_by if _is_name(answered_by) else self._name,
            finish=finish,
            input_tokens=read,
            output_tokens=written if isinstance(written, int) else None,
        )


def _is_name(value: object) -> TypeGuard[str]:
    """Tell a model's name from text, which must not end up in the audit trail."""
    return isinstance(value, str) and re.fullmatch(r"[\w.:/@+-]{1,200}", value) is not None
