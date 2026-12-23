"""A small HTTP client that cannot be sent somewhere else.

It never follows redirects, because one could carry the document to another
host. It never uses a proxy for an address on this machine, nor for an
unencrypted one, because the proxy could read the document.
"""

from __future__ import annotations

import http.client
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Final
from urllib.parse import urlsplit

from lexnext.ai.errors import ContextOverflowError, ModelError
from lexnext.ai.models import destination_of

_RETRY_STATUS: Final = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_LONGEST_WAIT: Final = 30.0
_LARGEST_REPLY: Final = 32 * 1024 * 1024
_TOO_LONG: Final = re.compile(
    r"context[ _](?:length|limit|size|window)|maximum context|too many tokens|prompt is too long",
    re.IGNORECASE,
)


def says_too_long(detail: str) -> bool:
    """Return whether an error text says that the request did not fit."""
    return _TOO_LONG.search(detail) is not None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def http_error_302(self, *_: object, **__: object) -> None:
        """Do nothing, not even read the new address. ``urllib`` then reports an error."""

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def check_url(url: str, *, allow_plain_http: bool) -> None:
    """Refuse an unencrypted connection to another machine."""
    if (
        urlsplit(url).scheme == "http"
        and not destination_of(url).on_this_machine
        and not allow_plain_http
    ):
        raise ValueError(
            "this address is on another machine and not encrypted; "
            "use https:// or pass allow_plain_http=True"
        )


def post_json(
    url: str,
    body: Mapping[str, Any],
    *,
    headers: Mapping[str, str],
    timeout: float,
    retries: int = 2,
) -> dict[str, Any]:
    """Send JSON and return the JSON object that comes back."""
    handlers: list[urllib.request.BaseHandler] = [_NoRedirect()]
    if destination_of(url).on_this_machine or urlsplit(url).scheme == "http":
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    data = json.dumps(body, ensure_ascii=True).encode("ascii")
    all_headers = {"Content-Type": "application/json", "Accept": "application/json", **headers}
    for attempt in range(retries + 1):
        # A new one each time. ``urllib`` changes it when there is a proxy, and would send
        # the second try unencrypted.
        request = urllib.request.Request(url, data, all_headers)  # noqa: S310 - http(s) only
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(_LARGEST_REPLY + 1)
        except urllib.error.HTTPError as error:
            wait = _wait_for(error, attempt)
            detail = _detail(error)
            if error.code in _RETRY_STATUS and attempt < retries:
                time.sleep(wait)
                continue
            raise _status_error(error.code, detail) from None
        except TimeoutError:
            raise ModelError("timeout", "the model took too long to reply") from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            if isinstance(getattr(error, "reason", None), TimeoutError):
                raise ModelError("timeout", "the model took too long to reply") from None
            if attempt < retries:
                time.sleep(2.0**attempt / 2)
                continue
            raise ModelError(
                "unreachable", "the model server could not be reached", fatal=True
            ) from None
        if len(raw) > _LARGEST_REPLY:
            raise ModelError("bad_reply", "the server's reply was far too large")
        try:
            decoded = json.loads(raw)
        except (ValueError, RecursionError):
            decoded = None
        if not isinstance(decoded, dict):
            raise ModelError("bad_reply", "the server did not return a JSON object")
        return decoded
    raise AssertionError("unreachable")


def _detail(error: urllib.error.HTTPError) -> str:
    with error:
        try:
            return error.read(65536).decode("utf-8", "replace")
        except (http.client.HTTPException, OSError):
            return ""


def _wait_for(error: urllib.error.HTTPError, attempt: int) -> float:
    try:
        asked = float(error.headers.get("Retry-After", ""))
    except ValueError:
        asked = math.nan
    if math.isnan(asked):
        asked = 2.0**attempt
    return min(max(asked, 0.0), _LONGEST_WAIT)


def _status_error(status: int, detail: str) -> ModelError:
    # A server may repeat the prompt in its error, so the detail is never passed on.
    if status == 413 or (status in (400, 422, 500) and says_too_long(detail)):
        return ContextOverflowError()
    if 300 <= status < 400:
        return ModelError(
            "redirected", "the server tried to redirect the request elsewhere", fatal=True
        )
    if status in (401, 403):
        return ModelError(
            "not_authorized", f"the server refused the key (HTTP {status})", fatal=True
        )
    if status == 404:
        return ModelError("not_found", "the server does not know this model or address", fatal=True)
    if status in (400, 422):
        return ModelError(
            "rejected", f"the server rejected the request (HTTP {status})", fatal=True
        )
    return ModelError("server_error", f"the server failed (HTTP {status})")
