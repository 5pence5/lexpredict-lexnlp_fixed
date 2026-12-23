"""Claude models, through Anthropic's own SDK. Needs the ``claude`` extra."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Literal

from lexnext.ai.errors import ContextOverflowError, ModelError
from lexnext.ai.models import Destination, Reply, Request, check_allowed, destination_of

if TYPE_CHECKING:
    import anthropic

type Effort = Literal["low", "medium", "high", "xhigh", "max"]

_URL: Final = "https://api.anthropic.com"


class Claude:
    """A hosted Claude model, such as ``claude-opus-5-6``.

    The address is fixed here. ``ANTHROPIC_BASE_URL`` is ignored, so that a
    setting in the environment cannot change where a document goes. Without
    ``api_key`` the SDK looks for credentials in its usual places.
    """

    def __init__(
        self,
        name: str,
        *,
        allow_send_to: str | None = None,
        api_key: str | None = None,
        base_url: str = _URL,
        context_tokens: int = 200_000,
        effort: Effort | None = None,
        timeout: float = 600.0,
    ) -> None:
        self._name: Final = name
        self._destination: Final = destination_of(base_url)
        self._base_url: Final = base_url
        self._allow_send_to: Final = allow_send_to
        self._api_key: Final = api_key
        self._context_tokens: Final = context_tokens
        self._effort: Final = effort
        self._timeout: Final = timeout
        self._client: anthropic.Anthropic | None = None

    def __repr__(self) -> str:
        return f"Claude({self._name!r})"

    @property
    def name(self) -> str:
        """The model id."""
        return self._name

    @property
    def destination(self) -> Destination:
        """Anthropic's servers, unless another address was given."""
        return self._destination

    @property
    def allow_send_to(self) -> str | None:
        """The host the caller agreed to."""
        return self._allow_send_to

    @property
    def context_tokens(self) -> int:
        """How much one request may hold."""
        return self._context_tokens

    def _connect(self) -> anthropic.Anthropic:
        if self._client is None:
            try:
                import anthropic  # noqa: PLC0415
            except ImportError:
                raise ModelError(
                    "missing_package", "install the 'claude' extra to use Claude models", fatal=True
                ) from None
            self._client = anthropic.Anthropic(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
                http_client=anthropic.DefaultHttpxClient(
                    follow_redirects=False, trust_env=not self._destination.on_this_machine
                ),
            )
        return self._client

    def generate(self, request: Request) -> Reply:
        """Answer one request."""
        check_allowed(self._destination, self._allow_send_to)
        client = self._connect()
        import anthropic  # noqa: PLC0415

        output: dict[str, Any] = {"format": {"type": "json_schema", "schema": dict(request.schema)}}
        if self._effort is not None:
            output["effort"] = self._effort
        try:
            with client.messages.stream(
                model=self._name,
                # Thinking counts towards this limit, so leave room for it.
                max_tokens=max(16_000, 4 * request.max_output_tokens),
                system=request.system,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": request.document or "(no document)",
                                "cache_control": {"type": "ephemeral"},
                            },
                            {"type": "text", "text": request.task},
                        ],
                    }
                ],
                output_config=output,  # type: ignore[arg-type]
            ) as stream:
                message = stream.get_final_message()
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise ModelError("not_authorized", "the credentials were refused", fatal=True) from None
        except anthropic.NotFoundError:
            raise ModelError("not_found", "there is no such model", fatal=True) from None
        except anthropic.BadRequestError as error:
            if "too long" in str(error) or "context" in str(error):
                raise ContextOverflowError from None
            raise ModelError(
                "rejected", "the request was rejected (HTTP 400)", fatal=True
            ) from None
        except anthropic.RateLimitError:
            raise ModelError("rate_limited", "too many requests; try again later") from None
        except anthropic.APITimeoutError:
            raise ModelError("timeout", "the model took too long to reply") from None
        except anthropic.APIStatusError as error:
            if 300 <= error.status_code < 400:
                raise ModelError(
                    "redirected", "the server tried to redirect the request elsewhere", fatal=True
                ) from None
            raise ModelError(
                "server_error", f"the server failed (HTTP {error.status_code})"
            ) from None
        except anthropic.APIConnectionError:
            raise ModelError("unreachable", "the server could not be reached", fatal=True) from None
        except anthropic.AnthropicError:
            raise ModelError("no_credentials", "no credentials were found", fatal=True) from None
        except ValueError:
            raise ModelError("bad_reply", "the reply could not be read") from None
        if message.stop_reason == "schema_enforcement_failed":
            raise ModelError("bad_reply", "the model could not follow the reply format")
        finish: Literal["done", "length", "refusal"] = "done"
        if message.stop_reason == "refusal":
            finish = "refusal"
        elif message.stop_reason in ("max_tokens", "model_context_window_exceeded"):
            finish = "length"
        texts = [block.text for block in message.content if block.type == "text"]
        usage = message.usage
        read = (
            usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0)
        )
        return Reply(
            text=texts[-1] if texts else "",
            model=message.model,
            finish=finish,
            input_tokens=read,
            output_tokens=usage.output_tokens,
        )
