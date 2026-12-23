"""Errors of the language-model layer. No message ever contains document text."""

from __future__ import annotations

from typing import Final

from lexnext.core.errors import CoreError


class AIError(CoreError):
    """Base class of all errors raised by the language-model layer."""


class SendingNotAllowedError(AIError, PermissionError):
    """Text would leave this machine, and the caller has not named that host."""


class MaskLeakError(AIError, RuntimeError):
    """A masked name was about to be sent. The request was stopped."""


class ModelError(AIError, RuntimeError):
    """A model could not be reached or gave no usable reply.

    ``code`` is stable. ``fatal`` errors, such as a rejected key, would hit every
    request, so they are raised. Others are recorded on the answer.
    """

    def __init__(self, code: str, message: str, *, fatal: bool = False) -> None:
        super().__init__(code, message)
        self.code: Final = code
        self.message: Final = message
        self.fatal: Final = fatal

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def __reduce__(self) -> tuple[object, ...]:
        return _rebuild, (type(self), self.code, self.message, self.fatal)


class ContextOverflowError(ModelError):
    """The request was longer than the model can read at once."""

    def __init__(self, message: str = "the request does not fit the model's context") -> None:
        super().__init__("context_overflow", message)


def _rebuild(cls: type[ModelError], code: str, message: str, fatal: bool) -> ModelError:
    if cls is ContextOverflowError:
        return ContextOverflowError(message)
    return cls(code, message, fatal=fatal)
