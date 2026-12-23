"""Every error the core raises on purpose.

No message ever contains document text. Each class can be pickled, because
batch workers send them back to the calling process.
"""

from __future__ import annotations


class CoreError(Exception):
    """Base class of all errors raised by the core."""


class UngroundedSpanError(CoreError, ValueError):
    """A view span has no counterpart in the source text."""


class DuplicateIdError(CoreError, ValueError):
    """Something with the same id or name is already registered."""


class ConfigurationError(CoreError, ValueError):
    """The registered plug-ins do not fit together."""


class DependencyCycleError(ConfigurationError):
    """Extractors depend on each other in a circle."""


class UnknownKindError(CoreError, ValueError):
    """No registered plug-in produces the kind that was asked for."""


class UnknownExtractorError(CoreError, ValueError):
    """No plug-in with the id that was asked for is registered."""


class UnsupportedLocaleError(CoreError, ValueError):
    """The kind exists, but not for the locale that was asked for."""


class UnknownLanguageError(CoreError, ValueError):
    """No locale was given, and the text does not settle its language."""


class UncalibratedError(CoreError, ValueError):
    """``min_confidence`` was used on results that have no confidence."""


class ExtractorError(CoreError, RuntimeError):
    """A plug-in failed, or returned something that breaks the rules."""

    def __init__(self, extractor_id: str, reason: str) -> None:
        super().__init__(extractor_id, reason)
        self.extractor_id = extractor_id
        self.reason = reason

    def __str__(self) -> str:
        return f"{self.extractor_id}: {self.reason}"


class PluginLoadError(CoreError, RuntimeError):
    """An installed plug-in could not be loaded."""


class WorkerStartError(CoreError, RuntimeError):
    """A batch worker stopped before it was ready to take documents."""


class WorkerCrashError(CoreError, RuntimeError):
    """A batch worker died while it was working on a document."""


class DocumentTimeoutError(CoreError, TimeoutError):
    """A document took longer than the time limit of the batch."""


class InvalidCandidateError(CoreError, ValueError):
    """A candidate breaks a rule. The engine reports it as an ExtractorError."""
