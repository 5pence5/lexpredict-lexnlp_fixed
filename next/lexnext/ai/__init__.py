"""Optional: ask a language model about a document, and check every quote.

Nothing here runs unless you build a model and pass it in. A model on another
machine also needs ``allow_send_to`` with that machine's name.
"""

from lexnext.ai.asking import Asker, ask, ask_many, fill
from lexnext.ai.checking import SupportCheck, Verdict
from lexnext.ai.claude import Claude
from lexnext.ai.errors import (
    AIError,
    ContextOverflowError,
    MaskLeakError,
    ModelError,
    SendingNotAllowedError,
)
from lexnext.ai.extractor import FieldExtractor
from lexnext.ai.fields import Field
from lexnext.ai.hints import ChooseHints, Hint
from lexnext.ai.models import Destination, Model, Reply, Request
from lexnext.ai.ollama import Ollama
from lexnext.ai.openai_compatible import OpenAICompatible
from lexnext.ai.planted import words_for_ai
from lexnext.ai.prompts import Claim
from lexnext.ai.quotes import QuoteFinder
from lexnext.ai.reading import Mask
from lexnext.ai.recording import Recorder, Replay
from lexnext.ai.results import (
    Answer,
    Call,
    FieldResult,
    Filled,
    Found,
    Quote,
    Statement,
    Unconfirmed,
)
from lexnext.ai.searching import ClauseSearch, WordSearch

__all__ = [
    "AIError",
    "Answer",
    "Asker",
    "Call",
    "ChooseHints",
    "Claim",
    "Claude",
    "ClauseSearch",
    "ContextOverflowError",
    "Destination",
    "Field",
    "FieldExtractor",
    "FieldResult",
    "Filled",
    "Found",
    "Hint",
    "Mask",
    "MaskLeakError",
    "Model",
    "ModelError",
    "Ollama",
    "OpenAICompatible",
    "Quote",
    "QuoteFinder",
    "Recorder",
    "Replay",
    "Reply",
    "Request",
    "SendingNotAllowedError",
    "Statement",
    "SupportCheck",
    "Unconfirmed",
    "Verdict",
    "WordSearch",
    "ask",
    "ask_many",
    "fill",
    "words_for_ai",
]
