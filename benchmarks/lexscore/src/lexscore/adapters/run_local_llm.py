"""Ask an open language model that runs on this machine, through llama.cpp.

Set LEXSCORE_MODEL to a GGUF file. Every type is asked for in one go, and
answers are kept in LEXSCORE_LLM_CACHE, so scoring another type is instant.
Nothing leaves the machine.
"""

import hashlib
import json
import os
from pathlib import Path

from protocol import serve

TYPES = {
    "date": "a complete calendar date (day, month and year). value: YYYY-MM-DD",
    "duration": "a length of time with a number and unit, such as thirty (30) days. value: number and unit, such as "
    "30 day, 5 business_day, 6 month, 2 year",
    "money": "an amount of money, such as $5 million. value: currency code and plain number, such as USD 5000000",
    "percent": "a percentage, words and figures together, such as fifty percent (50%). value: the number, such as 50",
    "definition": "a term where it is defined, without quote marks. value: empty",
    "party": "the full legal name of a party to the document, wherever it is written in full. value: empty",
    "party_role": 'the label the text gives a party where it introduces it, such as Landlord in (the "Landlord"). '
    "value: that party's full legal name",
    "obligation": "the words that say someone must act, such as shall, must or agrees to. value: who must act, or none",
    "prohibition": "the words that say someone must not act, such as shall not. value: who must not act, or none",
    "permission": "the words that say someone may act, such as may or is entitled to. value: who may act, or none",
    "exemption": "the words that say someone need not act or is not liable, such as shall not be required to. "
    "value: who is free, or none",
}
PROMPT = (
    "Find every item of these types in the contract excerpt.\n"
    + "\n".join(f"- {name}: {meaning}" for name, meaning in TYPES.items())
    + "\n\nCopy each quote exactly from the excerpt, as short as possible. List items in the order they appear, and list "
    "repeats again. A place can have two types. Answer with JSON only.\n\nExcerpt:\n"
)
SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"enum": list(TYPES)},
                    "quote": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["type", "quote", "value"],
            },
        }
    },
    "required": ["items"],
}


#: A label type that is asked for under another name.
SAME = {"party_label": "party_role"}


def positions(text, items):
    """Find quotes in order. A quote that is not in the text is dropped."""
    cursor = 0
    for item in items:
        quote = item["quote"].strip()
        start = text.find(quote, cursor) if quote else -1
        if start < 0 and quote:
            start = text.find(quote)
        if start >= 0:
            cursor = start + 1
            yield start, start + len(quote), item["value"].strip() or None


def complete(answer):
    """Read the answer. One that was cut off or got stuck still counts up to its last whole item."""
    try:
        return json.loads(answer)["items"]
    except ValueError:
        end = answer.rfind("},")
        return json.loads(answer[: end + 1] + "]}")["items"] if end > 0 else []


def build(capability, language):
    capability = SAME.get(capability, capability)
    if capability not in TYPES or language != "en":
        raise NotImplementedError
    path = os.environ["LEXSCORE_MODEL"]
    cache = Path(os.environ.get("LEXSCORE_LLM_CACHE", "lexscore-llm-cache")) / Path(path).stem
    cache.mkdir(parents=True, exist_ok=True)
    model = None

    def ask(text):
        nonlocal model
        kept = cache / (hashlib.sha256((PROMPT + text).encode()).hexdigest() + ".json")
        if not kept.exists():
            if model is None:
                from llama_cpp import Llama

                model = Llama(path, n_ctx=8192, n_threads=os.cpu_count(), seed=0, verbose=False)
            reply = model.create_chat_completion(
                [{"role": "user", "content": PROMPT + text}],
                response_format={"type": "json_object", "schema": SCHEMA},
                temperature=0,
                max_tokens=1500,
            )
            kept.write_text(reply["choices"][0]["message"]["content"], encoding="utf-8")
        return complete(kept.read_text(encoding="utf-8"))

    return lambda text: positions(text, [item for item in ask(text) if item["type"] == capability])


if __name__ == "__main__":
    serve(build)
