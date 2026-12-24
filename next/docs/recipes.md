# Recipes

The first block sets up a small extractor, so that the examples work without any others.

```python
import re

from lexnext import Candidate, Engine, ExtractorSpec, MoneyValue, Registry, extract


class Pounds:
    spec = ExtractorSpec(
        id="docs.pounds",
        version="1.0.0",
        kinds={"money"},
        locales={"en"},
    )

    def extract(self, view, context):
        for m in re.finditer(r"£(\d+)", view.text):
            yield Candidate(
                kind="money", start=m.start(), end=m.end(), value=MoneyValue(int(m[1]), "GBP")
            )


registry = Registry()
registry.add(Pounds())
engine = Engine(registry)
text = "The fee is £500 and the deposit is £200."
result = extract(text, locale="en", engine=engine)
```

## Add up amounts, exactly

Amounts are decimals, so there are no rounding surprises.

```python
total = sum(found.value.amount for found in result.of_kind("money"))
assert str(total) == "700"
```

## Highlight results in a web page

Python counts characters, and JavaScript counts UTF-16 units. Convert before you send positions to a browser.

```python
marks = [
    (result.document.to_utf16(found.start), result.document.to_utf16(found.end)) for found in result
]
assert marks == [(11, 15), (35, 39)]
```

## See what in a contract is worth a second look

<!-- no-run: needs a whole contract -->
```python
from lexnext.review import review, to_markdown

result = review(Path("contract.txt").read_text(encoding="utf-8"))
for point in result.points:
    print(point.title, [quote.text for quote in point.quotes])
print(to_markdown(result))
```

It finds contradictions, one-sided terms, time traps and gaps, each with the exact words. Points that may be nothing are in `result.doubtful`. It is no legal advice. [More](../lexnext/review/README.md)

## Save results and load them later

Results do not contain the document. Loading checks that you have the same text.

```python
import json

from lexnext import ExtractionResult

saved = result.to_json()
again = ExtractionResult.from_dict(json.loads(saved), text)
assert again == result
```

The matched words are in the output, so treat it as confidentially as the contract.

## Keep going when an extractor fails

By default a failure raises. With `collect`, the rest carries on and the failure is listed.

```python
result = extract(text, locale="en", engine=engine, on_error="collect")
assert result.issues == ()
```

## Work through many documents

<!-- no-run: starts processes, and needs a main guard -->
```python
from pathlib import Path

from lexnext import extract_many, open_document

if __name__ == "__main__":
    documents = (open_document(path) for path in Path("contracts").glob("*.txt"))
    for result in extract_many(documents, locale="en", timeout=30, on_error="collect"):
        print(result.document.source_id, len(result), result.issues)
```

It uses every processor, reads documents only as it needs them, and returns results in order. If you have very many small documents, `max_pending=200` makes it faster.

## Only trust measured results

<!-- setup: from lexnext import extract -->
```python
sure = extract(text, locale="en", engine=engine, min_confidence=0.9, on_uncalibrated="drop")
assert len(sure) == 0  # Nobody has measured this extractor yet.
```

Without `on_uncalibrated`, this raises an error, because filtering on a number that does not exist would hide things.

## Find the parties with a model on your own machine

The rules miss many parties in forms, templates and agreements between public bodies. Gemma 4 E4B, a free model of 5 GB, finds far more: 81% against 35% on 122 public contracts, compared with labels that AI made and no person has checked. Nothing leaves your machine. Fetch it once with `ollama pull gemma4:e4b`. These figures are for that version. The guide to [optional models](models.md) uses `gemma4:e4b-it-qat`, which was measured on questions.

<!-- no-run: needs Ollama and the model -->
```python
from lexnext import Engine, Registry
from lexnext.ai import Ollama
from lexnext.core.api import load_plugins
from lexnext.extractors.parties.plugin import register_with_model

registry = Registry()
load_plugins(registry, skip={"extractors.parties"})
register_with_model(registry, Ollama("gemma4:e4b"))
result = Engine(registry).extract(text, locale="en")
check_first = [
    party for party in result.of_kind("party") if party.provenance.rule_id == "model_only"
]
```

[How well each way works, and faster settings](../lexnext/extractors/parties/README.md#choose-how-to-find-the-parties).

## See what a contract says after its amendments (experimental)

```python
from lexnext.inforce import read_history

contract = "SUPPLY AGREEMENT\n\n1. Price. The price is $5 per crate.\n\n2. Term. Two years.\n"
amendment = (
    "AMENDMENT NO. 1 TO SUPPLY AGREEMENT\n\nThis Amendment No. 1 is effective as of May 1, 2024.\n\n"
    '1. Section 1 of the Agreement is hereby amended by replacing "$5" with "$6".\n'
)
history = read_history(contract, [amendment])
version = history.on("2024-06-30")
assert version.clause("1") == "1. Price. The price is $6 per crate."
assert version.changes[0].amendment == "amendment 1"
assert not version.unclear  # always look here first
```

Files work too: pass a `Path` for each. [What to rely on, and how well it works](../lexnext/inforce/README.md).
