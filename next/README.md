# lexnext

Typed facts from legal text, each with an exact position, a record of what found it, and an honest confidence.

This is the MIT core of LexNLP 3.0. It shares no code with the AGPL package in the folder above. One model in it, for clause search, is under Apache 2.0: see [its notes](lexnext/search/model/NOTICE.md). The name is a placeholder.

```python
from lexnext import extract

result = extract(text)
for e in result:
    print(e.kind, e.value, e.start, e.end, e.confidence)
```

- **Exact positions.** `text[e.start:e.end] == e.text`, always, even when an extractor worked on cleaned text.
- **Honest confidence.** `confidence` is a probability measured on labelled documents, or `None`. It is never made up.
- **Typed values.** Exact decimals, partial dates, durations that are never converted, and both readings when a text is ambiguous.
- **Links.** `result.relations` connects uses to definitions, references to clauses, and whatever else plug-ins find.
- **Repeatable.** The same text and versions give the same results and ids.
- **No dependencies** outside the standard library.

Without Python:

| | |
|---|---|
| The main points of one contract | `lexnext contract.docx --format summary` |
| A folder of contracts in one spreadsheet | `python -m lexnext.portfolio contracts/ -o contracts.xlsx` |
| Questions about duties, locally (experimental) | [Try the sample](docs/command-line.md#ask-about-duties-locally) with `python -m lexnext.graph --demo` |
| Questions in plain words | [Ask Claude](docs/assistants.md) about the contracts on your computer |

**New here?** The [quick start](docs/quick-start.md) takes you from nothing to your own contract in five minutes, and the [guides](docs/README.md) show everything else you can do.

The core finds nothing by itself. Extractors, law packs and file readers plug in: see [CONTRIBUTING.md](CONTRIBUTING.md) and [KINDS.md](KINDS.md).

## Many documents

<!-- no-run: starts processes -->
```python
from lexnext import extract_many

if __name__ == "__main__":
    for result in extract_many(texts, locale="en", timeout=30, on_error="collect"):
        ...
```

Results come in input order, one process per processor. Documents are read as they are needed. One that crashes or takes too long becomes an issue on its own result, and the rest carry on.

## JSON

`result.to_json()` writes the `extraction/1` format ([schema](lexnext/core/schema/extraction-1.json)), and `ExtractionResult.from_dict(data, text)` reads it back. Positions count Unicode code points. `document.to_utf16(offset)` converts them for JavaScript.
