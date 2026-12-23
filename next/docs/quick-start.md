# Quick start

<!-- needs: money, obligation -->
```python
from lexnext import extract

contract = """The Supplier shall deliver the Goods within 30 days.
The Buyer shall pay the Supplier £12,500.00 on delivery."""

result = extract(contract)
for found in result:
    print(found.kind, repr(found.text), found.start, found.end)

assert result.of_kind("money")[0].text == "£12,500.00"
assert len(result.of_kind("obligation")) == 2
```

That looks for everything the installed extractors know. `lexnext.supported()` lists it.

## Say what you know

The language is worked out from the text. Say it yourself when you can, because a region settles more than a language does: `en-GB` and `en-US` read 1/2/2027 differently.

<!-- needs: money, obligation -->
```python
result = extract(contract, locale="en-GB", kinds=["money"])
assert {found.kind.split(".")[0] for found in result} == {"money"}
```

If the text is too short to tell, or in a language nobody wrote extractors for, you hear about it. You never get a quiet, empty answer.

```python
from lexnext import UnknownLanguageError, extract

try:
    extract("12345")
except UnknownLanguageError as error:
    print(error)
```

## What you get

Each result has:

| Field | Meaning |
|---|---|
| `kind` | What it is, such as `money` |
| `text`, `start`, `end` | The exact words and where they are: `document[start:end] == text` |
| `value` | The meaning as a typed value, or `None` if it could not be settled |
| `alternatives` | Other valid readings, when the text is ambiguous |
| `parts` | Named pieces, such as who must do something |
| `confidence` | The measured chance of being right, or `None` if nobody has measured it |
| `provenance` | Which extractor, version and rule found it |

`result.relations` holds the links between results, and `result.issues` anything you should know about.

## Files

<!-- file: contract.txt -->
```python
from lexnext import extract, open_document

document = open_document("contract.txt")
result = extract(document)
assert result.document.source_id == "contract.txt"
```

`open_document` reads text files, and Word and PDF files when their readers are installed.
