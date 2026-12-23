# Adding to this package

The import name `lexnext` is a placeholder. Python 3.13 or later, standard library only at run time.

## Two rules that protect the MIT licence

1. Never open `lexnlp/` or notes that quote it, and never import anything outside this folder. A test enforces the second part.
2. Write down where every table, word list and dataset came from in a `SOURCES.md` next to it: address, licence, date.

## Where things go

    next/
      lexnext/
        core/                 the part everything plugs into; imports nothing below
        extractors/<name>/    one folder per extractor family
        packs/<code>/         one folder per jurisdiction: uk, eu, us
        readers/<name>/       files to Document
        <feature>/            things that use results: graph, demo, tools
      tests/                  same layout as lexnext/
      KINDS.md                names of kinds, relations, parts and layers

Use relative imports inside your folder. Import everything else from `lexnext`.

## Plugging in

Put a `plugin.py` with a `register` function in your folder. It is found by itself, so there is no list to edit.

```python
# lexnext/extractors/refs/plugin.py
import re

from lexnext import Candidate, ExtractorSpec, Registry, TextValue


class RefExtractor:
    spec = ExtractorSpec(
        id="refs.plain",
        version="1.0.0",
        kinds=frozenset({"ref"}),
        locales=frozenset({"en"}),
        triggers=frozenset({"REF-"}),
    )
    _pattern = re.compile(r"REF-([0-9]{4})")

    def extract(self, view, context):
        for m in self._pattern.finditer(view.text):
            yield Candidate(
                kind="ref", start=m.start(), end=m.end(), value=TextValue(m[1]), rule_id="plain"
            )


def register(registry: Registry) -> None:
    registry.add(RefExtractor())
```

- **Positions** are code points in `view.text`, end excluded. Never give the text. The engine takes it from the document.
- **Spans** are not empty and have no whitespace at either end. A mistake is an error, not a repair.
- **Values** are core values, or your own frozen dataclass after `registry.add_value("obligation.duty", Duty)`. No floats: use `Decimal`.
- **Unsure between readings?** Put the best in `value` and the others in `alternatives`.
- **Scores:** give `raw_score` and `rule_id`. Never claim a confidence. The core sets it from a measured table, and leaves `None` until there is one.
- **Named pieces** go in `parts`: `Part("actor", start, end)`. Roles may repeat, so three conditions are three parts.
- **Links:** give a candidate a `key` and point to it with `Link(kind="term.refers_to", key="agreement")`. A link can also point to a `block_id` of the document or to an `extraction_id` from `context.results()`. Declare link kinds in `spec.relations`.
- **Other extractors' results:** declare `depends_on` when you cannot work without a kind, or `uses` when it only helps. Then call `context.results("date")`.
- **Structure:** `context.document.blocks` holds clauses, headings and tables when a reader found them. It is empty for plain text.
- **Overlaps:** of overlapping results of one kind, the longest stays. Set `nested=True` when overlaps are normal, as for clauses.
- **Locale** is language, not jurisdiction. All packs for contracts written in English declare `en`, so that they run together. `en-GB` replaces `en` for the same exact kind, so use it only for a better version of the same thing.
- **Data and models** load on first use, through `LazyResource`.

## Readers

A reader is a function that returns a `Document`: `read_docx(source, *, revisions="final") -> Document`.
Fill `blocks` (with `Label` for clause numbers), `annotations` (comments, notes, tracked changes), `origins` (where the text was in the file) and `issues` (warnings).

## Checks

    cd next
    uv sync
    uv run pytest
    uv run ruff check . && uv run ruff format --check .
    uv run mypy

Every extractor needs these three in its tests:

```python
from lexnext.testing import check_extractor, check_hostile, check_scaling

check_extractor(RefExtractor(), SAMPLES, "en")  # deterministic, thread-safe, survives JSON
check_scaling(RefExtractor(), SAMPLES[0])  # cost grows with length, not its square
check_hostile(RefExtractor())  # no endless regular expressions
```
