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
- **Values** are core values, or your own frozen dataclass after `registry.add_value("obligation.duty", Duty)`. Define it at the top level of a module. No floats (use `Decimal`), and no field called `type`.
- **Unsure between readings?** Put the best in `value` and the others in `alternatives`.
- **Scores:** give `raw_score` and `rule_id`. Never claim a confidence. The core sets it from a measured table, and leaves `None` until there is one.
- **Named pieces** go in `parts`: `Part("actor", start, end)`. Roles may repeat, so three conditions are three parts.
- **Links:** give a candidate a `key` and point to it with `Link(kind="term.refers_to", key="agreement")`. A link can also point to a `block_id` of the document or to an `extraction_id` from `context.results()`. Declare link kinds in `spec.relations`.
- **Other extractors' results:** declare `depends_on` when you cannot work without a kind, or `uses` when it only helps. Then call `context.results("date")`. If you emit `date.effective` yourself, `date` means plain dates only. Two extractors cannot read each other. `engine.unmet()` lists kinds that nothing makes, which finds typing errors.
- **Do only what is asked.** `context.wanted` holds the kinds of yours that the caller or another plug-in uses. If a slow step serves only other kinds, skip it. The results for the wanted kinds must stay the same, and `tests/together` checks this.
- **Slow patterns.** A pattern that can start with only a few characters runs faster with those in front: `(?=[DdMm])(?:december|may)`. `tests/core/test_first_letters.py` fails if the list misses one.
- **Two kinds of position.** `context.results()` and document blocks use positions in the original text. Candidates and parts use positions in the view. Convert with `context.to_view(span)`, or let `context.part("due", extraction)` make the part.
- **Sentences:** declare `optional_layers={"sentences"}` or `{"segments"}` and call `context.layer("sentences")`. A sentence keeps a list with the words that introduce it. A segment is one sentence, heading or list item. Neither includes clause numbers, and page numbers do not cut them. Other layers work the same way. A layer in `layers` that nobody provides stops the whole engine.
- **Clauses:** `lexnext.structure.outline(context.document)` returns the document with its clauses as blocks, the same for text, Word and PDF. Then use `block_at()`, `children()` and `blocks_of("clause")`. It is worked out once, however many extractors ask. `context.document.blocks` holds only what a reader found, and is empty for plain text.
- **Overlaps:** of overlapping results of one kind, the longest stays. Set `nested=True` when overlaps are normal, as for clauses. Set `fallback=True` for an extractor that only fills gaps: any overlapping result of another extractor then wins, unless it is a reference that could not be resolved.
- **Locale** is language, not jurisdiction. All packs for contracts written in English declare `en`, so that they run together. `und` works for any language and always runs. `en-GB` replaces `en` for the same exact kind, so use it only for a better version of the same thing.
- **Data and models** load on first use, through `LazyResource`. If loading takes more than a moment, add a `load()` method that does it, so that batches can load before the clock starts.
- **Never let the order of a `set` reach your output.** It changes between runs. Sort first.

## Readers

A reader is a function that returns a `Document`: `read_docx(source, *, revisions="final") -> Document`.
Fill `blocks` with the kinds in [KINDS.md](KINDS.md#blocks) (and a `Label` for clause numbers), `annotations` (comments, notes, tracked changes), `origins` (where the text was in the file) and `issues` (warnings).

Use the annotation `reading.gap` for a break where text on either side must be read independently, such as a missing PDF page. Each extractor and linker gets a separate `Document` for each run. The engine converts results, parts and evidence back to the positions in the whole text. If a custom value also stores positions, register it with `ValueType(..., shift=...)`. That function takes the value and an offset in code points and returns a copy with that offset added to its positions.

## Checks

    cd next
    uv sync
    uv run pytest
    uv run ruff check . && uv run ruff format --check .
    uv run mypy

`tests/together` runs every extractor over fixed contracts and compares the results with files in `tests/together/expected`, one for each extractor. An extractor may change its results only with a new version, and then you need not touch those files: the core updates them. If the test fails under an unchanged version, either raise yours, or another extractor's results may have changed because of yours. Read the differences, and if they are right, run `uv run python -m tests.together` and commit the files.

Raise an extractor's `version` whenever its results change. Confidence tables are looked up by version, so an old table would otherwise put wrong probabilities on the new results. The command above refuses changed results under an old version.

Every extractor needs these four in its tests:

```python
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling

check_extractor(RefExtractor(), SAMPLES, "en")  # deterministic, thread-safe, survives JSON
check_scaling(RefExtractor(), SAMPLES[0])  # cost grows with length, not its square
check_hostile(RefExtractor(), samples=SAMPLES)  # no endless regular expressions
check_fragments(RefExtractor(), SAMPLES)  # works on text that is cut off
```
