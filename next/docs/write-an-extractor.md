# Write your own extractor

This one finds notice periods such as "30 days' notice" and links each one to the clause it is in.

```python
import re
from decimal import Decimal

from lexnext import Candidate, DurationValue, ExtractorSpec, Link, Part


class NoticePeriod:
    spec = ExtractorSpec(
        id="acme.notice",
        version="1.0.0",
        kinds={"acme.notice_period"},
        locales={"en"},
        relations={"acme.in_clause"},
        view="whitespace",
        triggers={"notice"},
    )
    _pattern = re.compile(r"(?P<count>\d{1,4}) (?P<unit>day|week|month)s?['’]? (?:prior )?notice")

    def extract(self, view, context):
        for m in self._pattern.finditer(view.text):
            place = view.to_source(m.start(), m.end())
            clause = context.document.block_at(place.start, place.end)
            links = (Link(kind="acme.in_clause", block_id=clause.id),) if clause else ()
            yield Candidate(
                kind="acme.notice_period",
                start=m.start(),
                end=m.end(),
                value=DurationValue(Decimal(m["count"]), m["unit"]),
                parts=(Part("count", *m.span("count")),),
                rule_id="days_notice",
                links=links,
            )
```

It reads the `whitespace` view, where each run of spaces and line breaks is one space, so the pattern stays simple. The positions still come back exact:

```python
from lexnext import Block, Document, Engine, Registry, extract

registry = Registry()
registry.add(NoticePeriod())
engine = Engine(registry)

text = "9. Either party may give 30\n    days' notice."
document = Document(text, blocks=[Block("clause-9", "clause", 0, len(text))])
result = extract(document, locale="en", engine=engine)

assert result[0].text == "30\n    days' notice"
assert result.relations[0].target_id == "clause-9"
```

## Test it

```python
from lexnext.testing import check_extractor, check_hostile, check_scaling

check_extractor(NoticePeriod(), [document, "Give 2 weeks' prior notice."], "en")
check_scaling(NoticePeriod(), text)
check_hostile(NoticePeriod(), extra=["30 days "], samples=["within 30 days."])
```

The checks fail with a plain sentence when the extractor gives different answers on different runs, hides results with a wrong trigger, breaks on several threads, or slows down on long or repetitive text.

## Share it

In a package of your own, name a function in the entry points. It is found as soon as the package is installed.

```toml
[project.entry-points."lexnext.plugins"]
acme = "acme_contracts:register"
```

A complete package is in [examples/sample_plugin](../examples/sample_plugin). To add an extractor to this repository, see [CONTRIBUTING.md](../CONTRIBUTING.md).
