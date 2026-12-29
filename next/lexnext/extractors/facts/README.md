# Parties, time limits and dates with a small model

The rules read parties and times from the wording they know. This optional extractor runs them first, then adds what a small local model sees and the rules do not:

- **parties**, in contracts where the rules find fewer than two (`rule_id` "model-party")
- **time limits** with no number or an unusual wording, such as "in advance of the hire" (`rule_id` starts with "model-")
- **what a date is for**: `date.agreement`, `date.effective`, `date.expiry` or `date.signature` instead of a plain `date` (`rule_id` "model-date"). The rules now find most signature dates themselves; the model adds others, but only whole dates that stand near a signature or its labels (a page's "last modified" date is left out). Where the rules take a signature date as the date of the contract, both `date.agreement` and `date.signature` are returned
- **which other times are time limits**: "during the Term" or "monthly" can limit a duty or not. Where the model sees a limit, the result keeps its kind and gets the attribute `time_limit`

For all time limits in one list, deadlines and marked results together, call `time_limits(result)` from `lexnext.extractors.facts`.

Nothing that the rules find is dropped, and no value comes from the model. It only points at words. Numbers, dates and directions are then read by the rules.

For parties alone, a local language model does far better if you can run one: see [the party reader](../parties/README.md#choose-how-to-find-the-parties).

## Use

The model is not in this repository or in the package. With a model folder:

```python
from lexnext import Engine, Registry
from lexnext.core.api import load_plugins
from lexnext.extractors.facts import register_with

registry = Registry()
load_plugins(registry, skip={"extractors.parties", "extractors.deadlines"})
register_with(registry, "path/to/contract-facts")
result = Engine(registry).extract(text, locale="en-GB")
```

It takes the place of the party and the time extractor, so leave those out, as above. It needs the `models` extra. Without the packages or the folder there is an error, never a silent fall back to rules alone.

`FactExtractor` also takes any object with a `facts(text)` method that returns `Facts`, so another model can be put in its place.

## How it works

One encoder reads the text once, in pieces of 1,024 tokens that overlap by half. Small layers on top mark each token: party mentions, time limits, the event a limit counts from, and dates with their purpose. One more layer says which mentions are the same party, so "Acme Ltd" and "the Supplier" become one.

A wording counts as a party only if the model marks it as one in at least half of the places where it is used, or with 90% certainty if it is used once. A party that shares a name with one from the rules is not added. Nor is any party added where the rules already find two: there the model's extra parties are more often wrong than right.

The model was also trained on money, percentages, durations and defined terms. The rules agree with the labels more often on those, so the plug-in leaves them alone.

## Limits

- English contracts only.
- `raw_score` is not a probability. It has not been measured against a person's answers.
- Shape, training and figures: see `MODEL_CARD.md`.
