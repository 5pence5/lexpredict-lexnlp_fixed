# Passages that answer CUAD's 41 questions

An optional extractor. A small network reads the whole contract once and marks the words that answer 41 questions that lawyers ask when they review a contract: who the parties are, when it ends, which law governs it, whether liability is capped, and so on. They are the questions of [CUAD](https://www.atticusprojectai.org/cuad), a set of 510 contracts that people marked.

The kind of a result is `passage.` and the question, such as `passage.governing_law` or `passage.cap_on_liability`. `NAMES` lists the questions and `KINDS` their kinds. The value is CUAD's own name for the question.

**A passage is not a clause.** It is a name, a date, or the sentence or two that answers. `clause.<type>` from the clause extractor covers a whole clause. Both can be used together, and passages of different kinds may overlap.

## Use

The model is not in this repository or in the package. With a model folder:

```python
from lexnext import Engine, Registry
from lexnext.core.api import load_plugins
from lexnext.extractors.passages import register_with

registry = Registry()
load_plugins(registry)
register_with(registry, "path/to/contract-passages")
result = Engine(registry).extract(text, locale="en", kinds=["passage.cap_on_liability"])
```

`engine_with_models` finds the folder too. The extra `models` is needed. Without its packages or the folder there is an error, never silence.

It costs about 1.5 seconds for 50,000 characters on four processor cores, however many of the questions you ask, and nothing if you ask for none of its kinds. For an average contract of CUAD's test (47,000 characters) that is 1.4 seconds.

`PassageExtractor(folder, least=0.3)` returns less certain passages as well. The usual limit is 0.6.

## How good it is

On CUAD's official test, 102 contracts and 2,643 answers marked by people, with this extractor, the 32M model and the usual limit: **it finds 60% of the answers, and 80% of what it returns is right**. A passage counts as right when it shares half of its words with the answer, as in CUAD's own script. That script also accepts any longer passage around the name of a party. Without that, it is 51% and 73%.

| | Found | Right | Answers |
|---|--:|--:|--:|
| Governing law | 92% | 90% | 90 |
| Agreement date | 86% | 82% | 93 |
| Expiration date | 83% | 83% | 83 |
| Parties | 79% | 91% | 543 |
| Anti-assignment | 69% | 85% | 137 |
| Cap on liability | 64% | 87% | 118 |
| Audit rights | 59% | 86% | 105 |
| Exclusivity | 45% | 69% | 78 |
| Insurance | 38% | 75% | 117 |
| Change of control | 15% | 53% | 62 |

All 41 are in `MODEL_CARD.md`.

- **No passage does not mean that the contract is silent.** Four answers in ten are missed.
- Rare questions are weak. Of 20 answers on licences from affiliates of the licensor, 15 on not soliciting customers and 5 on source code escrow, it found none.
- The contracts are in English and nearly all are commercial contracts from US filings. It has not been measured on others.
- `raw_score` is the network's own score, not a probability, and `confidence` stays empty.
