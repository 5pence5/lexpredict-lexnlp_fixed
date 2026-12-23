# Obligations, rights and prohibitions

Finds who must, may or must not do what, for whom, when, and with which conditions and exceptions. Every part is an exact span of the text.

```python
from lexnext.extractors.obligations import extract

text = "Unless Buyer objects, Supplier shall deliver the Goods to Buyer within 30 days."
norm = extract(text).norms[0]
norm.kind  # 'obligation'
norm.bearer.text  # 'Supplier'
norm.action.text  # 'deliver the Goods to Buyer'
norm.exceptions[0].text  # 'Unless Buyer objects'
norm.timing[0].text  # 'within 30 days'
```

Through the core, the kinds are `obligation`, `prohibition`, `permission`, `exemption` and `consequence` (see `KINDS.md`).

## What to expect

- `bearer` is empty when the text does not say who: "All invoices shall be paid in euro."
- Each item of a labelled list is its own norm, with the shared opening's actor and conditions.
- `timing` is the raw phrase. Working out due dates is the deadlines extractor's job.
- A `Consequence` is what follows from a failure when nobody is told to act: "Overdue sums bear interest at 5%."
- Definitions, facts, predictions and "shall be deemed" clauses are left out on purpose.

## How it works

`tokens.py` splits the text and finds list labels. `triggers.py` finds the words that give force ("shall not", "hereby grants"). `subjects.py` finds who they apply to, with the help of `people.py`. `judge.py` turns away definitions, facts and predictions. `phrases.py` finds conditions, exceptions and timing. `engine.py` runs these and builds the records. There is no model and no randomness.

## Measured agreement

Against labels written by an AI and not checked by a person, on passages from CUAD contracts:

| F1 | Tuning half | Held-out half |
| --- | --- | --- |
| Finds the norm | 0.943 | 0.868 (precision 0.937, recall 0.808) |
| ... with the right kind | 0.937 | 0.860 |
| ... and the right actor | 0.905 | 0.793 |
| ... and the right action | 0.824 | 0.708 |
| Counterparties | 0.704 | 0.638 |
| Conditions | 0.731 | 0.759 |
| Exceptions | 0.883 | 0.797 |
| Timing | 0.760 | 0.627 |

The held-out half was measured twice, totals only: once with an early version (0.850 for finding) and once at the end. The gap between the columns is the cost of tuning on 300 passages. Use the right-hand column for what to expect on a new contract.

```
uv run python -m scripts.score_obligations dev
```

Speed: about 0.5 million characters a second on one core.

## Known gaps

- About one norm in five is missed, mostly in long sentences with unusual wording.
- English only.
- Counterparties and timing buried inside long objects are often missed.
- "It", "such party" and similar are resolved only when the same sentence or list makes it clear.
