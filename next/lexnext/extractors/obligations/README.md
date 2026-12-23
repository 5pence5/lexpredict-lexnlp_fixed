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

Through the core, the kinds are `obligation`, `prohibition`, `permission`, `exemption` and `consequence`.

## What to expect

- `bearer` is empty when the text does not say who: "All invoices shall be paid in euro."
- Each item of a labelled list is its own norm, with the shared opening's actor and conditions.
- `subject` is what the sentence is about, whoever has to act: "All invoices".
- `timing` is the raw phrase. Working out due dates is the deadlines extractor's job.
- A `Consequence` is what follows from a failure when nobody is told to act: "Overdue sums bear interest at 5%."
- Definitions, facts, predictions and "shall be deemed" clauses are left out on purpose.

## How it works

`tokens.py` splits the text and finds list labels. `triggers.py` finds the words that give force ("shall not", "hereby grants"). `subjects.py` finds who they apply to, with the help of `people.py`. `judge.py` turns away definitions, facts and predictions. `phrases.py` finds conditions, exceptions and timing. `engine.py` runs these and builds the records. `lists.py` reads lists that run over many sentences. There is no model and no randomness, unless you add the optional model below.

## Measured agreement

Against labels written by an AI and not checked by a person, on passages from CUAD contracts:

| F1 | Tuning half | Held-out half |
| --- | --- | --- |
| Finds the norm | 0.943 | 0.868 (precision 0.937, recall 0.808) |
| ... with the right kind | 0.937 | 0.860 |
| ... and the right actor | 0.908 | 0.793 |
| ... and the right action | 0.827 | 0.708 |
| Counterparties | 0.701 | 0.638 |
| Conditions | 0.731 | 0.759 |
| Exceptions | 0.883 | 0.797 |
| Timing | 0.771 | 0.627 |

The held-out half was measured twice, totals only, both times before the changes described next. Use the right-hand column for what to expect on a new contract.

A second check uses the linked contract dataset, which other sessions labelled with other rules (it counts "deliver the Goods and issue an invoice" as two norms, for example). Its development half was used to find misses. Its test half was only measured, before and after:

| 17 contracts, test half | Before | After |
| --- | --- | --- |
| Labelled norms that were found | 72.6% | 74.3% |
| Found norms that are labelled | 90.3% | 91.1% |
| Right actor, when one is given | 93.5% | 92.5% |

On its development half the first row went from 65.2% to 83.1%, so most of that gain came from the wording of those contracts and does not carry over.

```
uv run python -m scripts.score_obligations dev
```

Speed: about 0.5 million characters a second on one core.

## Reading the score of a prohibition

"Is not entitled to compensation" is reported as a prohibition with a low score (0.6), because people differ on whether it bans anything. "Is not entitled to assign" bans an act and keeps a high score.

## With the optional model

A small language model finds many of the norms that the rules miss. It is not part of the package. It needs a folder with its files (40 MB) and three more packages. [lexnext/models](../../models/README.md) loads it and checks its files.

```
pip install onnxruntime numpy "tokenizers<1"
```

```python
from lexnext.extractors.obligations.neural import OnnxModel, extract
from lexnext.extractors.obligations.plugin import ObligationExtractor

result = extract(text, OnnxModel("path/to/folder"))
extractor = ObligationExtractor("path/to/folder")  # the same, for a registry of your own
```

`GuessExtractor` in `plugin.py` gives the model's guesses on their own, unsure ones included, for code that weighs several sources.

The model adds norms the rules missed, and reads counterparties, conditions and timing. It may drop a norm of the rules only when the wording often states a fact, as in "shall be stored". The rules say who acts and what the action is when they found the norm too. Norms that only the model found have the rule `model`. It takes about a second for a contract of 50,000 characters on four processor cores, so the rules alone are far faster.

Share of labelled norms that were found, and of found norms that are labelled, against AI labels that no person has checked. Nothing was tuned or trained on these contracts.

42 short public contracts, seen for the first time (version 1.4):

| | Found | Labelled | Right actor, when one is given | Conditions found | Conditions labelled |
| --- | --- | --- | --- | --- | --- |
| Version 1.1 rules | 64.9% | 78.2% | 80.4% | 53.4% | 65.4% |
| Rules | 69.2% | 79.1% | 77.4% | 53.1% | 65.8% |
| Rules and model | 82.2% | 79.5% | 73.8% | 53.6% | 82.4% |

The set has 44. Two were left out because the model had been trained on much of their text.

70 other short public contracts from several countries, seen for the first time (version 1.6). Version 1.7 was then tuned on half of them.

| | Found | Labelled | Right actor, when one is given |
| --- | --- | --- | --- |
| Version 1.1 rules | 65.1% | 82.8% | not measured |
| Rules | 68.3% | 82.7% | 85.6% |

On those of the 70 that share under 5% of their text with the training text (just over half of the norms):

| | Found | Labelled |
| --- | --- | --- |
| Rules | 66.1% | 81.0% |
| Rules and model | 79.9% | 81.4% |

Ten contracts, mostly commercial, seen for the first time (version 1.3):

| | Found | Labelled | Right actor, when one is given |
| --- | --- | --- | --- |
| Version 1.1 rules | 76.8% | 81.7% | 89.0% |
| Rules | 77.3% | 81.8% | 89.1% |
| Rules and model, when the model could drop any norm | 87.1% | 85.0% | 88.2% |
| Rules and model | 89.0% | 83.2% | 88.0% |

Older sets, measured with version 1.2, when the model could still drop any norm:

| | Version 1.1 rules | Rules 1.2 | Rules 1.2 and model |
| --- | --- | --- | --- |
| 12 contracts, seen for the first time: found | 62.0% | 73.2% | 84.6% |
| ... labelled | 88.0% | 89.2% | 89.8% |
| ... right actor, when one is given | 91.1% | 91.0% | 88.6% |
| 10 contracts, second look: found | 71.7% | 71.9% | 79.8% |
| ... labelled | 87.6% | 87.8% | 88.3% |
| ... right actor, when one is given | 85.4% | 85.6% | 86.3% |
| 17 contracts, fourth look: found | 74.6% | 74.9% | 89.6% |
| ... labelled | 91.3% | 91.0% | 91.6% |
| ... right actor, when one is given | 93.3% | 93.6% | 92.2% |

On the held-out CUAD passages (fourth look), finding the norm scores F1 0.875 with the rules and 0.929 with the model, and conditions 0.761 and 0.711.

"You" and "we" count as the party they stand for most often in that contract. Three of the 17 are US settlements written from a common template, and other settlements from that template were in the training text.

[MODEL_CARD.md](MODEL_CARD.md) says what the model was trained on, and under which licences.

## Known gaps

- The rules miss a fifth to a third of norms, mostly in long sentences with unusual wording.
- Nearly half of the conditions in short public contracts are missed.
- English only.
- Counterparties and timing buried inside long objects are often missed.
- "It", "such party" and similar are resolved only when the same sentence or list makes it clear.
