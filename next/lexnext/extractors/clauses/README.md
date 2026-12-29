# Clause types

Says what each clause of a contract is about, how sure it is, and when it does not know.

```python
import lexnext

for item in lexnext.extract(text, extractors=["clauses.linear"], locale="en", min_confidence=0.7):
    print(item.value.number, item.value.title, item.confidence)
```

`extractors=` matters with `min_confidence`: `kinds=["clause"]` also asks other plug-ins, and one without a measured confidence raises an error. `on_uncalibrated="drop"` avoids that too. A limit of 0.7 also hides nearly every `clause.unknown`.

- 120 types, such as `clause.governing_law`, `clause.indemnification`, `clause.staff_transfer` and `clause.freedom_of_information`. `taxonomy.py` lists them with their meaning.
- A clause can have several types. `evidence` points to the words behind each one.
- `clause.unknown` means that no type is likely enough. Its `alternatives` are the nearest types.
- Clauses come from the structure a reader found, or from a simple splitter for plain text. Contents pages are left out, and so are headings with nothing but sub-clauses under them.
- Since version 1.4.0 a type that rests on one shared word is dropped, because "a change in duties" is no change of control. `needs.py` lists the words that six types cannot do without, and the words with which a clause names its subject and keeps its type. Footers and website menus are not read as part of a clause.
- The model is 1.0 MB, needs no other library, and reads about 0.4 million characters a second on one core.

`provenance.rule_id` says how a type was found: `text` from the words of the clause, `text+heading` when the heading agrees, `sentence` when only one sentence is about it, `heading` when the clause has fewer than five words, `line` when a line of a form gives it, such as "Notice period: 3 months".

## How well it works

**400 clauses from CUAD's test half, labelled by two AI readers who did not see the model's answers.** These clauses were scored once, with this version. The readers agree on a main type for 96% of them. The table is against the first reader, and the second gives nearly the same. The version before this one read the same clauses.

| Labels with confidence of | Labels | Right | Main types found | Version 1.2: right | Version 1.2: found |
|---|---|---|---|---|---|
| anything | 511 | 75.7% | 83.3% | 76.3% | 77.1% |
| 0.7 or more | 324 | 91.0% | 69.3% | 93.4% | 63.1% |
| 0.9 or more | 204 | 98.0% | 55.4% | 98.4% | 51.5% |

So this version finds more, and slightly less of it is right. Confidence is off by 3 to 6 points on average (expected calibration error 0.031 against the first reader, 0.059 against the second). Earlier versions were scored on other clauses of the same contracts. None of these contracts was used for training or tuning.

**Version 1.4.0** uses the same model with stricter rules for weak finds. The table above and the confidence figures come from 1.3.0, and the confidence table is used unchanged for 1.4.0. On 800 other clauses that had been scored before, so this is a check and no fresh test, 75.8% of the labels are right instead of 73.2%, and 66.2% of the main types are found instead of 67.3%. With a confidence of 0.7 or more, 87.8% are right instead of 87.4%, and about 55% of the main types are found with both.

**UK contracts.** 224 clauses from 47 public contracts that were never used for training or tuning. AI readers labelled them from the text alone. They were scored once, with version 1.2. This version read 400 other clauses from 34 unseen UK contracts: 67.8% of 292 labels are right and 61.1% of the main types are found. With a confidence of 0.7 or more, 87.9% are right and 48.3% are found.

| Labels with confidence of | Labels | Right | Main types found |
|---|---|---|---|
| anything | 198 | 67.7% | 61.1% |
| 0.7 or more | 126 | 82.5% | 47.5% |
| 0.9 or more | 83 | 91.6% | 34.8% |

Many of the other labels are arguable: with a limit of 0.7, 96.8% are right or arguable. Confidence is about 10 points too high on UK contracts. The types missed most often are definitions, recitals, duties and acceptance testing.

**Passages marked by lawyers in all 283 contracts of the test half.** 79% lie in a clause with the matching label. This says nothing about wrong labels.

| Type | Found | Type | Found |
|---|---|---|---|
| Renewal term | 98% | Non-solicitation | 78% |
| Governing law | 97% | Warranty duration | 72% |
| Termination for convenience | 96% | Services after termination | 65% |
| License grant | 95% | Non-compete | 64% |
| Insurance | 93% | Third-party beneficiaries | 62% |
| Audit rights | 90% | Exclusivity | 55% |
| Assignment | 87% | Change of control | 50% |
| Cap on liability | 86% | First refusal | 45% |
| Intellectual property ownership | 84% | Non-disparagement | 36% |

Non-compete, non-solicitation and non-disparagement are found less often than in version 1.2 (70%, 85% and 47%).

CUAD's "covenant not to sue" is mostly about not contesting intellectual property. It matches our `release` in only 9% of cases.

**Text that is no contract.** Of 2,000 paragraphs from ten public domain books, 4.1% got a type and 0.9% got one with a confidence of 0.7 or more.

## With a neural network, optional

`clauses.model` joins the word model with a small neural network. On 800 fresh clauses from US and UK contracts it finds 76% of the main types, against 68% for the word model alone, and 78% of its labels are right, against 73%. It needs the extra `models` and a model folder, which does not come with the package. `MODEL_CARD.md` says how it was trained and tested, and what it needs.

```python
from lexnext.with_models import engine_with_models

engine = engine_with_models("path/to/models")  # the model folder is inside this one
found = engine.extract(text, extractors=["clauses.model"], locale="en")
```

It returns the same types and values. Confidence was measured for one model file, so with another file it stays empty. Nothing is sent anywhere: the network runs on your own processor.

## Limits

- Most training text is from US filings. UK private contracts, such as company deals and private leases, were not tested, because few are openly licensed.
- English only.
- About 3 in 10 clauses get `clause.unknown`. Many of those have a type that was missed, most often the general duties of a party, delivery and fees.
- The confidence of `clause.unknown` is based on 475 clauses, so it is rough. The 0.7 given to a line of a form was set by hand, because such lines are too rare in our samples to measure.

## Training it again

The scripts are in `tools/clauses/`. Run `collect.py`, `cuad.py` and `train.py` in that order. Before `train.py`, run `teach.py`: it trains a small neural network on the same labels, which then labels 124,000 more clauses for the word model to learn from. The network is not shipped. These steps made the bundled model (`teach.py` is a tidied copy of the script used), together with 8,986 clauses that AI readers labelled (`--readers`). Those clauses are not in the repository, because they hold contract text. Training takes about 20 minutes on four cores and needs 8 GB of memory. `network.py` trains the network of the optional extra and writes its model folder. `evaluate.py` makes the first table above from `labels.jsonl`, which holds positions and types but no text.
