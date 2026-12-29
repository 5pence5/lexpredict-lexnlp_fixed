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
- `needs.py` lists the words that six types cannot do without, because "a change in duties" is no change of control. Footers and website menus are not read as part of a clause.
- The model is 1.0 MB, needs no other library, and reads about 0.4 million characters a second on one core.

`provenance.rule_id` says how a type was found: `text` from the words of the clause, `text+heading` when the heading agrees, `one_word` when the score is low and at least half of what speaks for the type comes from one word, `sentence` when only one sentence is about it, `heading` when the clause has fewer than five words, `line` when a line of a form gives it, such as "Notice period: 3 months".

## How well it works

**400 clauses from CUAD's test half, labelled by two AI readers who did not see the model's answers.** These clauses were scored once, with this version. The readers agree on a main type for 96% of them. The table is against the first reader, and the second gives nearly the same. The version before this one read the same clauses.

| Labels with confidence of | Labels | Right | Main types found | Version 1.2: right | Version 1.2: found |
|---|---|---|---|---|---|
| anything | 511 | 75.7% | 83.3% | 76.3% | 77.1% |
| 0.7 or more | 324 | 91.0% | 69.3% | 93.4% | 63.1% |
| 0.9 or more | 204 | 98.0% | 55.4% | 98.4% | 51.5% |

So this version finds more, and slightly less of it is right. Confidence is off by 3 to 6 points on average (expected calibration error 0.031 against the first reader, 0.059 against the second). Earlier versions were scored on other clauses of the same contracts. None of these contracts was used for training or tuning.

**Weak labels.** Version 1.4.0 dropped a type with a low score that rested on one word. That was a mistake. On 30 contracts that nobody had read, AI readers found that the version lost about 159 right labels and 138 wrong ones. Version 1.5.0 gives these labels again and marks them `one_word` in `provenance.rule_id`. On 3,500 clauses labelled by AI readers, all scored before for earlier versions, 122 labels carry the mark and about 34% of them are right. That is stricter than asking a reader whether a given label fits: on the 30 contracts just over half of the dropped labels did. Since version 1.5.1 they have their own confidence of 34%, from those 122 labels. Version 1.5.0 stated about 52%. Other labels stated at 45 to 60% were right 47% of the time on the same clauses. On 47 fresh contracts the gap was smaller: readers who said yes or no to a given label found 41 marked labels 66% and 63% right, and 231 others 69% and 67%. So 34% is on the careful side. Leave them out if a wrong label costs you more than a missing one.

**Confidence.** The table was measured on 1.3.0. On 47 fresh contracts, version 1.4.0 stated 77% on average for 802 labels, and two AI readers working apart found 83% and 81% right. With 0.9 or more it stated 97% for 271 labels, and 99% and 97% were right. The readers said yes or no to a given label, which is more lenient than labelling from the text alone. `clause.unknown` was left out, and missed types were not measured. With the labels that 1.5.0 gives again, it stated 76% for 834 labels, and 82% and 81% were right.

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
