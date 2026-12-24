# Several sources, one answer

Rules and models find different things in the same text. This folder pools their finds, keeps the ones most likely to be right, and marks those a person should check. What it knows about each source is learned from labelled contracts. It needs no other package.

```python
from lexnext import Engine, Registry
from lexnext.combine import Chooser, Combined

chooser = Chooser.from_dict(json.load(open("norms.json")))
registry = Registry()
registry.add(Combined("norms.combined", "1.0.0", [rules, model], [chooser]))
for item in Engine(registry).extract(text, locale="en"):
    item.attribute("doubtful")  # should a person look?
    item.attribute("sources")  # who saw it, such as "obligations.rules obligations.guesses"
```

- **No model installed?** Give `Combined` the sources you have. The chooser holds separate weights for every set of sources it was fitted on, because "not installed" is not the same as "looked and found nothing".
- **Never measured?** For a set of sources that nobody fitted, only the most trusted source counts, and `doubtful` stays empty. No weights come with the package yet, so this is what you get until you fit your own.
- **Another version?** A chooser refuses sources of another version than it was fitted on.
- **Register `Combined` instead of its sources.** Beside them, every fact is reported twice.
- `raw_score` is the chooser's estimate, not a measured confidence. `rule_id` names the sources that agree. A confidence table for `Combined` is fitted like any other, see `lexnext.calibration`.

## A second model for the doubtful finds

Where a checking model runs, let it decide what a person should look at. It is a better judge of that than the `doubtful` mark:

```python
from lexnext.combine import second_look

result = Engine(registry).extract(text, locale="en")
for looked in second_look(result, text, checker.check_finds, most=30):
    looked.find, looked.doubtful, looked.support
```

- `checker.check_finds` stands for any function that takes finds and their text and yields items with `find` and `verdict.support`. `Checker` in `lexnext.check` is made for it. Nothing here imports it.
- Its answer replaces the find's own mark, in both directions. Finds it did not read keep theirs. No find is ever left out.
- `most` limits how many it reads, lowest `raw_score` first, because such a model can take seconds for each find. Don't send only the doubtful ones: it also catches wrong finds that the chooser was sure of.

## How it works

1. **Pool** (`pool.py`). Finds of one family of kinds that cover the same words, or whose cue words touch, form a group with at most one find per source.
2. **Describe** (`signals.py`). Which sources agree, on what, which rule fired, how sure a model was, and what lies around it. A second model's verdict can be added as `checks`.
3. **Judge** (`choose.py`). A logistic model gives each group a score. One cut-off decides what is kept, a second one what is doubtful.
4. **Merge** (`extractor.py`). Position and value come from the most trusted source that saw the fact. Other values become `alternatives`. `parts_from` takes named parts from one source, for example conditions from the model.

The design follows system combination by candidate scoring: [SpanNER](https://aclanthology.org/2021.acl-long.558/) (2021), [NetEase.AI at SemEval-2023](https://aclanthology.org/2023.semeval-1.124/) and [a trained selector over five models](https://arxiv.org/abs/2612.16771) (2026). No code or data was taken from them.

## Fitting

```python
from lexnext.combine import Family, Labelled, fit

NORM = Family(
    name="norm",
    kinds=frozenset({"obligation", "prohibition", "permission", "exemption"}),
    main="action",
    cue="trigger",
    parts_from=(("condition", "obligations.guesses"), ("timing", "obligations.guesses")),
)
chooser = fit(contracts, family=NORM, order=("obligations.rules", "obligations.guesses"), ...)
```

`contracts` are `Labelled`. **A model's finds must come from a run that never trained on that contract.** Otherwise the model looks better than it is and is trusted too much. Contracts that belong together, such as those of one company, share a `unit`.

## What it does so far

Duties, rights, bans and exemptions in 91 training contracts that the model had not trained on. Each contract was scored by a chooser fitted without it, averaged over four ways to split them. The labels were made by an AI and checked by no person, so this is agreement with them, not accuracy. The rules had been improved with these contracts in view. The kind must be right too.

| | Finds that agree | Labelled facts found | F1 |
|---|---|---|---|
| Rules alone | 77% | 68% | .721 |
| Model alone, from 0.5 | 81% | 70% | .746 |
| Hand-written merge of both | 77% | 76% | .763 |
| Combined here | 79% | 74% | .766 |

- **Combining beats the best single source. Learning does not beat the hand-written merge:** the last two rows are level. Boosted trees and more signals did no better.
- **It does tell which finds to doubt.** Of the finds kept, 83% are not marked doubtful, and 85% of those agree. Of the doubtful ones, 48% do. With the rules alone it is 75% of finds, 86% and 55%.
- On the 50 newest of these contracts, from more varied publishers, everything is lower: .695 combined, 78% for finds not marked doubtful.
- **Compared with the settling step in `lexnext.calibration`,** which also joins overlapping finds: level on F1 (.767, with its cut-off chosen in its favour), but at 85% agreement this keeps 67% of the labelled facts and that one 59%.
- **The doubt mark is weaker when someone else judges.** AI readers who saw each find beside its clause judged 912 finds of the rules in 90 of these contracts, weighted here to stand for all of them. They support 81% of the finds not marked doubtful, 70% of the doubtful ones and 49% of those left out. "Supported by the clause" is easier to meet than the labels, and the readers support about 60% of the finds that the labels call wrong. So part of what this learns is the habits of one set of labels, and leaving a find out can lose a right one.
- **A second model marks doubt better.** Tested with the 4 billion parameter model of `lexnext.check` and its limit of 0.7, on 115 kept duties, rights, bans and exemptions from 25 contracts that were not used to set that limit. The AI readers call 52 of them wrong, more than usual because wrong ones were picked on purpose:

    | | Marked doubtful | Of those, wrong | Share of all wrong finds marked |
    |---|---|---|---|
    | The mark from the chooser | 20 | 12 | 23% |
    | The second model | 22 | 21 | 40% |

    About 60% of the wrong finds still pass unmarked. The sample is small, and the readers are AI too. Mixing the chooser's score into the second model's did not help.

### Which source to trust, by kind of fact

**Combine only where it helps.** For most kinds one source is better alone, and the other is useful only as a second opinion. Measured with the rules of 23 December 2026 and a 32 million parameter facts model, on 138 training contracts that the model had not seen. The rules had been tuned with many of them in view. The labels are the same kind as above, so this is agreement, not accuracy.

| | Rules | Model | Combined here | Best choice |
|---|---|---|---|---|
| Dates | .974 | .929 | .971 | Rules |
| Durations | .964 | .954 | .968 | Rules, no clear difference |
| Money | .988 | .814 | .960 | Rules |
| Percentages | .967 | .908 | .933 | Rules |
| Defined terms | .891 | .908 | .918 | Combined, by a little |
| Deadlines | .493 | .699 | .728 | Model |
| Meanings of terms | .413 | .664 | .704 | Model |
| What a deadline runs from | .568 | .661 | .704 | Model |

F1. In the first five rows a find must touch the labelled words, in the last three it must share over half of them. Model finds count from a score of 0.5.

- **The gain in the last three rows is not from combining.** A chooser that saw the model alone did as well (.740, .698 and .693), because it picks better cut-offs.
- **Agreement still tells which finds to doubt.** Deadlines that both find are right 90% of the time, those only the rules find 21%.
- **Money needs care when it is scored.** If the words must match exactly, combining seems to win by 5 points. In fact every wrong find of the rules touched the right amount and only took in different words, such as "per month".
- **Contracting parties**, with the 4 billion parameter model Gemma 4 E4B on 35 contracts: the model alone .906, with the parties that only the rules found .859. Those both found are right 48 of 49 times, those only the model found 24 of 31.

### Duties and rights with a better model

The table at the top of this section used an older model of 32 million parameters. A newer one of 68 million changes the answer: **with a good model, a simple rule is enough.** F1, and the kind must be right:

| | 138 training contracts, not seen by the model | 35 contracts kept apart, scored once |
|---|---|---|
| Rules alone | .727 | .701 |
| Model alone, from 0.5 | .800 | not scored |
| Model leads, rules confirm | .797 | .785 |
| Combined here | .797 | .792 |

- On the kept contracts that share little text with the training data, the last two rows are level (.831 and .830, whatever the kind). So use the simple merge, and fit a chooser only when no source is clearly best.
- **The model's own score shows what to check.** On the kept contracts, 10% of finds with a score of 0.95 or more were wrong, and 42% of those below. The lower group is 19% of all finds and holds 49% of the wrong ones.

Not measured yet: more than two sources that each find facts.
