# Confidence that means what it says

An extractor's raw score is an opinion. This folder turns it into a measurement: of the claims given 90%, about 90% are right. It then finds what may be accepted without a person, under an error limit you choose, and sends the rest to one. It treats rules and models alike, and uses only the standard library.

## Use

```python
from lexnext.calibration import AuditMonitor, build_reviewer, observe

# 1. Labelled contracts: which extractions were right?
observations = []
for contract in labelled:
    result = engine.extract(contract.text, locale="en", overlaps="all")
    observations += observe(
        result,
        unit=contract.company,  # what was sampled independently
        contract_type=contract.type,
        correct=contract.right_ids,
    )

# 2. Measure on half of them, prove on the other half.
reviewer = build_reviewer(observations, dataset="ours", date="2026-12-23", error=0.1, risk=0.1)

# 3. Sort a new contract.
review = reviewer.review_text(engine, text, locale="en", contract_type="License")
review.accepted, review.to_review

# 4. Keep checking. A person looks at a random sample of what was accepted.
monitor = AuditMonitor.of(reviewer.policy.certificates[0])
if monitor.add(accepted=12, checked=3, wrong=1):
    ...  # stop accepting and measure again
```

`Reviewer.to_dict()` and `from_dict()` store it as JSON. To show plain confidences in the core, use `fit(..., use_support=False).tables()` and `registry.add_calibration(table)`.

## What is promised

With probability `1 - risk` over the choice of checked documents, at most `error` of the accepted claims are wrong, in new documents of the same mix. This holds in finite samples, whatever the shape of the errors, and also when the confidences are poor: then less is accepted, or nothing.

Read these limits before relying on it.

- **The average is over units,** and one unit counts for at most `cap` claims. A few endless documents that are all wrong can lift the plain share above the limit. A threshold is refused if that happened in the checked documents.
- **A unit must be independent.** Contracts from one company resemble each other, so use the company if there are several.
- **It needs documents.** An error-free record on `units_needed(error, risk)` units is the least: 22 for 10%, 45 for 5%, 230 for 1%. In practice, count on several times as many.
- **A contract type that was not measured is not covered,** and by default nothing in it is accepted. `accept_unseen_types=True` accepts anyway. `leave_one_type_out` shows how well that would have gone on your data. `unit="contract_type"` proves a limit for the average unseen type, but then each *type* counts as one document, so it takes dozens of types.
- **The extractors must be the ones that were measured.** `review_text` checks this. `review` cannot see which extractors ran.
- **It is about claims that were made.** What no extractor found cannot be reviewed. `limit_missed` measures that, and limits how many weak claims may be hidden.
- **Labels are taken as true.**
- **With `per="kind"` or `per="contract_type"`** every segment gets its own promise, and all hold together. This takes many more documents than one promise for everything, where a weak kind can hide behind strong ones. `floor` limits that.

`mix_change` compares new documents with the checked ones without labels. It sees that different claims arrive, never that they are wrong more often. Only audits see that.

## How it works

1. **Each source gets a small logistic model** (`fit.py`): rule, rising curve of the raw score, agreement with other extractors, contract type. Rules and types are random effects. A rule seen five times is pulled towards its siblings, and for an unseen type the spread between known types is averaged in.
2. **Overlapping claims are settled, then rated again.** The most confident of several claims is more often overconfident, so a second model learns how often such winners are right, from claims rated without their own document.
3. **Thresholds are proven by betting** (`evidence.py`, `certify.py`). Every checked unit is a bet that loses on average if the error limit is broken. Enough winnings are proof. Thresholds are tested from strict to loose until the first failure.

## A second model's opinion

A second model can read each claim beside the text and say how well it holds. Its own score is not a probability, but it is good evidence. Give it to `observe`, and the confidence and the proven limit cover the two together:

```python
from lexnext.calibration import Opinion

opinions = {e.id: Opinion("my-reader 1.0", score(e)) for e in result}  # 0 to 1
observations += observe(result, unit=..., correct=..., opinions=opinions)
reviewer = build_reviewer(observations, dataset="ours", date="2026-12-23")

review = reviewer.review(result, contract_type="License", opinions=opinions)
```

- The model must read **every** claim of the kinds it covers, when measuring and later. Measuring only the doubtful ones is refused. A new claim it has not read goes to a person, with the reason `"no second opinion"`.
- If it was asked but could not say, for example because the text was too long, pass `Opinion(name, None)`. The find keeps the confidence it had, when measuring and later.
- Kinds it never read keep their confidence.
- The name in `Opinion` belongs to the measurement. Another model, or a new version, is refused until it is measured.
- A model that does not help gets no weight.
- `review_text` runs only the extractors, so with a second model use `review`. For `limit_missed`, pass the claims through `reviewer.second.apply` first.

First measurement, with a ready-made 4-billion-parameter model that nobody trained on contracts like these. It read 282 finds from 73 contracts to learn its weight, then 493 finds from 43 other contracts, once. The finds are weighted back to all finds. **AI models made both answer keys and no person has checked them.** The table shows how many right finds pass when at most this share of what passes is wrong:

| Answer key | Wrong allowed | Without | With | Gain, 90% range |
|---|---|---|---|---|
| AI readers judge the find against its clause | 5% | 17% | 51% | 9 to 50 points |
| | 10% | 40% | 68% | 11 to 51 points |
| The dataset's labels | 5% | 45% | 62% | -2 to 28 points |
| | 10% | 83% | 86% | 0 to 25 points |

- The readers and the second model answer the same question, which favours the model. With the labels as the key the gain could still be chance.
- These are the best cut-offs for those 43 contracts, not proven limits. A cut-off for 10% chosen on the first 73 let through 17% wrong on the others, by the readers' key. That is why the limit must be proven, as `build_reviewer` does. It has not been proven with this model yet, because only a sample of the finds was read.
- A third set of 28 contracts (190 finds, small mistakes left out) showed the same with the weights unchanged: at 5% wrong 30% to 74% by the readers' key (gain 7 to 59 points), at 10% 83% to 94% (0 to 56). With the labels as the key it went from 55% to 48% and from 66% to 84%, both within chance.
- It misses most small mistakes: of 98 that the readers called minor, it doubted 8.

## Results

Measured on 227 CUAD contracts and tested once on 283 from other companies. See `tools/calibration/README.md`.

Average gap between stated confidence and how often it was right:

| Claims | Raw score | Here |
|---|---|---|
| Clause model | 0.110 | 0.016 |
| GLiNER | 0.209 | 0.023 |
| Rules | no score | 0.020 |
| All, after settling overlaps | | 0.008 |
| All, each contract type kept out in turn | | 0.015 |

Accepted without a person, at risk 0.1:

| Error limit | Really wrong | Right claims accepted | Really wrong when the type was kept out | Types above the limit |
|---|---|---|---|---|
| 5% | 1.7% | 12% | 2.0% | 2 of 23 |
| 10% | 5.5% | 27% | 5.0% | 2 of 25 |
| 15% | 5.7% | 27% | 5.3% | 1 of 25 |
| 20% | 16.6% | 53% | 13.9% | 4 of 25 |

The two-number correction that is usual (Platt scaling) closes the gap for one model's scores about as well: 0.012 and 0.021. The gain here is in telling right from wrong with rules, agreement and types (GLiNER's Brier score falls from 0.185 to 0.102), in handling rules at all, and in the promises.

The promise is for all types together. A single type can be worse: at a 20% limit, 27% of what was accepted in franchise agreements was wrong. A proven limit for the average *unseen* type was out of reach with 25 types, and a 5% limit for every kind separately with 227 contracts.

## Sources

See [SOURCES.md](SOURCES.md).
