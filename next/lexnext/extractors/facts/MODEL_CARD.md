# Contract facts model

An optional token model that finds parties, time limits and what dates are for. The weights are not in this repository or in the package.

- **Base model:** [Ettin encoder, 32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m), MIT.
- **Shape:** the encoder, read once, with one small layer for each fact: party mentions, time limits, the event a limit counts from, how the limit relates to it, and dates with their purpose. One more layer compares mentions, to say which are the same party.
- **Files:** `encoder.onnx`, `tokenizer.json` and `model.json`, 37 MB together, rounded to 7 bits so that they work on older processors too.

## Training

Version 2.0.0, 24 December 2026:

1. 1,540 passages from 411 agreements filed with the SEC, labelled by the rules of this library.
2. Then three passes over all of these together:
   - 308 whole contracts: the 138 that version 1 read, 49 older test contracts of the linked dataset (batches 1 to 4) and 121 newer ones
   - 105 passages of CUAD's development half, with people's answers on what a date is for
   - 691 passages of other public contracts, marked by an earlier model of this kind. Places where it was unsure are left out of the lesson
   - 817 passages chosen because a time limit in them is hard to find
   - 99 made-up contracts, each written in three versions, of which one is read in each pass

Of the 49 older test contracts, 20 come from CUAD's test half. **Never score this model on the contracts it read.** Contracts close to a closed test set were left out first. An encoder twice as large (68M) gave no clear gain. Version 1.0.0 read the 138 contracts, 819 hard passages and the made-up ones, in four passes.

Except where said above, AI made all the labels, from written guidelines. A second AI pass corrected part of them. No person has checked them.

| Source | Terms |
| --- | --- |
| UK government agreements and templates | Open Government Licence v3.0 |
| US government agreements | Public domain (US government work) |
| Contracts of other public bodies in the dataset | As listed in `next/dataset/` |
| CUAD, The Atticus Project | CC BY 4.0 |
| KL3M agreements from EDGAR and US government sites, ALEA Institute | CC BY 4.0 |
| Made-up contracts | Written for this project |

If the weights are published, the list of contracts has to go with them, because some licences ask for credit. The training passages are not published. Not used: datasets with non-commercial or share-alike terms, or the UK Lambert toolkit agreements, whose text is not free to reuse for everything.

## Figures

**Version 2.0.0 against 1.0.0**, both with plug-in 1.3.0, on 57 training contracts, each scored by a model trained without it by the same recipe. The rules had been tuned on these. Agreement with AI labels, found / right:

| | Labels | Rules alone | With version 1 | With version 2 |
| --- | --: | --: | --: | --: |
| Time limits, `time_limits(result)` | 493 | 42% / 85% | 81% / 76% | 82% / 77% |
| Time limits, as `deadline` | 493 | 42% / 85% | 65% / 82% | 64% / 81% |
| `date.signature` | 22 | 0 | 95% / 62% | 95% / 91% |
| `date.expiry` | 10 | 0 | 30% / 100% | 60% / 100% |
| `date.effective` | 9 | 22% / 100% | 33% / 75% | 67% / 86% |
| `date.agreement` | 22 | 77% / 65% | 82% / 60% | 86% / 59% |

What a date is for is clearly better, time limits are about level. A score on contracts new to the rules and to both models is still to come.

**Version 1.0.0:** agreement with AI labels, with the finished plug-in and the 7-bit model. "Found" is the share of labelled facts found, "right" the share of returned facts that are labelled.

**35 contracts kept apart**, scored once with the final model, which saw none of them:

| | Labels | Rules alone: found / right | Rules and model: found / right |
| --- | --: | --: | --: |
| Contracting parties | 86 | 79% / 93% | 90% / 80% |
| Of these, 14 contracts the party rules were not tuned on | 33 | 58% / 79% | 85% / 72% |
| Time limits, as `deadline` | 421 | 43% / 83% | 61% / 79% |
| Time limits, with event periods and repeating times | 421 | 64% / 53% | 84% / 57% |
| `date.agreement` | 8 | 88% / 50% | 100% / 40% |
| `date.effective` | 26 | 12% / 100% | 42% / 73% |
| `date.expiry` | 7 | 0 | 57% / 57% |
| `date.signature` | 19 | 0 | 84% / 89% |

**43 contracts of the dataset's fifth batch**, test half, scored once by the scoreboard with commit dcf614b1. The model was not trained on them. The gains on time limits and signature dates are clear, the one on parties is not:

| | Labels | Rules alone: found / right | Rules and model: found / right |
| --- | --: | --: | --: |
| Time limits, as `deadline` | 153 | 42% / 88% | 66% / 86% |
| Contracting parties | 93 | 56% / 70% | 71% / 62% |
| `date.signature` | 49 | 0 | 41% / 100% |
| `date.agreement` | 15 | 33% / 71% | 40% / 50% |
| `date.effective` and `date.expiry` | 14 | 3 found | 8 found |

- **Since version 1.1.0 of the plug-in** the model adds parties only where the rules find fewer than two. The figures for parties above are from before that. On 105 tuning contracts, with older rules that had not seen them and a model that had not either, contracts with every party right went from 33 to 49 and parties found from 220 to 213 of 295. On 110 contracts kept apart, scored before and after, they went from 50 to 59 and from 224 to 207 of 304. Returned parties that are right rose from 79% to 86%.
- **Parties:** the model helps on kinds of contract that the rules do not know, and costs precision on those they do. On the 21 contracts from the party rules' tuning data it found no further party and added eight wrong ones.
- **Time limits:** the labels leave out some real ones. Two AI readers who did not know the source called 94 to 96% of the limits a model of this recipe adds real, and 97 to 98% of the rules' deadlines. Some of the model's limits are cut short after the first word.
- **Since version 1.2.0 of the plug-in** `time_limits(result)` also returns the event periods, repeating times and dates that the model sees as a limit. On the 138 training contracts, each scored by a model trained without it, that finds 82% of the labelled time limits with 76% right. Deadlines alone find 64% with 82% right, and the rules alone 44% with 85% right.
- **138 training contracts**, each scored by a model trained without it: time limits as `deadline` 44% to 64% found, contracting parties 86% to 92% found but 95% to 87% right. The rules had been tuned on these.

## Limits

- English contracts only.
- It learned mostly from AI labels, so it repeats their mistakes. Figures are agreement with AI labels, not accuracy.
- Trained and measured mostly on contracts from the UK and the US.
