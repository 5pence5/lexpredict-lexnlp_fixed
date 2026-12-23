# Contract facts model

An optional token model that finds parties, time limits and what dates are for. The weights are not in this repository or in the package.

- **Base model:** [Ettin encoder, 32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m), MIT.
- **Shape:** the encoder, read once, with one small layer for each fact: party mentions, time limits, the event a limit counts from, how the limit relates to it, and dates with their purpose. One more layer compares mentions, to say which are the same party.
- **Files:** `encoder.onnx`, `tokenizer.json` and `model.json`, 37 MB together, rounded to 7 bits so that they work on older processors too.

## Training

1. 1,540 passages from 411 agreements filed with the SEC, labelled by the rules of this library.
2. Then four passes over all of these together:
   - 138 whole contracts of the linked dataset, its tuning half only
   - 832 passages chosen because a time limit in them is hard to find
   - 99 made-up contracts, each written in three versions, of which one is read in each pass

AI made all the labels, from written guidelines. A second AI pass corrected part of them. No person has checked them.

| Source | Terms |
| --- | --- |
| UK government agreements and templates | Open Government Licence v3.0 |
| US government agreements | Public domain (US government work) |
| Contracts of other public bodies in the dataset | As listed in `next/dataset/` |
| CUAD, The Atticus Project | CC BY 4.0 |
| KL3M EDGAR agreements, ALEA Institute | CC BY 4.0 |
| Made-up contracts | Written for this project |

If the weights are published, the list of contracts has to go with them, because some licences ask for credit. The training passages are not published. Not used: datasets with non-commercial or share-alike terms.

## Figures

First figures, on the 28 contracts of one of five groups, with a model trained on the other four. The party rules and the time rules were tuned on these contracts, the model was not, so the comparison favours the rules.

| | Rules alone | Rules and model |
| --- | --: | --: |
| Contracting parties found, of 99 | 86 | 93 |
| Parties returned that are right | 91% | 86% |
| Time limits found, of 215, as `deadline` | 45% | 67% |
| Deadlines returned that are in the labels | 88% | 85% |
| Signature dates found, of 10 | 0 | 9 |

Too few contract, start and end dates to say anything: 21 in all.

## Limits

- English contracts only.
- It learned from AI labels, so it repeats their mistakes. Figures are agreement with AI labels, not accuracy.
- The labels leave out some real time limits, so some of its "wrong" finds are right.
