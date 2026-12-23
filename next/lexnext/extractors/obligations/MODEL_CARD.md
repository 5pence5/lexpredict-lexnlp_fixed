# Obligations model

An optional token model that finds norms and their parts. The weights are not in this repository or in the package.

- **Base model:** [Ettin encoder, 32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m), MIT.
- **Shape:** the encoder, one layer that scores each word as the main verb of a norm of one of four kinds, and one that marks the seven other parts for a given verb.
- **Files:** `encoder.onnx`, `parts.onnx`, `tokenizer.json` and `model.json`, 40 MB together, rounded to 7 bits so that they work on older processors too. The README's figures were measured with earlier files of the same weights. On 35 contracts the two differ by under half a point.

## Training

1. 11,855 passages labelled by the rules in this folder, for two passes.
2. 1,768 passages labelled by an AI (Claude Opus 5.6) from written guidelines, 540 of them picked because an earlier version was unsure about them, and the 296 tuning passages of this folder, for eight passes. No person has checked these labels.

The passages come from about 1,000 contracts:

| Source | Terms |
| --- | --- |
| UK government templates and agreements (GOV.UK and similar) | Open Government Licence v3.0 |
| US Department of Justice agreements | Public domain (US government work) |
| CUAD, The Atticus Project | CC BY 4.0 |
| A collection of contracts filed with the SEC (EDGAR) | CC BY 4.0 |

The list of contracts with their addresses is kept with the weights. If the weights are published, publish it with them, because the licences ask for credit. The training passages are not published.

Not used: datasets with non-commercial or share-alike terms.

## Kept apart

The 17 test contracts of the linked dataset, the 10, 12 and 10 test contracts of its second, third and fourth batch, and the held-out half of the passages here were not trained on. A search for shared runs of 12 words found:

- Three of the 17 are US settlements on a common template that also appears in training.
- One held-out passage out of 160 also shares most of its wording with a training passage, and nine more with passages that the rules labelled.
- One contract of the second batch shares about 5% of its text with passages that the rules labelled.
- Two of the 44 test contracts of the fifth batch (`uk-phe-cieh-mou-2013` and `uk-ofsted-tribunal-expedited-appeals-mou`) were in the training text. The README's figures leave them out.

The *tuning* contracts of the linked dataset are another matter: most of those from CUAD share much of their text with the training passages. Scores of the model on them are too high, and a confidence table should leave them out.

## Limits

- English contracts only, mostly from the UK and the US.
- It learned from AI labels, so it repeats their mistakes. Figures in the README are agreement with AI labels, not accuracy.
- Actors are left empty when the text does not name them.
