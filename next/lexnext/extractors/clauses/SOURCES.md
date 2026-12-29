# Sources of the clause classifier

Written without opening LexNLP's own source. Nothing here is copied from another program.

## Model (`clauses.model.xz`)

The model holds words, short phrases and numbers. It holds no contract text. Every phrase occurs in at least 14 training texts.

| Used for | Source | Licence, and where it is stated | Date |
|---|---|---|---|
| Training: clauses labelled by their headings | [KL3M SEC EDGAR agreements](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements), ALEA Institute. Files 00020, 00075, 00130, 00185, 00240, 00290, 00320 and 00340 of 352 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), dataset card | 2026-12-23 |
| Training: passages marked by lawyers, development half only | [CUAD v1](https://huggingface.co/datasets/theatticusproject/cuad), The Atticus Project | CC BY 4.0, dataset card | 2026-12-23 |
| Training: 5,618 clauses labelled by AI readers | CUAD v1, development half, and the KL3M files above | CC BY 4.0. Labels are ours, MIT | 2026-12-23 |
| Training: 3,368 UK clauses labelled by AI readers | 71 model contracts and agreements published by UK public bodies, listed with links in `next/tools/clauses/uk_sources.csv` | Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See below | 2026-12-23 |
| Training: ordinary prose, as examples of no clause | 39 books from [Project Gutenberg](https://www.gutenberg.org/) | Public domain in the US | 2026-12-23 |
| Teacher in training: labels for 124,000 of the KL3M clauses. No part of it is in the package | [Ettin-encoder-17m](https://huggingface.co/jhu-clsp/ettin-encoder-17m), Johns Hopkins University, trained further on the labels above | MIT, model card | 2026-12-23 |
| Thresholds and confidence | 1,273 clauses of CUAD's development half and 542 of the UK clauses, labelled by AI readers | Labels are ours, MIT | 2026-12-23 |

Changes made: the texts were split into clauses, labelled by type, and reduced to phrase weights. The authors of these sources do not endorse this package.

CUAD's test half was used only to measure. Training clauses that share more than half of their 13-word runs with it, or with any clause used for calibration, were dropped.

The UK contracts come from GOV.UK and from Northern Ireland departments. Each was checked on 2026-12-23: the licence is stated in the document, or on the GOV.UK page that publishes it ("All content is available under the Open Government Licence v3.0, except where otherwise stated"), or on the department's copyright page. Nine others were left out: two state other copyright terms, six look like executed deals, and one has no page that we could find.

Versions 1.1 and 1.2 also used one book that is still in copyright, David Wyllie's translation of "Metamorphosis" (Project Gutenberg 5200), as 53 of about 535,000 training texts. This version was trained again without it.

## The optional network

The network is not in the package or in this repository. `MODEL_CARD.md` describes it. It learned from the sources above and from these:

| Used for | Source | Licence, and where it is stated | Date |
|---|---|---|---|
| Starting point | [Ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m), Johns Hopkins University | MIT, model card | 2026-12-24 |
| Training: 7,257 more clauses labelled by AI readers | The CUAD development half, the KL3M files and the UK contracts listed above | As above. Labels are ours, MIT | 2026-12-24 |
| Test: 400 clauses | 181 agreements of KL3M files 00055 and 00265 | CC BY 4.0 | 2026-12-24 |
| Test: 400 clauses | 34 contracts published on GOV.UK, not used for training | Open Government Licence v3.0 | 2026-12-24 |

## Tables

The clause types in `taxonomy.py` and the heading patterns in `captions.py` were written by hand from counts of headings in the filings above. The words in `needs.py` were written by hand on 2026-12-29 and checked against the KL3M clauses above: at least 98 of 100 clauses of a type hold one of its words.
