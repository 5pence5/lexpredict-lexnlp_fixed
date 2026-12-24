# Sources of the clause classifier

Written without opening LexNLP's own source. Nothing here is copied from another program.

## Model (`clauses.model.xz`)

The model holds words, short phrases and numbers. It holds no contract text. Every phrase occurs in at least 14 training texts.

| Used for | Source | Licence, and where it is stated | Date |
|---|---|---|---|
| Training: clauses labelled by their headings | [KL3M SEC EDGAR agreements](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements), ALEA Institute. Files 00020, 00075, 00130, 00185, 00240, 00290, 00320 and 00340 of 352 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), dataset card | 2026-12-23 |
| Training: passages marked by lawyers, development half only | [CUAD v1](https://huggingface.co/datasets/theatticusproject/cuad), The Atticus Project | CC BY 4.0, dataset card | 2026-12-23 |
| Training: 5,618 clauses labelled by AI readers | CUAD v1, development half, and the KL3M files above | CC BY 4.0. Labels are ours, MIT | 2026-12-23 |
| Training: 3,376 UK clauses labelled by AI readers | 72 model contracts and agreements published by UK public bodies, listed with links in `next/tools/clauses/uk_sources.csv` | Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See below | 2026-12-23 |
| Training: ordinary prose, as examples of no clause | 40 books from [Project Gutenberg](https://www.gutenberg.org/) | 39 are in the public domain in the US. One is still in copyright, see below | 2026-12-23 |
| Thresholds and confidence | 1,273 clauses of CUAD's development half and 542 of the UK clauses, labelled by AI readers | Labels are ours, MIT | 2026-12-23 |

Changes made: the texts were split into clauses, labelled by type, and reduced to phrase weights. The authors of these sources do not endorse this package.

CUAD's test half was used only to measure. Training clauses that share more than half of their 13-word runs with it, or with any clause used for calibration, were dropped.

**One book is still in copyright.** It is David Wyllie's translation of "Metamorphosis" (Project Gutenberg 5200). It gave 53 of about 535,000 training texts, as examples of what is not a clause. An earlier version of this file wrongly said that all 40 books were in the public domain. The next version will be trained without this book.

The UK contracts come from GOV.UK and from Northern Ireland departments. Each was checked on 2026-12-23. For 71 of the 72, the Open Government Licence is stated in the document, on the GOV.UK page that publishes it ("All content is available under the Open Government Licence v3.0, except where otherwise stated"), or on the department's copyright page. For one, the Department for Transport's purchase order terms (`uk-d8631e5a66cd`, 8 clauses), we found no such page, so its licence rests only on the site's default. The next version will leave it out. Eight other contracts were never used: two state other copyright terms, and six look like executed deals.

## Tables

The clause types in `taxonomy.py` and the heading patterns in `captions.py` were written by hand from counts of headings in the filings above.
