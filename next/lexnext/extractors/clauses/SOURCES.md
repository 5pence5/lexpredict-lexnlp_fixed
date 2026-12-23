# Sources of the clause classifier

Written without opening LexNLP's own source. Nothing here is copied from another program.

## Model (`clauses.model.xz`)

The model holds words, short phrases and numbers. It holds no contract text. Every phrase occurs in at least 40 training texts.

| Used for | Source | Licence, and where it is stated | Date |
|---|---|---|---|
| Training: clauses labelled by their headings | [KL3M SEC EDGAR agreements](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements), ALEA Institute. Files 00020, 00075, 00130, 00185, 00240, 00290, 00320 and 00340 of 352 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), dataset card | 2026-12-23 |
| Training: passages marked by lawyers, development half only | [CUAD v1](https://huggingface.co/datasets/theatticusproject/cuad), The Atticus Project | CC BY 4.0, dataset card | 2026-12-23 |
| Training: ordinary prose, as examples of no clause | 40 books from [Project Gutenberg](https://www.gutenberg.org/) | Public domain in the US | 2026-12-23 |
| Thresholds and confidence | 300 clauses of CUAD's development half, labelled by AI readers | Labels are ours, MIT | 2026-12-23 |

Changes made: the texts were split into clauses, labelled by type, and reduced to phrase weights. The authors of these sources do not endorse this package.

CUAD's test half was used once, to measure. Training clauses that share more than half of their 13-word runs with it, or with LEDGAR's validation and test sets, were dropped.

## Tables

The clause types in `taxonomy.py` and the heading patterns in `captions.py` were written by hand from counts of headings in the filings above.
