# Sources

The table of everyday and legal words in `words.py`, and the patterns in `pieces.py`, were written by hand for this package on 2026-12-23, MIT licence. Sixteen questions of the tuning set had been looked at before the table was written.

BM25 is the formula of Robertson and others (1994), with its usual settings.

Contracts used to tune, train and measure. None of their text is in this folder:

| What | Address | Licence | Date |
|---|---|---|---|
| CUAD v1, development half only | https://zenodo.org/records/4595826 | CC BY 4.0 | 2026-12-23 |
| Public contracts of the UK, US, Australian, New Zealand, Irish and EU governments, and open agreements | Listed in `next/dataset` | Open Government Licence, public domain, CC BY 4.0, CC0, EU reuse decision | 2026-12-23 |
| 56 UK and US contracts from this project's check of whole files | Not in the repository | Used for training and tuning only | 2026-12-23 |

The model started from [cross-encoder/ettin-reranker-32m-v1](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1), Apache 2.0, read 2026-12-23. The questions and labels it was trained on were written by AI (Claude).
