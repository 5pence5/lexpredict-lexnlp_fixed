# Sources

The table of everyday and legal words in `words.py`, and the patterns in `pieces.py`, were written by hand for this package on 2026-12-23, MIT licence. Sixteen questions of the tuning set had been looked at before the table was written.

BM25 is the formula of Robertson and others (1994), with its usual settings.

Contracts used to tune, train and measure. None of their text is in this folder:

| What | Address | Licence | Date |
|---|---|---|---|
| CUAD v1, development half only | https://zenodo.org/records/4595826 | CC BY 4.0 | 2026-12-23 |
| Public contracts of the UK, US, Australian, New Zealand, Irish and EU governments, and open agreements | Listed in `next/dataset` | Open Government Licence, public domain, CC BY 4.0, CC0, EU reuse decision | 2026-12-23 |
| ACORD, training and validation parts to train, test part to measure | https://huggingface.co/datasets/theatticusproject/acord | CC BY 4.0 | 2026-12-24 |
| LEDGAR, training part, by way of LexGLUE | https://huggingface.co/datasets/coastalcph/lex_glue | CC BY 4.0 as LexGLUE gives it. LEDGAR's own page states no licence | 2026-12-24 |
| 40 UK public contracts from this project's check of whole files | Not in the repository | Open Government Licence v3.0, by the default of each site | 2026-12-23 |
| 16 US contracts from the same check, by way of Pile of Law | https://huggingface.co/datasets/pile-of-law/pile-of-law | CC BY-NC-SA 4.0. Used to choose settings, and to train an earlier model that is not published. The model in `model/` never saw them | 2026-12-23 |

The model started from [cross-encoder/ettin-reranker-32m-v1](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1), Apache 2.0, read 2026-12-23. The questions about contracts and their labels were written by AI (Claude). ACORD's requests and grades are the work of lawyers. The practice lists from CUAD and LEDGAR were graded by patterns and by section headings.

That starting model learned in part from MS MARCO, whose terms (https://microsoft.github.io/msmarco/) allow non-commercial research only.

The trained model is in `model/`, published with the project owner's yes: version 1.0.0 on 2026-12-24, version 1.1.0 on 2026-12-25. Its licence and sources are in `model/NOTICE.md`.
