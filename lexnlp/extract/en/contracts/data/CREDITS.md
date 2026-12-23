# Where the contract models' training data came from

The files in this folder hold word weights learned from the documents below.
They hold no documents.

| Source | Used for | Terms |
| --- | --- | --- |
| [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project | both models (`dev` half only) | CC BY 4.0 |
| LexPredict `corpus/contract-types/0.1` | both models | published with LexNLP's releases for training its models; no separate terms confirmed |
| LexPredict `corpus/uspto-sample/0.1`, US patents | is-contract | same release series |
| LexPredict `corpus/sec-edgar-forms-3-4-5-8k-10k-sample/0.1`, SEC filings | is-contract | same release series |
| LexPredict `corpus/arxiv-abstracts-with-agreement/0.1`, arXiv abstracts | is-contract | same release series; arXiv offers its metadata under CC0 |
| LexPredict `corpus/eurlex-sample-10000/0.1`, EU documents | is-contract | same release series; the EU allows reuse with credit |
| [Caselaw Access Project](https://static.case.law), court opinions | is-contract (`dev` half only) | public domain |
| [GovInfo](https://www.govinfo.gov), Federal Register | is-contract (`dev` half only) | US government work, public domain |

LexPredict's ContraxSuite samples (CC BY-SA 4.0) are used to test the models,
never to train them.
