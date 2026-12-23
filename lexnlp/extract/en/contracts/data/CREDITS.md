# Where the contract models' training data came from

The files in this folder hold word weights learned from the documents below.
They hold no documents. The documents were cut to their openings, sorted into
types by title and turned into word counts.

| Source | Used for | Terms |
| --- | --- | --- |
| [KL3M EDGAR agreements](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements), ALEA Institute: contracts filed with the US SEC | both models | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| KL3M samples of SEC reports and US government publications, ALEA Institute | is-contract | CC BY 4.0 |
| [CUAD v1](https://zenodo.org/records/4595826), The Atticus Project | both models (`dev` half only) | CC BY 4.0 |
| [GOV.UK](https://www.gov.uk) model agreements, published contracts and guidance | both models (`dev` half only) | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| [Caselaw Access Project](https://static.case.law), court opinions | is-contract (`dev` half only) | public domain |
| [GovInfo](https://www.govinfo.gov), Federal Register | is-contract (`dev` half only) | US government work, public domain |

Contains public sector information licensed under the Open Government Licence v3.0.

LexPredict's ContraxSuite samples (CC BY-SA 4.0) are used to test the models,
never to train them.
