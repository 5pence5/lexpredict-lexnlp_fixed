# Sources

| What | Where from | Terms | Date |
|---|---|---|---|
| Currency codes, names and minor units in `currencies.py` | ISO 4217 lists one and three, published by SIX, the ISO 4217 maintenance agency: https://www.six-group.com/en/products-services/financial-information/data-standards.html | Codes and names are facts. The files are not included | List published 2026-09-17, read 2026-12-23 |
| Other currency names, symbols and abbreviations | Written for this package | MIT | 2026-12-23 |
| All word lists in `phrases.py`, `meaning.py`, `read.py` and `schedule.py` | Written for this package | MIT | 2026-12-23 |
| `purpose.json`, the weights of the purpose model | Trained for this package. See below | MIT | 2026-12-23 |
| Test sentences | Invented | MIT | 2026-12-23 |

The rules were tuned on passages from two collections, both CC BY 4.0. No text from either is included here.

- CUAD, the Contract Understanding Atticus Dataset by The Atticus Project: https://www.atticusprojectai.org/cuad
- `alea-institute/kl3m-data-edgar-agreements`, contracts filed with the US Securities and Exchange Commission, collected by the ALEA Institute: https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements

## The purpose model

- **What it is.** A linear model: one row of weights for each word or pair of words near an amount. It holds only words that appear in at least five unrelated filings, so that names of people and parties stay out.
- **Labels.** AI readers (Claude) labelled about 4,200 amounts from those two collections. No person has checked them. On 200 amounts read twice, two AI readers gave the same purpose 90.5% of the time.
- **Teacher.** `jhu-clsp/ettin-encoder-68m` (MIT, https://huggingface.co/jhu-clsp/ettin-encoder-68m) was trained on those labels and then labelled about 11,000 more amounts. The linear model learned from both. The teacher is not included.

## The optional purpose model

- **What it is.** `jhu-clsp/ettin-encoder-150m` (MIT) with one added layer, trained for this package. This is version 3.0.0. Version 2.0.0 was built on `jhu-clsp/ettin-encoder-68m`. The weights are not included.
- **Labels.** About 7,500 amounts labelled by AI readers (Claude). No person has checked them. Another 926 amounts were labelled by an earlier version together with Gemma 4 E4B (Apache 2.0).
- **Where the text came from.** CUAD and `alea-institute/kl3m-data-edgar-agreements`, both CC BY 4.0, as above. Public agreements and templates from the UK under the Open Government Licence v3.0, and from other countries under CC BY or similar open terms. US government agreements in the public domain. Part of it is a private set of labelled contracts.
- **Not used.** Text with non-commercial or share-alike terms.
- **Kept apart.** The contracts in the comparisons were not trained on, and none of the 76 shares more than 30% of its wording with the training passages.
