# Sources

The code was written without opening the source of LexNLP. All sources were used on 2026-12-23.

| What | Where from | Licence |
| --- | --- | --- |
| Company endings (`legal_forms.py`), role words (`roles.py`) | Written for this project from general knowledge, extended while reading the tuning contracts below | MIT, as the code |
| Place names (`places.py`) | Written for this project. Codes follow the ISO 3166-1 and 3166-2 standards | MIT, as the code |
| Contracts for tuning and measuring | [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project. Read, not copied here | CC BY 4.0 |
| Labels in `tests/extractors/parties/evaluation/` | Made for this project by AI models from CUAD contracts. They quote names, titles and business addresses, and short phrases. Addresses of individuals are left out | CC BY 4.0, credit to The Atticus Project |
| Second set for tuning and measuring | [chenghao/sec-material-contracts-qa](https://huggingface.co/datasets/chenghao/sec-material-contracts-qa). Neither text nor labels are copied here | Apache-2.0 |
| Long and varied SEC contracts for tuning and measuring | [chenghao/sec-material-contracts](https://huggingface.co/datasets/chenghao/sec-material-contracts). Read only. Neither text nor labels are copied here | CC BY-SA 4.0 |
| List of US filers (read from a file you supply, not copied) | [SEC EDGAR](https://www.sec.gov/Archives/edgar/cik-lookup-data.txt) | US government data |
| Register of legal entity identifiers (called on request, not copied) | [GLEIF API](https://www.gleif.org/en/lei-data/gleif-api) | CC0 1.0 |
| UK company register (called on request, needs a free key) | [Companies House API](https://developer.company-information.service.gov.uk/) | Set by Companies House |

The contracts and people in the tests are invented.
