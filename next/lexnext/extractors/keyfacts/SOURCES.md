# Sources

No code, table or word list was copied. The patterns were written for this library.

The 2026-12-27 change to whitespace matching in [term.py](term.py) uses the existing MIT-licensed expression in this project. Checks used invented sentences and the development split of the [linked contracts](../../../dataset/README.md), with [sources](../../../dataset/sources.toml) and [reuse terms](../../../dataset/LICENCES.md).

- **CUAD v1**, The Atticus Project, CC BY 4.0: https://www.atticusprojectai.org/cuad and https://zenodo.org/records/4595826. 146 of its contracts were read to tune the wording, and the answers that people gave for title, dates, renewal, notice, governing law, assignment, termination, liability, exclusivity, non-compete and audit rights were used to count mistakes. No contract text or answer from it is stored here.
- **KL3M EDGAR agreements**, ALEA Institute, CC BY 4.0: https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements. Clauses from it were read to widen the wording for bans on competing and audit rights. No text from it is stored here.
- **The model for the end** (not stored here) starts from [Ettin 32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (MIT). It learned from the end dates that people marked in 280 of CUAD's official training contracts, and from 197 KL3M EDGAR agreements in which an AI model marked the sentence that states the end. 187 of the CUAD contracts are in this project's own test half, so the model must not be scored there.
- **The model for all contract-wide rules** (not stored here) starts from [Ettin 32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (MIT). It learned from 331 contracts from KL3M EDGAR agreements (CC BY 4.0) and [GOV.UK](https://www.gov.uk) (Open Government Licence v3.0) that AI readers marked, and from what people marked in the 146 CUAD contracts named above. 46 more were used to choose its settings. The 58 test contracts come from the same two public sources and were used for nothing else.
- **Words that stop a fact** (`scope.py` and the patterns beside it, 2026-12-29) were written for this library from invented sentences about work rules, mining, loans and settlements. 703 public contracts were used to count results. None of their text is stored here.
- Place names come from the parties extractor: see [its sources](../parties/SOURCES.md).

- **Renewal and notice wording** added on 2026-12-26 was written for this library. The bundled public agreements were checked for regressions, including the notice of termination in the HUD 811 lease.
- **Notice window numbers** use the library’s English number reader in `extractors/deadlines/quantities.py`. The new tests use invented dates and clauses.

All text in `tests/extractors/keyfacts/` is invented.
