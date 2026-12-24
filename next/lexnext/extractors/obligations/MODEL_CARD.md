# Obligations model

An optional token model that finds norms and their parts. The weights are not in this repository or in the package.

- **Base model:** [Ettin encoder, 68M](https://huggingface.co/jhu-clsp/ettin-encoder-68m), MIT. Its makers give the training data as MIT too. Most of that is text from the web, as with nearly all such models.
- **Shape:** the encoder, one layer that scores each word as the main verb of a norm of one of four kinds, and one that marks the seven other parts for a given verb. A small learned vector says which of two labelling guides to follow.
- **Files:** `encoder.onnx`, `parts.onnx`, `tokenizer.json` and `model.json`, for `lexnext.models`.

This card is about version 2.0. Before it came a 32M model, which was used only inside the project.

## Training

1. **Warm-up:** 11,437 passages, one pass. The labels came from the rules in this folder and the older 32M model.
2. **Main training,** three passes over 3,558 passages with 11,110 norms:
   - 2,171 passages labelled by an AI (Claude Opus 5.6) from this folder's guide.
   - 1,387 passages from 138 contracts of the linked dataset, labelled by AI from that dataset's guide and then audited by AI.

No person has checked these labels.

| Source | Terms |
| --- | --- |
| UK government templates and agreements (GOV.UK and similar) | Open Government Licence v3.0 |
| US government agreements | Public domain, or CC0 |
| CUAD, The Atticus Project | CC BY 4.0 |
| [KL3M EDGAR agreements](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-agreements), ALEA Institute | CC BY 4.0 |
| Other contracts of the linked dataset | CC BY 4.0, CC0 or Decision 2011/833/EU, as recorded there |

Each source was checked against its own licence page on 2026-12-23. The Lambert toolkit agreements on GOV.UK were taken out, because they may be reused only for collaborative research. So was one report marked "all rights reserved". The older 32M model had seen about 30 passages from these, and it helped to label the warm-up passages. None of their text is in the training of this version.

Not used: datasets with non-commercial or share-alike terms.

The list of contracts is kept with the weights. If the weights are published, publish it with them, because the licences ask for credit. The training passages are not published.

## Kept apart

35 contracts were kept for the one test in the README. All training passages that share more than a tenth of their 12-word runs with one of them were left out, 48 of the main set and 220 of the warm-up. Six linked contracts that share text with them were left out too.

Many tuning contracts of the linked dataset are in the training text, so scores of the final model on them are too high. Use the finds of the five test copies for those.

## Limits

- English contracts only, mostly from the UK and the US.
- It learned from AI labels, so it repeats their mistakes. Figures in the README are agreement with AI labels, not accuracy.
- Actors are left empty when the text does not name them.
