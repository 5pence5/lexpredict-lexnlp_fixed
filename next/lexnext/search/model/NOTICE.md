# Clause search model

Licence: Apache 2.0, in `LICENSE` in this folder. The rest of the package is MIT.

Made from [cross-encoder/ettin-reranker-32m-v1](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1), Apache 2.0. **Changed**, on 2026-12-24: trained further on 1,025 questions about 90 contracts (version 1.0.0). A copy was then trained further on lawyers' drafting requests, and version 1.1.0 is the plain average of the weights of the two. It was exported to ONNX and rounded to 7 bits. The tokenizer is unchanged.

**What it learned from**

- The 90 contracts: 28 from CUAD v1 by The Atticus Project (CC BY 4.0), 40 UK public contracts (Open Government Licence v3.0, by the default of each site), and 22 other public ones (Open Government Licence, CC BY 4.0, EU reuse decision, US public domain). Contains public sector information licensed under the Open Government Licence v3.0. No contract text is in this folder, and none of these bodies has endorsed the model.
- 57 drafting requests, with clauses graded by lawyers, from the training and validation parts of [ACORD](https://huggingface.co/datasets/theatticusproject/acord) by The Atticus Project (CC BY 4.0). Its 57 test requests were left out, but ACORD grades some of the same clauses for both.
- About 1,400 practice lists of clauses, put together by patterns and by section headings, from the development half of CUAD (CC BY 4.0) and the training part of LEDGAR. LEDGAR was taken from [LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue), which gives its licence as CC BY 4.0. LEDGAR's own page states no licence.
- The questions about the 90 contracts, and the passages each one needs, were written by AI (Claude). No person has checked them.
- The starting model was trained by others, in part on MS MARCO. The [terms of MS MARCO](https://microsoft.github.io/msmarco/) allow non-commercial research only. The makers of the starting model released it under Apache 2.0 all the same. If you plan to sell something that uses this model, take legal advice on that point.

Scores and limits are in `../README.md`.
