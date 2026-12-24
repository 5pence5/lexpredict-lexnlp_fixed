# Where the fact checker comes from

No contract text, no labels and no model weights are in this folder.

| What | Where | Licence | Used for |
| --- | --- | --- | --- |
| pplx-decider-flash-v1.3 (Perplexity, built on Qwen3.5-4B) | https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3 | Apache 2.0 | the model that was measured |
| The same model made smaller (Q4_K_M) by fxoz, not by Perplexity | https://huggingface.co/fxoz/pplx-decider-flash-v1.3-GGUF, SHA-256 be71648b53548959a995f5a4404264d9edefeab775ff51d3b6a14b3b882c7600 | Apache 2.0 | the file that was run |
| llama.cpp, from the source package of llama-cpp-python 0.3.38 | https://pypi.org/project/llama-cpp-python/0.3.38/ | MIT | runs the model. Not in this package: `DecisionModel` loads it if it is installed |
| finecat-nli-v2-m and -s, groundedness-guard-base, hallucination-guard-base | https://huggingface.co (dleemiller, Tamarillo, Horizon-Labs) | see each page | compared, not used |

All read on 2026-12-23. The fixed words around each question in
`local.py` are the model's own input format, as its published examples show it. The wordings in `claims.py`, the question in `decisions.py` and the
reasons in `answers.py` were written for this folder.
