# Clause search

Ask a plain English question about a contract, and get every clause that bears on it: the one that answers it, and the definitions, exceptions, schedules and clauses it leans on.

```python
from lexnext.search import ClauseSearch

search = ClauseSearch()
for hit in search.search(text, "Can we get out of this early?"):
    print(hit.path, text[hit.span.start : hit.span.end], hit.reason, hit.detail)
```

It takes text, or a `Document` from the Word or PDF reader. It keeps its work on the last four contracts, so the next question is quick. Nothing is sent anywhere.

- `limit=` is the most clauses, `characters=` the most text in all of them.
- `reason` is why a clause is there: `words`, `model`, `definition`, `reference` or `nearby`. `detail` names the defined term or clause number that brought it.
- **An empty list never means that the contract is silent.** It means that no word was shared.
- `scores(text, spans, question)` scores pieces you cut yourself, for filling a language model's window.

## How it works

1. The contract is cut at clauses, paragraphs and definitions. Each piece keeps the titles above it and the words that introduce its list.
2. Word search (BM25) looks for the words of the question and, with less weight, for the words contracts use instead: "get out early" also looks for "terminate" and "expire".
3. A good clause lifts what stands beside it, the definitions it uses, and the clauses it points to or is pointed to by.
4. With a model, every piece is also read together with the question.

## With a model

```python
from lexnext.search.local import LocalRanker

search = ClauseSearch(LocalRanker("/models/clause-search"))
```

The model is a 32-million-weight Ettin re-ranker, trained further for this. It is **not in this package and not published**. Without its folder you get `ModelUnavailableError`. It needs `onnxruntime`, `numpy` and `tokenizers<1`. Any object with `scores(question, passages)` can take its place, if it runs on your machine.

`tools/pack_ranker.py` makes the model folder.

## How well it works

Scored once, on 2026-12-23, on 20 contracts (180 questions) that were kept back until the end: the share of questions where **every** needed clause is in what search returns. In brackets, the range that 95% of resamples by contract fall in.

| | Best 10 clauses | Best 6,000 characters (about 1,500 tokens) | Best 12,000 characters |
|---|---|---|---|
| Plain word search (BM25) | 24% (19 to 29) | 30% (24 to 36) | 48% (39 to 57) |
| This package, no model | 32% (26 to 38) | 41% (33 to 48) | 59% (51 to 68) |
| This package, with the model | 50% (41 to 59) | 59% (52 to 67) | 77% (69 to 84) |

At least one needed clause is in the best 6,000 characters for 79%, 87% and 99% of the questions.

By kind of question, with the model, at 6,000 characters: one clause answers it 92% (60 questions), it leans on other clauses 47% (60), the answer is scattered 45% (40), what happens on a breach 25% (20). **Breach questions are still weak**, and the count is small.

A question takes about 0.9 seconds with the model on four processor cores, and about 0.01 without.

Read these numbers with care:

- The questions and the needed clauses were written by AI (Claude) and no person has checked them. So this is agreement with AI labels, not accuracy. Two AI readers working apart agreed on 84% (F1) of the needed passages before a third settled the rest.
- Questions were written to be hard: three in four need more than one clause, and they need 3.3 on average.
- Eight of the 20 contracts are commercial contracts from US filings (CUAD), the rest mostly public contracts and open agreements. All are in English.
- On the 20 tuning contracts the model version found all in 62% at 6,000 characters. Twelve open search and re-ranking models used as they come reached 43% to 58% there. Models that need their own downloaded code were not run, and neither were ColBERT-type models, so better ones may exist.
