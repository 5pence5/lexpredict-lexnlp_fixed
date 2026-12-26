# Clause search

Ask a plain English question about a contract, and get every clause that bears on it: the one that answers it, and the definitions, exceptions, schedules and clauses it leans on.

```python
from lexnext.search import ClauseSearch

search = ClauseSearch()
for hit in search.search(text, "Can we get out of this early?"):
    print(hit.path, text[hit.span.start : hit.span.end], hit.reason, hit.detail)
```

It takes text, or a `Document` from the Word or PDF reader. It keeps its work on the last four contracts, so the next question is quick. Nothing is sent anywhere.

If pages are missing, pass the `Document` to `search` or `scores`. A `reading.gap` annotation separates the passages on either side. Headings, definitions, clause links and nearby scores stay on their own side. The limit and character budget still apply to the whole document. Passing only the text loses these boundaries.

- `limit=` is the most clauses, `characters=` the most text in all of them.
- `reason` is why a clause is there: `words`, `model`, `definition`, `reference` or `nearby`. `detail` names the defined term or clause number that brought it.
- **An empty list never means that the contract is silent.** A blank question or a budget too small for any hit also gives an empty list.
- `scores(text, spans, question)` scores pieces you cut yourself, for filling a language model's window.

## How it works

1. The contract is cut at clauses, paragraphs and definitions. Each piece keeps the titles above it and the words that introduce its list.
2. Word search (BM25) looks for the words of the question and, with less weight, for the words contracts use instead: "get out early" also looks for "terminate" and "expire".
3. A good clause lifts what stands beside it, the definitions it uses, and the clauses it points to or is pointed to by.
4. With a model, up to 600 pieces are read together with the question. Set `ClauseSearch(ranker, most=...)` to change the limit. In a longer contract the model reads the best pieces by word search. Other pieces can still appear through shared words or links. Only a piece the model read can have `model` as its reason.

## With a model

```python
from lexnext.search.local import LocalRanker

search = ClauseSearch(LocalRanker())
```

The model comes with the package (38 MB, Apache 2.0, see `model/NOTICE.md`). It is a 32-million-weight Ettin re-ranker, trained further for this. It needs `pip install "lexnext[models]"`; without those packages you get `ModelUnavailableError`. `LocalRanker(folder)` opens another model. Any object with `scores(question, passages)` can take its place, if it runs on your machine.

`tools/pack_ranker.py` makes the model folder.

## How well it works

### Questions about one contract

Scored on 2026-12-24 on 20 contracts (180 questions) whose questions no part of this package was tuned or trained on: the share of questions where **every** needed clause is in what search returns. In brackets, the range that 95% of resamples by contract fall in.

| | Best 10 clauses | Best 6,000 characters (about 1,500 tokens) | Best 12,000 characters |
|---|---|---|---|
| Plain word search (BM25) | 24% (19 to 29) | 30% (24 to 36) | 48% (39 to 57) |
| This package, no model | 32% (26 to 38) | 41% (34 to 49) | 61% (51 to 69) |
| This package, with the model | 49% | 59% (52 to 66) | 77% |

At least one needed clause is in the best 6,000 characters for 79%, 87% and 98% of the questions.

By kind of question, with the model, at 6,000 characters: one clause answers it 92% (60 questions), it leans on other clauses 47% (60), the answer is scattered 45% (40), what happens on a breach 25% (20). **Breach questions are still weak**, and the count is small.

A question takes about 0.8 seconds with the model on four processor cores, and about 0.01 without.

Read these numbers with care:

- The model here is version 1.1.0. Version 1.0.0 got 57% on the same questions at 6,000 characters. The difference is within chance (-2 to +6 points), so on this test they are level.
- This was the third time these contracts were scored with a model.
- Eight of the 20 contracts come from CUAD, and 7% to 25% of the wording of each was in the practice lists of version 1.1.0, under other requests. On the other 12, which share none, it got 66% and version 1.0.0 64% (108 questions), so again level.
- Finding more is not yet shown to give better AI answers. A small local model answered 37 of these questions with 16 fully right, 15 partly and none wrong when version 1.0.0 chose the passages, and 21, 8 and 4 with the word search of `lexnext.ai`. That is too few to tell.
- The questions and the needed clauses were written by AI (Claude) and no person has checked them. So this is agreement with AI labels, not accuracy. Two AI readers working apart agreed on 84% (F1) of the needed passages before a third settled the rest.
- Questions were written to be hard: three in four need more than one clause, and they need 3.3 on average.
- Eight of the 20 contracts are commercial contracts from US filings (CUAD), the rest mostly public contracts and open agreements. All are in English.
- On the 20 tuning contracts version 1.0.0 found all in 64% at 6,000 characters and version 1.1.0 in 63%, both before rounding. Twelve open search and re-ranking models used as they come reached 43% to 58% there. Models that need their own downloaded code were not run, and neither were ColBERT-type models, so better ones may exist.

### Lawyers' drafting requests across many contracts

ACORD asks for clauses such as "cap on liability with an exception for fraud", and lawyers graded the clauses. On its 57 test requests, scored on 2026-12-24, NDCG@5 (100 is the best possible order):

| | NDCG@5 | NDCG@10 |
|---|---|---|
| This package, words only | 49.7 | 51.1 |
| With model version 1.0.0 | 53.6 | 56.0 |
| With model version 1.1.0 | 61.7 | 63.6 |

- The gain from the new version is 8 points, with a standard error of 1.6. It did better on 38 requests and worse on 10.
- The test requests were not used in training, but ACORD grades some of the same clauses for its training requests, and some also appear in the practice lists. With all of those clauses taken out the gain is 9.7 points, on the 44 requests that are left.
- These requests had been scored before with other models of this project. Nothing in version 1.1.0 was chosen on them.
- The ACORD paper reports 64.7 for its best open model and 79.1 for a system with GPT-4o (https://arxiv.org/abs/2501.06582), so this small model is behind both.
