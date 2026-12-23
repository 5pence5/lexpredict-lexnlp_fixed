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

RESULTS
