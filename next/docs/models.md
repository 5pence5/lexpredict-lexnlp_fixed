# Optional models

Everything in the [quick start](quick-start.md) works without a model you have to fetch: rules, and small word models inside the package. You can add more. All of these are optional, and no model is ever downloaded, and nothing sent anywhere, unless you do it.

| What you want | Model | Can you get it? | Needs |
|---|---|---|---|
| Answers to questions, with checked quotes | Gemma 4 E4B, through Ollama | Yes, free | 5 GB file, 6 to 8 GB of memory |
| More parties and liability caps | The same | Yes, free | The same |
| Better answers | A hosted model such as Claude | Yes, paid | Internet. **The contract leaves your computer** |
| A second look at each fact | pplx-decider, through llama.cpp | Yes, free | 3.8 GB file, patience: 6 to 8 seconds a fact |
| More duties, time limits, terms and clause types | Small models made for this package | **Not published yet** | 40 to 80 MB each, an ordinary processor |

## Ask questions in your own words

1. Install [Ollama](https://ollama.com/download).
2. Fetch the model, once: `ollama pull gemma4:e4b-it-qat`
3. Ask:

        python -m lexnext.ai your-contract.docx "Can the supplier end the agreement early?" --ollama gemma4:e4b-it-qat

Or from Python:

<!-- no-run: needs Ollama and the model -->
```python
from lexnext import open_document
from lexnext.ai import Ollama, ask

contract = open_document("your-contract.docx")
answer = ask(contract.text, "Who pays for delivery?", model=Ollama("gemma4:e4b-it-qat"))
if answer:
    print(answer.text)
    for quote in answer.quotes:
        print("  ", quote.clause, quote.text)
else:
    print(answer.status)  # such as "not_found" or "check_the_text"
```

If it says that the model server could not be reached, start Ollama first. The model runs on your computer, about 40 seconds a question without a graphics card. Every quote is checked word for word. **A genuine quote does not make an answer right:** in a small test, 18 of the 28 answers it stood behind were right, 9 left something out and 1 was wrong. An AI was the judge, and no person has checked it. [More on asking](../lexnext/ai/README.md)

## Find more parties

Without a model, the library misses many parties in forms, templates and public contracts. The same kind of model finds far more: 81% against 35% for the rules alone on 122 public contracts, compared with labels that AI made and no person has checked. [How to use it](recipes.md#find-the-parties-with-a-model-on-your-own-machine). For liability caps, see [money terms](../lexnext/extractors/money/README.md#more-caps-with-a-local-model).

## Use a hosted model

    pip install "lexnext[claude] @ git+https://github.com/5pence5/lexpredict-lexnlp_fixed#subdirectory=next"

Put your key from the [Claude Console](https://platform.claude.com/) in the environment variable `ANTHROPIC_API_KEY`, and name the host. Without `allow_send_to` it refuses, so a contract is never sent by accident.

<!-- no-run: needs an account, and sends the text -->
```python
from lexnext.ai import Claude

model = Claude("claude-opus-5-6", allow_send_to="api.anthropic.com")
```

You can hide names and see exactly what would be sent first: [Privacy](../lexnext/ai/README.md#privacy).

## Check facts with a second model

It reads each fact beside its clause and says whether the text bears it out. [How to set it up](../lexnext/check/README.md#the-model)

## The small models made for this package

They read together with the rules on an ordinary processor. **They are not published yet**, so this part is for those who have a copy or train their own. Put each one in a folder of its own inside one folder, and install the extra `models`:

    pip install "lexnext[models] @ git+https://github.com/5pence5/lexpredict-lexnlp_fixed#subdirectory=next"
    lexnext your-contract.docx --models path/to/models --format summary

<!-- no-run: the models are not published -->
```python
from lexnext import extract
from lexnext.with_models import engine_with_models

engine = engine_with_models("path/to/models")
result = extract(contract, locale="en-GB", engine=engine)
```

It uses whichever of these it finds, and the rules for the rest. With none, or without the extra, there is an error and never a silent fall back. `provenance.extractor_id` of a result ends in `.model` when a model took part, or in `.finder` for `contract-rules`.

| Model | What it adds | Rules alone | With the model |
|---|---|--:|--:|
| `obligations` | Duties, rights and bans, of the right kind | 59 (54 to 64) | 70 (66 to 76) |
| `contract-facts` | Parties | 45 (30 to 57) | 59 (49 to 67) |
| | Time limits | 58 (50 to 63) | 69 (62 to 74) |
| `terms` | Defined terms | 83 (72 to 88) | 87 (79 to 92) |
| `contract-end` | When the contract ends, right for contracts that say so | 35 of 56 | 42 of 56 |
| `contract-rules` | Sentences with a contract-wide rule, such as audit rights or insurance | 50% found | 59% found, share wrong about the same |
| `clause-types` | What each clause is about, main types found | 68% (63 to 73) | 76% (72 to 80) |
| | The same, share of labels right | 73% (69 to 78) | 78% (74 to 82) |
| `money-purpose` | What an amount is for, share right | 35% (21 to 60) | 48% (34 to 71) |
| `contract-passages` | The words that answer 41 review questions | none | finds 60%, 80% right |

These are scores (F1) from one final run on 31 contracts that had been kept back, 30 for `money-purpose`. `clause-types` was scored once on 800 clauses from 215 other contracts. `contract-end` was scored once on 90 US filings that nobody had read, and gave an end in 7 instead of 4 of the 34 that state none. `contract-rules` was tested once on 58 varied contracts that nobody had read, and takes the place of `contract-end` when a folder holds both. In brackets is the range that 95% of resamples by contract fall in. **AI made the labels and no person has checked them, so this is agreement, not accuracy.**

`contract-passages` is the exception: people marked its 102 test contracts, the official test of [CUAD](../lexnext/extractors/passages/README.md). It asks the questions as CUAD puts them, mostly about US filings, and it adds about 1.5 seconds for each 50,000 characters.

For many documents, each process loads its own copy:

<!-- no-run: starts processes, and the models are not published -->
```python
from functools import partial

from lexnext import extract_many

if __name__ == "__main__":
    factory = partial(engine_with_models, "path/to/models")
    for result in extract_many(texts, locale="en", engine_factory=factory, workers=2):
        ...
```

Another model ranks clauses for search. [Clause search](../lexnext/search/README.md) says how to get it and what it adds.
