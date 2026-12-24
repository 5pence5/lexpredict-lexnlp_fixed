# A second look at every fact

`lexnext.check` asks a second model whether the text bears out what was found in it. A quote can be genuine and the answer still wrong, so this reads the fact and its clause together.

```python
from lexnext import extract
from lexnext.check import Checker, DecisionServer

checker = Checker(DecisionServer("http://127.0.0.1:8080"))
result = extract(text, locale="en")
for checked in checker.check_finds(result, text):
    print(checked.verdict.support, checked.claim.statement)
```

Each fact gets one of three answers:

- **supported**: every part of it is in the text.
- **contradicted**: the text says something else, such as another person, amount or time.
- **open**: the text doesn't settle it, or only bears out part of it.

It never changes or removes a find. The caller decides what to do with the answer.

## How it works

1. `claim(find, text)` says the find in one plain sentence, for example: `This text puts a duty on The Supplier: "shall deliver the Goods".`
2. It cuts out the clause around the find and marks the words at issue. Parts that stand far away, such as the words that open a list, are read too.
3. The model reads both and splits its belief between the three answers.
4. A find that scores under 0.7 for "supported" is not called supported. `Limits` changes that, for all kinds or for one.

It covers duties, permissions, bans, exemptions, deadlines, parties, defined terms, clause references, money, percentages, durations and dates. `check_finds` leaves out every other kind, so a find that is missing from its output wasn't checked.

`verdict.score` is the model's own number. **It is not a measured probability**, so don't use it as a confidence.

## The model

The measured model is Perplexity's pplx-decider-flash-v1.3 (4 billion parameters, Apache 2.0). It is not in this package. To run it:

1. Download `pplx-decider-flash-v1.3-Q4_K_M.gguf` (3.8 GB) from https://huggingface.co/fxoz/pplx-decider-flash-v1.3-GGUF and compare its SHA-256 with [SOURCES.md](SOURCES.md).
2. Start llama.cpp's server. Its version must know the `pplx-decider` type:

        llama-server -m pplx-decider-flash-v1.3-Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
            -np 1 -c 2048 -b 2048 -ub 2048 --cache-ram 0

Keep `-np 1`: each question must be read on its own. Text longer than 2,048 tokens isn't read: the verdict is "open" and `verdict.reading` is None. For longer text, raise `-c`, `-b` and `-ub` together.

**Contract text stays on your computer.** `DecisionServer` refuses any other address unless you pass `allow_remote=True`, and it ignores proxy settings.

**It is slow without a graphics card:** about 6 to 8 seconds a fact on 4 processor cores, so a contract with 100 facts takes 10 to 13 minutes. Check the facts that matter most, not only those that look doubtful: many wrong facts come from extractors that were sure of them.

### Faster: read each clause once

`DecisionModel` runs the same file inside your program, without a server. It can read a clause once for all the facts in it, instead of once for each fact:

```python
from lexnext.check import Checker, DecisionModel

with DecisionModel("pplx-decider-flash-v1.3-Q4_K_M.gguf", threads=4) as model:
    checker = Checker(model, shared=True)
    for checked in checker.check_finds(result, text):
        ...
```

It needs `pip install llama-cpp-python` (0.3.38 was tried; pip builds it, so a C++ compiler must be there). Set `threads` to the number of real processor cores. It needs about 7 GB of memory.

On three whole contracts with 95 facts this took 2.5 seconds a fact on 4 cores, against 5.8 when the same program read each fact alone.

It judges about as well, but not in the same way. Both were run on 300 facts neither had seen, each with its own cut-off fixed beforehand (0.8 for the shared reading, 0.7 for each fact alone):

| | Wrong facts caught | Right facts doubted | Weighted | Wrong facts among the supported |
| --- | ---: | ---: | ---: | ---: |
| Each clause once | 50 of 88 | 25 of 212 | 61% and 4% | 5.4% |
| Each fact alone | 47 of 88 | 15 of 212 | 52% and 3% | 6.5% |

"Weighted" is explained under [How well it works](#how-well-it-works). Without a check, 12.2% of these facts are wrong. The weighted gaps are within chance: the shared reading catches 3 points fewer to 25 more, and doubts 1 point fewer to 3 more (90% intervals over contracts). At one fixed loss of right facts, the shared reading was a little weaker on the tuning facts (33 or 34 caught where the other caught 39). So take the shared reading for speed, not for quality. These facts come from training contracts that the extractors were tuned on.

Leave `shared` out to read every fact alone, as the server does. The scores of the two ways are not on the same scale, so a table or limit made for one does not fit the other.

`model.choose(text, [Question("Is it a duty?", {"yes": "It is", "no": "It is not"})])` asks anything else about a text. The text is read once, and no question sees another.

Any other model fits in too. It needs one method, `read(pairs)`, which returns a `Reading` for each pair of passage and statement. To support `shared=True` it also needs `read_shared`, see `SharedReader`.

## AI answers

`AnswerCheck(checker).check(claims)` does the same for answers to questions. Each claim needs `asked`, `said`, `quotes` and `clauses`, as in `lexnext.ai`. It says "yes", "no" or "unclear". An answer with no quote is never "yes".

On 78 answers to yes-or-no questions, judged by an AI model, it passed 40 of 45 right answers, 8 of 27 wrong ones and all 6 that were partly right. On 70 answers to open questions, such as "What happens if ...?", it did badly: it passed 32 of 39 right answers but also 6 of 7 wrong ones, so don't rely on it there. (17 of 20 partly right ones and 3 of 4 answers saying that the contract is silent passed too.)

## How well it works

All judgements below were made by AI readers: two apart, and a third where they disagreed. No person has checked them, so these figures are agreement with AI readers, not accuracy.

The cut-off of 0.7 was set on 230 facts from training contracts. The figures come from one run on 395 facts from 43 other contracts: every seriously wrong fact among those the readers judged there, and up to 24 right ones of each kind. Small flaws that would mislead nobody are left out of the table: of 98 facts with one, the check doubted 8.

| Kind | Wrong facts caught | Right facts doubted |
| --- | ---: | ---: |
| Money | 10 of 12 | 0 of 24 |
| Deadlines | 13 of 19 | 3 of 24 |
| Permissions | 14 of 28 | 1 of 24 |
| Clause references | 4 of 8 | 2 of 24 |
| Duties | 20 of 43 | 2 of 24 |
| Parties | 5 of 12 | 0 of 24 |
| Bans | 3 of 10 | 1 of 24 |
| Exemptions | 1 of 2 | 0 of 18 |
| Defined terms | 0 of 2 | 0 of 24 |
| Percentages | 1 of 1 | 0 of 12 |
| Durations | 1 of 1 | 0 of 24 |
| Dates | none to catch | 0 of 11 |
| **All** | **72 of 138** | **9 of 257** |

The readers were given more doubtful facts than a contract really holds. Weighted back to what the extractors really return, the check catches 40% of the wrong facts (31 to 49%) and doubts 5% of the right ones (2 to 8%). Without it, 11.0% of facts are wrong. Among those it calls supported, 7.2% are (5.3 to 9.9%). Ranges are 90% intervals over contracts.

**A second set, 190 facts from other contracts, was weaker.** It caught 41 of 86 wrong facts and doubted 15 of 104 right ones. Weighted, that is 45% (34 to 57%) and 7% (3 to 13%), and wrong facts fall from 12.5% to 7.8%. Money was the big difference: 4 of 18 caught, against 10 of 12 in the first set. No ban was caught (0 of 7). This run stopped at 190 of 259 facts, which were in random order, and each of its facts was judged by one reader only.

What to keep in mind:

- **The cut-off is not an error rate.** The share of wrong facts that gets through changes from one set of contracts to the next.
- **"Supported" still isn't proof.** Weighted as above, it misses 6 in 10 wrong facts.
- **"Contradicted" and "open" are not told apart well.** Of 24 caught facts that the readers called open, it called 22 contradicted. Treat both as "check this".
- Rows with fewer than 10 wrong facts say little about that kind.
- The extractors were tuned on some of these contracts, so their own share of wrong facts may be higher on new ones.
- A higher cut-off catches more and doubts more: at 0.8, 50% and 8%; at 0.9, 85% and 36%.

Two ready-made text-support models of 150 and 310 million parameters were tried on the same 395 facts. At the same loss of right facts, finecat-nli-v2-m caught 5 of the 138 wrong ones and groundedness-guard-base none. They take under 0.1 seconds a fact. A short trial of training such a model on our own judged facts was stopped early and showed no clear gain. Models that need code from their own page to run were not tried.

The run gives nearly the same numbers as Perplexity's original: on 22 published sample questions, 20 top answers agree and probabilities differ by 0.01 on average and 0.06 at most.
