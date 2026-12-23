# Ask a language model, and check its quotes

Optional. Ask open questions about a contract, or fill in fields you define. Every answer comes with quotes, and code checks each one word for word against the contract. If a quote fails, you get no answer.

Nothing here runs unless you build a model and pass it in. A model on another machine also needs you to name that machine.

## Ask a question

```python
from lexnext.ai import Ollama, ask

model = Ollama("qwen3:4b-instruct")  # runs on this machine
answer = ask(text, "Can the supplier end the agreement early?", model=model)

if answer:
    print(answer.text)
    for quote in answer.quotes:
        assert text[quote.start : quote.end] == quote.text
else:
    print(answer.status, [issue.message for issue in answer.issues])
```

| Status | Meaning |
|---|---|
| `answered` | There is an answer, and every quote behind it is in the document |
| `check_the_text` | There is an answer with genuine quotes, but the two checks of whether they support it disagree. Read the quotes first |
| `left_blank` | The contract has a place for it that is still empty, such as "[insert date]". The quotes show where |
| `not_found` | The model read all of the document and found nothing |
| `not_found_in_part_read` | Nothing was found, but some of the document was not read |
| `conflict` | A field has several different values. They are in `alternatives` |
| `withheld` | The model gave an answer that failed the checks. You never see its text |
| `failed` | The model could not be used |

An answer you should check is false in `if answer:`, so it is never used by accident. Its text and quotes are there when you ask for them. For a field, `value` is then `None` and the value is in `found`.

Use `ask_many` for several questions about one document.

## How a question is answered

1. **Find.** The contract is cut into passages, and the ones that fit the question best are chosen, about two pages. The search knows the words contracts use: "how long does it last" also looks for "term", "period" and "expire".
2. **Read.** The model sees those passages with a number before each sentence. It answers and names the numbers. The program cuts the quotes from the contract, so a quote is always genuine.
3. **Check.** The answer is checked against its sentences, see below.
4. **Read on.** Without an answer, or when it was refused, the next best passages are read, about three pages. `rounds=2` is the default. `rounds=None` goes on to the end of the contract, and only then can you get `not_found`.

`search=` takes a better search: any object with `scores(text, spans, query)`. It must run on this machine.

## Fill in fields

```python
from lexnext.ai import Field, fill

filled = fill(
    text,
    [
        Field("cap", "the most the supplier can have to pay in damages", "money"),
        Field("notice", "how long before ending the agreement notice must be given", "duration"),
        Field("law", "the law that governs the agreement"),
        Field("assignable", "whether the customer may assign without consent", "yes_no"),
    ],
    model=model,
)
filled["cap"].value  # MoneyValue(amount=Decimal('5000000'), currency='USD')
```

Types are `text`, `number`, `money`, `percent`, `date`, `duration`, `yes_no` and `choice`. Use `many=True` when several values can be right.

To get fields as normal extractions, build a `FieldExtractor` and add it to a `Registry`. Their kind is `answer.<field name>`, unless the field names another in `kind`.

## Use what the extractors found

```python
from lexnext import extract

facts = extract(text, locale="en-US").extractions
answer = ask(text, "When does the agreement end?", model=model, facts=facts)
```

Passages with a fact of the right kind are then read earlier, such as those with dates for "when".

Fields are read from the whole contract. When nothing sound is found, the model takes one closer look at the likeliest passages, and is told which facts are in them. It still has to quote the contract. Such a value has the issue `found_on_second_reading`. `look_again=False` turns this off.

## What is checked

1. **The quote is in the document.** For questions the program cuts it from there. For fields the model copies it, so that the value stands in few words, and the copy is checked: every word, in order, with the same case and punctuation. Only spacing and the shape of quotation marks and dashes may differ, and a page number, running header or ruled line in the middle of a sentence may be left out (`over_page_break`). The text you get is cut from the document, never taken from the model.
2. **The quote does not cut a word or figure.** "$5" is not a quote from "$5 million", and "exclusive" is not a quote from "non-exclusive".
3. **The quote does not hide a condition.** If the rest of the sentence has a "not", "except", "unless" or similar, you get the whole sentence, marked `widened`.
4. **The value is in the quote.** Money, dates, percentages, durations and numbers are read from the quote by code and compared. A calculated date is refused. `text` values are copied from the document.
5. **The figures in an answer are in its quotes.**
6. **The quote supports the answer.** Code cannot check this, so a model looks twice. Once it compares the answer with the quotes. Once it answers the question from the clause around them, without seeing the answer. If both agree, the answer stands. If one does, you get `check_the_text`. If neither does, the answer is withheld. `support` tells you which check was made: `stated` by code, `judged` or `doubtful` by a model, or `unchecked`.

`check=` takes another way to decide this, such as a small model made for it: any object with `check(claims)` that returns a `Verdict` for each. It must run on this machine.

The check is made for every answer and every single value. For a field with `many=True` it is made only with `second_look="always"`.

A model that fails gets one more try.

"The contract does not mention X" is never an answer, because no quote can prove it. You get `not_found`.

## Privacy

- There is no default model, and no setting in the environment turns one on.
- A model on another machine is refused until you pass `allow_send_to` with its exact host name. Another computer in your office counts as another machine.
- Ollama also offers cloud models at the same local address. They are recognised and refused in the same way.
- Redirects are never followed. A proxy is never used for this machine.
- `Asker(model).preview(text, questions)` returns what would be sent, without sending it.
- `answer.calls` records each request: which model, which host, how much text, and a hash of it.
- Errors and request records hold no document text. Answers do, so treat them as confidential as the document.

```python
from lexnext.ai import Asker, Claude

model = Claude("claude-opus-5-6", allow_send_to="api.anthropic.com")
asker = Asker(model, mask={"Acme Ltd": "Buyer One", "Acme": "Buyer Two"})
```

`mask` swaps names before anything is sent and swaps them back in the results. Quotes and positions are those of the original.

Check how long a provider keeps your text. Claude Opus 5.6, for example, needs 30-day retention. `claude-opus-5-5` can be used without it.

## Models

| Class | For |
|---|---|
| `Ollama(name)` | Models in Ollama |
| `OpenAICompatible(name, base_url=..., context_tokens=...)` | llama.cpp, vLLM, LM Studio, OpenAI and others |
| `Claude(name, allow_send_to=...)` | Claude, with the `claude` extra. Sign in with `ant auth login` or set `ANTHROPIC_API_KEY`. [How to get `ant`](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart) |
| `Recorder(model, path)`, `Replay(path)` | Saving replies and playing them back, for tests |

Anything with `name`, `destination`, `allow_send_to`, `context_tokens` and `generate(request)` also works.

From the command line:

    python -m lexnext.ai contract.txt "Which law governs?" --ollama qwen3:4b-instruct

## Long documents

A question about 200 pages takes as long as one about 20, because only the closest passages are read. Fields are read from the whole document, in several requests if needed.

`read="all"` reads the whole document for questions too. The model then copies its quotes, and answers from different parts are put side by side and asked about again. `read="relevant"` reads only one window, for questions and fields. `max_requests` refuses a document that would take more first requests than you want.

## How well it works

One small local model, `qwen3:4b-instruct` in Ollama on four CPU cores, was asked
132 questions about 22 public contracts from the development half of CUAD. The plan
was 144 questions over 24 contracts; the model server reached a time limit before the
last two, which were cut by file order and not by result.

| | Answered | Withheld | Not found |
|---|---|---|---|
| CUAD marks a passage that answers it (78) | 53 | 17 | 8 |
| CUAD marks nothing (54) | 3 | 7 | 44 |

- All 58 quotes returned are in the contract word for word.
- 51 of the 53 answers quote text that overlaps the passage CUAD marks. That shows
  the right place was found, not that every answer is right.
- A question took about 41 seconds.

An exact quote does not make an answer right. All 56 answers were read against their
quotes by an AI reviewer, not a lawyer, and these did not hold up:

- "Yes, a party can end this without giving a reason", over a quote that lists the
  reasons needed. The second look let it through.
- A notice period for ending the contract given as the notice period for stopping a
  renewal.
- An appointment that is exclusive at first described as not exclusive.
- Arguable: two exclusions of consequential loss given as a limit on liability.

The 17 withheld answers are the main cost. The commonest causes were a quote that is
not in the text, often because a page number or a ruled line splits the sentence, and
a second look that did not agree.

Read these numbers with care. The set is small, favours short contracts and rare
clauses, and is not a random sample. In a check of 15 questions, 6 of the "marks
nothing" labels were wrong or arguable. Not measured: larger or hosted models, and
`fill()` with typed fields on real contracts. `tools/cuad_build.py` and
`tools/cuad_run.py` repeat the run.

## What it does not do

- A checked quote is not proof that the answer is right. The model may have missed a better clause, and the second look can be wrong.
- Conditions in another clause are not seen by the check for hidden conditions. Its words are English only.
- Masking hides only the names you list. A misspelt name, an address or the context can still give a party away.
- A gateway on this machine that passes requests on to someone else cannot be recognised, apart from Ollama's.
- The document may contain instructions aimed at the model. It has no tools and can only return quotes and answers, so the worst it can do is mislead. The checks limit that but do not rule it out.
- No confidence is given, because none has been measured.
