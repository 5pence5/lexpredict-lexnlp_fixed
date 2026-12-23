# lexscore

An accuracy scoreboard for tools that extract facts from legal text. It runs LexNLP and other tools on
public, human-labelled legal documents and reports how much each finds, how often it is wrong, and how sure
we can be of the difference.

The name is provisional. This folder is MIT-licensed and contains no LexNLP code. It runs LexNLP and every
other tool as a separate program.

## Use it

It needs Python 3.10 or later and nothing else.

```bash
cd benchmarks/lexscore
export PYTHONPATH=src

# Score this checkout. --python is an environment with LexNLP's dependencies and NLTK data.
python -m lexscore.cli run lexnlp --python ../../.venv/bin/python --source ../.. --label mine

# Print the scoreboard.
python -m lexscore.cli report

# Did my change help? Score another checkout, then compare the two.
python -m lexscore.cli run lexnlp --python ../../.venv/bin/python --source /path/to/before --label before
python -m lexscore.cli compare before mine

# What did it get wrong?
python -m lexscore.cli misses contract-dates mine
```

Add `--tasks date` or `--tasks contract-parties` to run part of it. `python -m lexscore.cli tasks` lists the
tasks. The first run downloads about 150 MB to `~/.cache/lexscore` (change it with `LEXSCORE_DATA`), and
every file is checked against a recorded SHA-256.

`compare` exits with an error when a score clearly drops, so it can guard a merge.

## The two halves

Every dataset is split into `dev` and `test`. Related documents, such as contracts from one company, stay on
the same side.

- **Tune on `dev`.** Read its mistakes as much as you like.
- **Confirm on `test`** with `--split test`. The tool prints totals and won't list its mistakes. Run it when
  a change is finished, not while you work on it.

Several LexNLP work threads read all of CUAD before this split existed. Its `test` half is therefore not
truly unseen, and results on it should say so.

## What it measures

| Task | Labels | Counts false alarms? |
| --- | --- | --- |
| `sentences-en`, `-de`, `-es`, `-pt` | MultiLegalSBD, CC BY 4.0 | Yes |
| `contract-dates` | CUAD agreement dates, CC BY 4.0 | No |
| `contract-durations` | CUAD notice periods and renewal terms | No |
| `contract-parties` | CUAD company parties, first 5,000 characters | No |
| `court-dates-en`, `-de`, `-es`, `-pt` | MAPA, EU court text, CC BY 4.0 | Yes |
| `brazil-dates`, `brazil-laws` | LeNER-Br, MIT | Yes |

CUAD labels *the* agreement date, not every date. A tool that finds other dates is not wrong, so those tasks
measure finds only.

Each report shows:

- **Exact**: both edges are right, forgiving outer spaces, quotes, brackets and punctuation.
- **Overlap**: the answer was touched. Each prediction can claim one answer only.
- **Right value**: a prediction touching the answer has the right date or length.
- **95% range**: from resampling groups of related documents. If a comparison's range includes zero, the
  scoreboard says "no clear change".

A document that crashes the tool or runs out of time counts as nothing found, and is listed under "Failed".

## Confidence

When a tool says how sure it is of each answer, the report adds how far that is from the truth. If the answers
it gives 90% are right 80% of the time, they are 10 points away. Only measured confidence counts: adapters leave
out raw scores.

## Add your own labels

Pass `--labels file.jsonl`, or a folder of them. Each line is one document:

```json
{"id": "a1", "language": "en", "split": "dev", "labelled_by": "human", "types": ["money", "date"],
 "text": "Pay $5.00 now.", "spans": [{"start": 4, "end": 9, "type": "money", "value": "USD 5.00"}]}
```

- `types` lists what was labelled exhaustively. A type with no spans means "none here", so false alarms count.
- Optional: `finds_only` lists types where only some of what is there was labelled. Those are scored on finds
  alone, because an unlabelled find may still be right.
- `start` and `end` count Unicode characters, and `end` is exclusive.
- Optional: `jurisdiction`, the country, such as `MX`. Tools that ask for it get it, because it decides what "$" means.
- Optional: `group` (related documents), `sha256` of the text, and `ignore: true` on a span that is neither
  right nor wrong.
- `labelled_by` is `human`, `ai` or `ai+human`. Scores on `ai` labels are shown as agreement, never accuracy.

| Type | Value |
| --- | --- |
| `date` | `2026-12-23` |
| `duration` | `30 day`, `2 week`, `6 month`, `1 quarter`, `2 year`, `5 business_day` |
| `money` | `USD 1500.50` |
| `percent` | `2.5` |
| `ratio` | `3:1` |
| `distance`, `area`, `volume`, `mass`, `energy` | `10 mile`, `5000 square_foot` |
| `clause` | path of numbers, `4 > 4.2 > (a)`; the span is the number and heading |
| `contents`, `signature`, `schedule` | none; the span is the whole region and is scored line by line |
| `deadline` | `30 day after`, `5 business_day before` or `2026-12-23`; scored on value, because its edges are a matter of taste |
| `party_role`, `party_alias`, `party_label` | the party's full legal name. A label is either a role or an alias |
| `obligation`, `prohibition`, `permission`, `exemption` | who is bound or free, or `none`; the span is the words that carry the force |
| `party`, `company`, `court`, `law`, `citation`, `definition` | optional |

## Label files that come with the scoreboard

`labels/` has two sets made by AI and checked by no person: roles and short names of parties, and the clause structure
of contracts. `labels/README.md` says how to use them and how they are licensed.

## Use your own scorer

Some answers don't fit in one span, such as links between facts or the parts of an obligation. Score those with
your own code, and write one line per document and part:

```json
{"document": "a1", "part": "conditions", "labelled": 4, "predicted": 5, "correct": 3, "labelled_by": "ai"}
```

`lexscore counts new.jsonl --before old.jsonl` then shows each part with its range and says whether it changed.
Add `group` when several documents are related, such as passages from one contract.

## Score a language model that runs locally

`LEXSCORE_MODEL=model.gguf lexscore run local_llm --labels mine.jsonl --timeout 900 --workers 1`, with
`llama-cpp-python` installed. Nothing leaves the machine. Expect about a minute for each page without a graphics card.

## Add a tool

Copy a file in `src/lexscore/adapters`, such as `run_nltk.py`, and pass its path to `run`. An adapter returns
start, end and value for each find.

## Rules for claims

1. Quote `test` results with their range, the tool versions and the commit.
2. Claim a win only when `compare` says "better".
3. Say when the labels came from AI, or when the documents had been seen before.
4. Publish the tasks a tool loses as well as the ones it wins.
