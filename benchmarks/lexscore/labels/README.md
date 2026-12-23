# Label files

**AI models made every label here. No person has checked any of them.** Report scores as agreement with AI
labels, never as accuracy. The scoreboard prints them that way.

Both sets come from [CUAD v1](https://zenodo.org/records/4595826) by The Atticus Project, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The passages and labels here are shared under the same
licence, not under this folder's MIT licence. Changes to CUAD: passages were cut out, contact details were masked and
labels were added.

Tune on `dev` and confirm on `test`. The `test` halves are not fresh: some LexNLP tools have already been scored on
them, so say so when you quote a result.

## Roles and short names of parties

`cuad-party-roles.jsonl` holds the opening passages of 276 contracts, 118 in `dev` and 158 in `test`.

- `party_role`: the label is a generic role, such as "Supplier".
- `party_alias`: any other label, such as "Acme".
- The span is the label where the opening defines it. The value is the party's full name as printed. A label that two
  parties share has one span for each.
- Left out: 67 of 710 labels, which are defined outside the passage.
- Phone and fax numbers, email addresses and the addresses of private people are replaced with `x`, so positions still
  match CUAD. Names stay, because they are the answers. If you find a private detail we missed, please open an issue.

```bash
lexscore run lexnext --python ../../.venv/bin/python --source ../../next \
  --labels labels/cuad-party-roles.jsonl --tasks cuad-party-roles-party_alias-en
```

This needs a `next/` that has the party extractor. The scoreboard skips the task without it.

## Clauses, contents, signatures and schedules

`contract-structure-positions.jsonl` holds positions in 62 passages, with no contract text except some headings.
Rebuild the full label files from CUAD's own JSON file:

```bash
python labels/build_contract_structure.py CUAD_v1.json labels/contract-structure-positions.jsonl rebuilt
lexscore run my_adapter.py --labels rebuilt/contract-structure.jsonl --tasks contract-structure-clause-en
```

This makes three files: `contract-structure` (24 passages), `contract-structure-2` (22) and `contract-contents` (16,
tables of contents). Each rebuilt text is checked against its checksum. No adapter that comes with the scoreboard finds
clauses yet, so `my_adapter.py` stands for your own.

- A clause's value is its path, such as `4 > 4.2 > (a)`. Nesting follows the meaning, not the indentation.
- `ignore` marks lists inside a sentence and places where two careful lawyers could differ.
