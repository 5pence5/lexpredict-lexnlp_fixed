# Labelled contract passages

100 passages from 50 contracts of [CUAD v1](https://www.atticusprojectai.org/cuad) by The Atticus Project
(CC BY 4.0). Two passages per contract: the one with the most quotation marks and a random one. The halves
follow the shared split, so no company is in both: 40 passages in `dev`, 60 in `test`.

| File | Types | Labels |
| --- | --- | --- |
| `definitions-cuad.jsonl` | `definition`, with its `kind` and the position of its `meaning` | 531 |
| `clauses/conditions-constraints-cuad.jsonl` | `condition` with its `clause`, `constraint` with its `operator` and `limit` | 443 |

Names of private people and a fax number were replaced by invented ones of the same length, so the passages
differ from CUAD in those places only and positions still match. `sha256` is of the changed text.

**The labels were made by AI and no person has checked them.** Scores are agreement with these labels, not
accuracy. The instructions are in [`clauses/GUIDE.md`](clauses/GUIDE.md). A second pass over 20 test passages by
the same model agreed with the first at F1 0.98 for each type, which shows that the labels are consistent and
not that they are right.

Tune on `dev` only:

```bash
python scripts/score_clauses.py --show          # dev, with every mistake
python scripts/score_clauses.py --split test    # confirm a finished change, totals only
```
