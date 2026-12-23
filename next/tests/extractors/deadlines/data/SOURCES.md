# Sources

`passages.jsonl` holds 440 passages from contracts in **CUAD v1** (Contract Understanding Atticus Dataset, The Atticus Project).

- Address: https://zenodo.org/records/4595826
- Licence: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Used: 2026-12-23
- Changes: short passages were cut from the contracts and labels were added. In 17 passages, names of people, street addresses and email addresses are replaced by `[name]`, `[street address]` and `[email]`. The rest of the text is unchanged.

The labels were written by Claude following [LABELLING.md](LABELLING.md), and **no person has checked them**. Scores against them measure agreement with AI labels, not accuracy. Two readers who worked separately agreed fully on 96% of the periods in the test half, but both were the same model, so that overstates how reliable the labels are. A third pass settled their differences.

`split` is `dev` for tuning (200 passages) and `test` for totals only (240). No contract is in both halves: the split is the one the project's scoreboard uses for CUAD.
