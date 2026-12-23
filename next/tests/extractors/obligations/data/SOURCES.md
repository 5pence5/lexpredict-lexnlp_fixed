# Sources

`contracts.jsonl` holds 460 passages from contracts in **CUAD v1** (Contract Understanding Atticus Dataset, The Atticus Project).

- Address: https://zenodo.org/records/4595826
- Licence: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Used: 2026-12-23
- Changes: short passages were cut from the contracts and labels were added. In 11 passages, bank details, phone numbers, an email address, the names of contact people and two of their addresses are replaced by `X`, `x` and `0` of the same length; those lines have `"masked": true`. The rest of the text is unchanged.

The labels (1,403 norms) were written by Claude following [LABELLING.md](LABELLING.md), and no person has checked them. Scores against them measure agreement with AI labels, not accuracy. Two readers who worked separately agreed on 99% of the norms in 40 passages, but both were the same model, so that overstates how reliable the labels are.

`split` is `dev` for tuning (300 passages) and `test` for totals only (160). No contract is in both halves.
