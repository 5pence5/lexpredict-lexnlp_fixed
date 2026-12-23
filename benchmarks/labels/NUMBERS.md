# Labels for money, percentages, ratios and measures

`numbers-en.jsonl`, `-de`, `-es` and `-pt` hold 654 short passages from real contracts, statutes, court decisions and
tenders. Every sum of money, percentage, ratio, length, area, volume, mass and energy in them is labelled. The files
follow the label format of the scoreboard: `start` and `end` count characters of `text`, and `end` is exclusive.

**An AI made these labels**, and a second AI pass without sight of the first checked 120 passages. No person has checked
them. Scores on them are agreement with AI labels, not accuracy. The two passes agreed on everything, which more likely
means that they think alike than that the labels are perfect.

Tune on `dev`. Run `test` only when a change is finished, and do not read its passages. English contracts are split the
same way as everywhere in this project, so that no contract is on both sides.

## Rules

| Type | Value |
| --- | --- |
| `money` | ISO 4217 code and amount, with "million" applied and cents in the main currency: `USD 1500000`, `EUR 0.50` |
| `percent` | in percent: `0.25` for 25 basis points, `0.2` for 2 per mille |
| `ratio` | left and right side: `3.50:1.00`. The right side of "3.5x" and "3.5 times" is `1` |
| `distance`, `area`, `volume`, `mass`, `energy` | as measured, not converted, with a singular English unit: `10 mile`, `5000 square_foot` |

1. **Position.** The number with its currency, sign or unit, without "approximately", "at least" or "per share".
2. **Written twice.** "One Million Dollars ($1,000,000)", "fifty percent (50%)" and "ten (10) miles" are one item that
   covers both. If words and figures disagree, each is an item.
3. **Ranges.** "$5 to $10 million" is two items, 5,000,000 and 10,000,000. So are "5-10%" and "between 5 and 10 percent".
4. **Currency.** "$" and "pesos" are those of the passage's country. A number without a currency is not money.
5. **Sign.** Negative only for a minus sign or accounting brackets, `$(1,234)`.
6. **Fractions.** "one-half of one percent" is `0.5` and "4 1/4%" is `4.25`. Endless ones are rounded to 10 decimals.
7. **Ratios.** Also multiples of earnings or salary, and stock splits such as "1-for-20". Not clock times, dates, section
   ranges or "10 to 15 days".
8. **Neither right nor wrong** (`"ignore": true`): fractions of something ("two thirds of the shares"), multiples of an
   index, a minimum wage or a fine, concentrations and speeds, and anything two careful lawyers could disagree about.

## Sources

The licence and source of each passage are in its `licence` and `source` fields. Names, addresses, contact details and
account numbers of people were replaced by made-up text or masked, so passages can differ from their source.

- Contract passages are from the Contract Understanding Atticus Dataset (CUAD) v1, The Atticus Project, Inc., licensed
  under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: short passages were extracted, personal
  details were masked and number labels were added.
- Loan covenant passages are from the FormaFin dataset, derived from the loan-agreement text data of Ganglmair and
  Wardlaw, "Complexity, Standardization, and the Design of Loan Agreements" (SSRN 2952567; Zenodo record 20014336),
  licensed under CC BY 4.0. Changes: as above.
- German, Spanish and Portuguese passages are from official statutes, court decisions and public tenders of Germany,
  Austria, Switzerland, Spain, Mexico, Argentina, Colombia, Brazil and Portugal, and from acts of the European Union.
  Official texts are free of copyright in the national ones, by the statute named in each `licence` field.
