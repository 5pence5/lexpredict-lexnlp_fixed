# Sources

No code, table or word list was copied. The rules below were written from these public sources, read on 2026-12-23.

## Counting rules (`compute.py`)

- New York General Construction Law s.20 (the day of the event is excluded), s.25 (performance on the next business day) and s.30 (months): https://www.nysenate.gov/legislation/laws/GCN

## Holidays (`calendars.py`)

Holidays are facts worked out by rules. The dates that the tests check, with the address of each source, are in `tests/extractors/deadlines/test_calendars.py`. The main ones:

| Calendar | Source |
|---|---|
| `US-FEDERAL` | 5 U.S.C. 6103: https://www.law.cornell.edu/uscode/text/5/6103 |
| `US-FED` | Federal Reserve: https://www.federalreserve.gov/aboutthefed/k8.htm |
| `US-NYSE` | https://www.nyse.com/markets/hours-calendars |
| `US-NY` | New York General Construction Law s.24, and https://www.dfs.ny.gov/industry-guidance/bank_holidays_2027 |
| `GB-ENG`, `GB-SCT`, `GB-NIR` | https://www.gov.uk/bank-holidays.json, The Gazette, and the Scottish Government's list of past bank holidays |
| `EU-TARGET` | European Central Bank press releases on TARGET closing days |
| `CA-ON` | Ontario Employment Standards Act, 2000 |
| `DE` | Nationwide public holidays only, not those of single states |

The calendars were compared day by day for 1995 to 2040 with the `holidays` package 0.111 (MIT, https://pypi.org/project/holidays/). It was used for checking only and is neither copied nor needed.

**Not confirmed from a primary source:** the start of Family Day in Ontario (2008), Reformation Day 2017 in Germany, the one-off UK holidays of 2011, 2022 and 2023, most one-off closures of the New York Stock Exchange, some substitute days in Northern Ireland, 27 December 2022 in Scotland, and Federal Reserve holidays before 2026.

## Wording

The patterns were tuned on the `dev` half of CUAD contracts (CC BY 4.0). See the `SOURCES.md` next to the labelled passages in `tests/extractors/deadlines/data/`.
