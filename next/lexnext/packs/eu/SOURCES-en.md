# Sources of the English data

Retrieved 2026-12-23. `data/lang/en.toml` covers EU law only. It holds no table of its own: acts, cases and short
names come from the EU tables, whose sources and terms are in `SOURCES-eu.md`. So there is no `data/laws/en.tsv`
and no build script for English.

| What | Source | Terms |
|---|---|---|
| CELEX numbers of the protocols to the Treaties (`12016E/PRO/01` to `/37`) | Cellar, https://publications.europa.eu/webapi/rdf/sparql, query for CELEX numbers that begin with `12016E/PRO` | Commission Decision 2011/833/EU, quoted in `SOURCES-eu.md` |
| Patterns, words, names of courts | Written for this pack | MIT |

Irish statutory instruments (`ieleg:si/2011/336`) and Commission cases (`ec-case:AT.40099`) are likewise built from the
citation; no list of them was copied. The link has the ELI form of https://www.irishstatutebook.ie, tried on
https://www.irishstatutebook.ie/eli/2011/si/336/made/en/html.

The ids `int:echr`, `int:echr/protocol-N`, `oj:L/2016/119`, `eudoc:com/2020/66` and `cjeu:opinion-2/13` are our own.
They are built from the citation itself, not looked up.

## Texts read while testing

Nothing from them is stored in this repository; the sentences in the tests are our own.

- EU acts and judgments from Cellar: 32016R0679, 32021D0914, 32008L0048, 32024R1689, 32022R2554, 32015L2366,
  62018CJ0311, 62012CJ0131, 62017TJ0612, 62021CJ0252, 62014CJ0413, 62018CC0311
- one judgment of the European Court of Human Rights from HUDOC (applications 58170/13, 62322/14 and 24960/15)
- data processing agreements and privacy notices published by Atlassian, Cloudflare, HubSpot, GitLab, GitHub,
  Basecamp and Common Paper
- UK and US statutes, to see that they are not taken for EU law: legislation.gov.uk, 15 U.S.C. 78j
- for the second round: 34 more EU acts, judgments and opinions from Cellar, and 12 Irish statutory instruments
