# Sources

The contract texts come from the Contract Understanding Atticus Dataset (CUAD) v1
by The Atticus Project, licensed CC BY 4.0:
<https://huggingface.co/datasets/theatticusproject/cuad>, file
`CUAD_v1/CUAD_v1.json`, fetched 2026-12-23. The contracts were filed publicly
with the US Securities and Exchange Commission. CUAD's labels were not used.

The CC BY 4.0 licence covers the dataset. CUAD's README adds: "We make no
representations or warranties regarding the license status of the underlying
contracts, which are publicly available and downloadable from EDGAR." So nobody
has confirmed a licence for the contract texts themselves.

| Folder | CUAD title |
| --- | --- |
| `terpene-supply` | FLOTEKINDUSTRIESINCCN_05_09_2019-EX-10.1-SUPPLY AGREEMENT |
| `storefront-hosting` | AMERICASSHOPPINGMALLINC_12_10_1999-EX-10.2-SITE DEVELOPMENT AND HOSTING AGREEMENT |
| `content-licence` | WebmdHealthCorp_20050908_S-1A_EX-10.7_1027007_EX-10.7_Content License Agreement |

Changes: people's email addresses, phone and fax numbers and signatories' names
were replaced with bracketed words. Nothing else was changed.

All three are in the `dev` part of the project's CUAD split, so showing them does
not spoil the held-out test contracts.

The facts in `facts.json` were written for this demo by Claude, an AI model, and are under this
package's MIT licence.
