# Parties

One record for each party to a contract, with every later mention resolved to it.

```python
from lexnext.extractors.parties import extract_parties

result = extract_parties(text)
for party in result.parties:
    print(party.name, party.role, [a.text for a in party.aliases])
    print(party.jurisdiction_code, party.address, party.signatories)
    print(len(result.mentions_of(party.id)), "mentions")
```

Each record has the legal name, role ("Supplier"), other aliases, what the party does (`capacity`),
entity type, place of formation with its ISO 3166 code, address, registration number, former names
and signatories. Values carry their position in the text. Through the engine the kinds are `party`,
`mention.party` and `mention.reference`.

- `mentions`: names, labels and short names. A joint label ("the Parties") points to several records.
- `references`: "it", "such party", "neither party", "the Supplier's affiliates". When it is not clear
  who is meant, `party_ids` is empty.
- `capacity_source` says whether the role word gives the capacity. If it is `text` or `title`, the
  capacity was worked out, and is often wrong (see below).

## Links to public registers

`registers.link_party(party, [Gleif(), CompaniesHouse(key)])` looks a company up in the register of
legal entity identifiers or at UK Companies House. Nothing uses the network unless you call it. Only
the company's name is sent, and individuals are never looked up. A match needs the same name and
ending and other agreeing facts, listed in `reasons`. Similar names come back as candidates.

`registers.Edgar(lines)` looks companies up in the list of filers that the US Securities and Exchange
Commission publishes (`cik-lookup-data.txt`). You download the file once and it uses no network.

## Parties named only on signature pages

A loan may say "the lenders party hereto" and name them only where they sign. `signing.py` reads those
blocks and adds the companies as parties. They have `in_introduction` set to false.

## How well it works

"Agreement" below means agreement with labels made by AI models, which no person has checked. It is
not accuracy.

### Commercial contracts (CUAD, our labels)

Rules were tuned on 118 contracts. The other 159 were kept back in two groups. Each group was scored
once before the rules for letters and notes were written, and once after, on this version. Only totals
guided the work, apart from two error lines printed by accident with the last totals, after which no
rule changed.

F1. The kept-back columns were measured before signature pages were read:

| | Tuned on (118) | Kept back A (80) | Kept back B (79) |
| --- | --- | --- | --- |
| Party | 0.96 | 0.82 | 0.73 |
| Party, precision / recall | 0.97 / 0.94 | 0.87 / 0.78 | 0.86 / 0.63 |
| Alias | 0.91 | 0.82 | 0.63 |
| Role | 0.88 | 0.68 | 0.61 |
| Entity type | 0.95 | 0.88 | 0.80 |
| Place of formation | 0.96 | 0.87 | 0.81 |
| Address | 0.88 | 0.67 | 0.69 |
| Signatory | 0.85 | 0.73 | 0.66 |
| Mention | 0.93 | 0.86 | 0.79 |
| Capacity | 0.56 | 0.46 | 0.50 |
| Contracts with every party right | 88% | 65% | 63% |

The first runs gave party F1 of 0.80 (A) and 0.74 (B).

References, on contracts kept back (first run; precision / coverage): "both parties" 0.73 / 0.67,
"such party" 0.66 / 0.56, pronouns 0.81 / 0.23.

### Long and varied SEC contracts (our labels)

280 contracts of many kinds, among them loans with long lists of lenders: 160 for tuning, 120 kept
back (145 and 111 of them have parties). The kept-back group was scored once before this round of
work and once after. Two labellers agreed on 98.6% of the parties.

| | Tuned on, before | Tuned on, after | Kept back, before | Kept back, after |
| --- | --- | --- | --- | --- |
| Party F1 | 0.71 | 0.88 | 0.61 | 0.71 |
| Party recall over all parties | not kept | 0.80 | 0.49 | 0.62 |
| Party precision | not kept | 0.97 | 0.83 | 0.85 |
| Contracts with every party right | 66% | 80% | 55% | 53% |

On unseen contracts more parties are found, but the share of contracts with every party right did not
improve (one or two contracts fewer, which is within chance). The gap to the tuning group shows that
part of the gain is fitted to it.

A small open tagging model (Ettin, 32M parameters) was tried as a helper. On the tuning group it
reached a party F1 of 0.64 alone, and no way of combining it with the rules beat the rules. It is not
included.

### Forms, templates and public contracts

33 government forms, templates and other contracts from this project's linked dataset, 23 for tuning
and 10 kept back. The kept-back group was scored once with and once without the rules for forms
(`forms.py`) and public bodies. The labels also count bodies that only have duties or rights in
passing, such as an architect or a regulator, which this extractor mostly leaves out.

| | Tuned on, before | Tuned on, after | Kept back, before | Kept back, after |
| --- | --- | --- | --- | --- |
| Parties found | 27 of 83 | 38 of 83 | 7 of 35 | 10 of 35 |
| Party precision | 0.87 | 0.95 | 0.78 | 0.83 |
| Mention F1 | 0.63 | 0.83 | 0.54 | 0.69 |

This is the weakest kind of document. A form that never names a party gives a record with a role and
no name.

### Newer SEC exhibits (letters, notes, awards, employment and loan agreements)

A public set names up to two parties for each document, using a model. 603 documents were used for
tuning. On the 201 kept back, 87% of the named parties are found, and all of them in 78% of
documents. Before the rules in `openings.py` it was 72% and 63%. Some labels are placeholders such
as "Purchasers", so 100% is not possible. Extra parties are not measured here.

### Known gaps

- Recall is much lower on unseen contracts than on the ones used for tuning.
- Contracts with long lists of parties, or parties named only in a schedule, often lose some. About
  four in ten parties are missed in the long, varied set above.
- `capacity` is right about half the time unless the role word gives it.
- Only English is read. Scanned text with broken words is not repaired.

To repeat the measurements, see `tests/extractors/parties/evaluation/`.
