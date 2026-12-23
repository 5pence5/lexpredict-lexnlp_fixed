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

## How well it works

"Agreement" below means agreement with labels made by AI models, which no person has checked. It is
not accuracy.

### Commercial contracts (CUAD, our labels)

Rules were tuned on 118 contracts. The other 159 were kept back in two groups. Each group was scored
once before the rules for letters and notes were written, and once after, on this version. Only totals
guided the work, apart from two error lines printed by accident with the last totals, after which no
rule changed.

F1, this version:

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
| Contracts with every party right | 87% | 65% | 63% |

Later fixes for faults found on other contracts (roles after "as", job titles, press releases) were
checked on the tuning group only.

The first runs gave party F1 of 0.80 (A) and 0.74 (B).

References, on contracts kept back (first run; precision / coverage): "both parties" 0.73 / 0.67,
"such party" 0.66 / 0.56, pronouns 0.81 / 0.23.

### Newer SEC exhibits (letters, notes, awards, employment and loan agreements)

A public set names up to two parties for each document, using a model. 603 documents were used for
tuning. On the 201 kept back, 87% of the named parties are found, and all of them in 78% of
documents. Before the rules in `openings.py` it was 72% and 63%. Some labels are placeholders such
as "Purchasers", so 100% is not possible. Extra parties are not measured here.

### Known gaps

- Recall is much lower on unseen contracts than on the ones used for tuning.
- Contracts with long lists of parties, or parties named only in a schedule, often lose some.
- `capacity` is right about half the time unless the role word gives it.
- Only English is read. Scanned text with broken words is not repaired.

To repeat the measurements, see `tests/extractors/parties/evaluation/`.
