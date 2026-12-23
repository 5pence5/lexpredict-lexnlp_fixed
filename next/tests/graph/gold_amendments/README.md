# Gold amendment instructions

35 real contract amendments with every amendment instruction labelled by
reading, not by a parser: 246 instructions. Use it to measure an amendment parser that was written
without looking at it.

**The labels were made by an AI (Claude). No lawyer has checked them.** The first
pass read each amendment. The second looked at every remaining word of change
("amended", "deleted", "added" and so on) that no label covered. Treat a disagreement as a question, not as proof
that the parser is wrong.

## Source and licence

The contracts are in the Contract Understanding Atticus Dataset (CUAD) v1 by The
Atticus Project, <https://www.atticusprojectai.org/cuad>, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: Hendrycks, Burns,
Chen and Ball, "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review"
(2021).

They name real people and give contact details, so their text is not kept here.
`positions.json` holds the labels as positions in each text. To get the texts and the
quoted labels, download `CUAD_v1.json` and run `python restore.py CUAD_v1.json`. It
checks each text against a checksum. Git ignores what it writes.

## Files

| File | What it is |
|---|---|
| `positions.json` | One record per document, quotes given as `[start, end)` |
| `split.json` | `dev` and `holdout` file lists |
| `restore.py` | Rebuilds the `.txt` files and `labels.json` |

Each side was kept back once and then used to improve the reader, so **both are now for
development and a score here says nothing about new amendments.** Amendments of the same
agreement are on the same side. The sides were balanced on number
of instructions, kinds of operation and drafting style. `ibm_msl.txt` alone has
50 of the instructions in `dev`, so report the average per document as well as
the overall figure.

## Record format

Document: `file`, `cuad_title`, `amends` (`title`, `date`, `quote`),
`effective_date`, `unchanged_clause_quote`, `base_in_cuad`, `instructions`, and
sometimes `parts`.

- `base_in_cuad`: CUAD title of the agreement being amended, `"(same document)"`
  if it is earlier in the same file, or null.
- `parts`: only for files holding several amendments, or one that amends two
  agreements. Each part has its own `label`, `amends`, `effective_date` and
  `unchanged_clause_quote`, and each instruction names its `part`. The
  document-level fields repeat the first part.

Instruction: `op`, `target`, `position`, `term`, `old`, `new`, `quote`, and
sometimes `part` and `new_ref`.

- `new_ref`: the words pointing to new wording that is attached, not written in
  the instruction. `new` is then null.

## Labelling rules

1. **One change to one target is one instruction.** "Sections 3.1 and 3.2 are
   amended to read" is two; a range of three sections is three. They share a `quote`.
2. **Which op.**
   - A whole numbered clause, exhibit, schedule or attachment: `*_clause`. A
     sentence, paragraph, table, list or phrase inside one: `*_text`.
   - "Amended to add/include" with no place given, or "at the end":
     `append_text`. A place inside the clause: `insert_text`.
   - A clause that is itself one definition: the definition ops, with `term`.
   - "References to X are amended to read Y": `replace_text` with a null target.
     "References to X shall be interpreted as Y": `other`, because no text changes.
   - `other` also covers changes that give no wording ("amended to allow..."),
     changes of party, term extensions with no clause cited, renumbering,
     temporary changes, promises to amend later, and new terms that stand alone
     in the amendment. Stand-alone terms get one `other` per numbered or lettered
     paragraph, not one per sentence.
3. **`target`** is the label as cited, without spaces: `5.1(b)`, `1(a)(viii)`.
   Paths use ` > `, largest first: `Exhibit 14 > 3.2`. Unnumbered sections use
   their heading. For an insertion it is the new clause's own label. A target
   can be an earlier amendment: `Amendment 003 > 2`.
4. **`position`** has `after`, `before` or `in`, and only what the document says.
5. **`quote`** is the instruction up to where the new wording starts. If the new
   words sit in the middle ('replace "X" by "Y" in Article 14'), the quote
   includes them. In "previously read ... now reads" instructions the quote
   includes the old wording.
6. **`old` and `new`** leave out the surrounding quotation marks but keep clause
   numbers and headings. Page footers and redaction notices that fall inside the
   wording are kept, because the string must be literal. Redactions stay as they are.
7. **`effective_date`** is the date the amendment states ("effective", "dated as
   of", "made on"). If it says it takes effect on the last signature, it is the
   latest signature date. Otherwise null.
8. **Not labelled:** recitals, definitions used only by the amendment, precedence
   and "remains in force" clauses, counterparts, governing law, signatures, and
   explanations or transition details beside a labelled change.

## Judgement calls

- `restate_agreement` leaves `new` null; it is the rest of the document. Three
  restated agreements are included. A parser should find one instruction in
  each and nothing in the long body.
- `adma_sanofi.txt` changes Section 6.5 twice and then replaces it whole. All
  three are labelled.
- `pcquote_1.txt` has its whole instruction redacted, so it is `other`.
- `bellring_2.txt` quotes "old" wording that differs from the agreement it amends
  in four places. The label follows the amendment. An apply step needs loose
  matching, or should report the difference.
- `ibm_msl.txt`, Amendment 005 item 2, says to delete "through February 26, 1999",
  but the text it changes says February 25.

## Amendments whose agreement is also in CUAD

| Amendment | Agreement (`cuad_title`, shortened) |
|---|---|
| `federated_1`, `federated_2` | FEDERATEDGOVERNMENTINCOMESECURITIESINC ... SERVICES AGREEMENT |
| `azul_atr` | AzulSa ... Maintenance Agreement1 |
| `gridiron_nfla` | GridironBionutrientsInc ... EX-10.1 Endorsement Agreement |
| `netgear_ingram` | NETGEAR,INC ... EX-10.16-DISTRIBUTOR AGREEMENT |
| `neon_peregrine` | NEONSYSTEMSINC ... DISTRIBUTOR AGREEMENT_New |
| `cardlytics_boa` | CardlyticsInc ... Maintenance Agreement1 |
| `bioamber_cargill` | BIOAMBERINC ... DEVELOPMENT AGREEMENT (1) |
| `bellring_1`, `_2`, `_3` | BellringBrandsInc ... Manufacturing Agreement1 |
| `glu_fox_1`, `_2`, `_3` | GluMobileInc ... Content License Agreement1 |
| `cisco_scansource` | ScansourceInc ... EX-10.38 Distributor Agreement1 |
| `pcquote_1`, `pcquote_2` | PcquoteComInc ... Co-Branding Agreement1 |

Six more files hold the agreement and its amendments together:
`ambassador_ireland`, `ceres_iger`, `ibm_msl` (ten amendments in a row),
`revmed_letter`, `smith_dairycrest` and `sonos_iac`. In `ibm_msl` some of the
attachments come after the amendments.

## Left out

- `NETGEAR ... AMENDMENT #2 TO THE DISTRIBUTION AGREEMENT`: its whole text is
  the end of `netgear_ingram.txt`.
- Other amended and restated agreements, which would each add one
  `restate_agreement` and a long body: Pacira, Monsanto, Reinsurance Group of
  America, Reed's, Vertex (2014 and 2020), Ability and Moelis.
- State addenda and lease riders that are forms attached to franchise agreements:
  Goosehead, Hospitality Investors Trust, Soupman, Joint Corp and Buffalo Wild Wings.
- Agreements that end or replace an earlier one, or change a different contract
  in passing: Playa Hotels, Leju and China Real Estate Information (domain
  names), Bluefly, Wells Fargo Mortgage Backed Securities, and AGL Separate Account II.
