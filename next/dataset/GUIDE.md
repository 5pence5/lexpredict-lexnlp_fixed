# Labelling guide

Version 1.7. For anyone, person or AI, who labels a contract in this set. The aim is that two labellers working apart write the same thing, so when a rule looks arbitrary, follow it anyway.

## How to work

1. Print the contract with numbered units: `python -m next.dataset show <id>`.
2. Read all of it once before writing anything.
3. Write a draft, one JSON file, in the order of the layers below.
4. Run `python -m next.dataset check-draft <file>`. Fix every problem it reports.
5. Go through the contract again, unit by unit, looking only for what you missed.

Label what the words say. Don't use outside knowledge, don't fill in what a blank template leaves out, and don't correct the drafting. Use `"note"` on any record to say what was hard.

## Pointing at words

A span is written `unit|quote`: the number of the unit the words start in, then the words.

| Write | For |
| --- | --- |
| `12\|within thirty (30) days` | Words found once in unit 12 |
| `12#2\|the Supplier` | The second "the Supplier" in unit 12 |
| `12\|The Supplier shall >> of the Goods.` | From the first words to the next place the last words appear, even in a later unit |

Copy quotes exactly. White space, curly or straight quotes and dash types don't matter. Use `>>` for anything over about 12 words.

**Span edges.** Take the smallest span that carries the meaning. Leave out surrounding quote marks, final punctuation, and leading "the" or "and", unless a layer says otherwise. Square brackets in templates stay in if they fall inside the span.

## Layers

Every record needs an `id` that is unique in the file. Use the prefixes shown.

### clauses (`c`)

Every numbered, lettered or titled part of the body, down to the lowest printed level. Not recitals, the parties block, tables of contents or signature blocks. Schedules and annexes count.

`{"id": "c5.1b", "label": "5.1(b)", "heading": "", "parent": "c5.1", "at": "31|b) be fit"}`

- `at`: the first few words, starting at the number. The end is worked out for you.
- `label`: the full label as someone would cite it, so item (b) of 5.1 is `5.1(b)`. For a titled part with no number, use the title.
- `heading`: only if one is printed. `parent`: the clause it sits in, if any.
- A list that is run into a sentence, such as "(a) ... and (b) ...", counts if the letters or numbers are printed.
- Definitions listed without numbers are not clauses.
- Titles above numbered paragraphs ("Background", "Remedies") are clauses, and the paragraphs are their children. Numbered paragraphs count even under "Background".
- Join labels the way the document prints them: `1.A`, `5.1(b)`, `10.a`.

At the top level of the file, `"end": "88|IN WITNESS"` marks where the last clause stops and the signature block starts. Leave it out if there is none.

### parties (`p`)

Everyone who enters the contract, plus anyone else the contract gives duties or rights to by name or defined label ("Principal Investigator", "Bank").

`{"id": "p1", "name": "Trenitalia c2c Limited", "kind": "company", "role": "Operator", "aliases": ["Operator", "OPERATOR"], "at": "5|Trenitalia c2c Limited"}`

- `name`: the full name, without the description after it. In a template with a blank name, use the label, such as `University`.
- People given duties by a loose description ("affiliated parties", "Borough officials") are not parties. Give the duty to the party they belong to, and add a note.
- `kind`: `company` (any business, university or non-profit body), `public_body`, `person`, `class` (a group, such as "Authorised Examiners"), `other`.
- `role`: the contract's own label for them. Leave out if none.
- `standing`: `contracting` or `other`. See the fourth batch's rulings.
- `aliases`: every other exact form the text uses for this party and only this party, with capitals as printed. Leave out "the". Don't list "Party", "we" or "you"; if the contract is written as "you" and "we", say so in `notes` and still link duties to the right party.
- Mentions are found by matching the name and aliases, so a wrong alias makes many wrong mentions.
- `not_in`: longer phrases that contain a name but mean something else, such as `["Group Company", "Assistant Attorney General", "Client Website"]`. Uses inside them are not mentions. A possessive or plain description ("Lucent Logo") still mentions the party.

### definitions (`d`)

Every term the contract gives a meaning to, in a list or in passing: ("Fees"), "the **Term** means", 'referred to as "TCB"'.

`{"id": "d3", "term": "9|Goods", "meaning": "9|the goods described in the Purchase Order"}`

- `term`: the words only, no quote marks.
- `meaning`: for "X means Y", Y. For a label in brackets, the phrase it names. For a party label, the party's name, and also give `"party": "p1"`.
- For a label covering several parties ("the Parties"), the meaning is the whole phrase naming them, with no `party`.
- Bracketed abbreviations count: Certificate of Analysis ("COA").
- If a second sentence adds to a meaning, take only the first.
- "has the meaning given in the Rail Contract" is the meaning, taken whole.

### conditions (`x`)

Words that switch a norm on or off.

`{"id": "x4", "kind": "condition", "at": "40|If the Authority rejects any of the Goods"}`

- `condition`: if, when, where, provided that, subject to (when it is a real condition), upon. Include the opening word.
- `exception`: unless, except, save where, other than, without (as in "without written consent"), does not apply to. Include the opening word.
- Label only those attached to a norm you label, and link them from it.
- Pure timing ("within 30 days of receipt") is a deadline, not a condition. "Upon termination, X shall Y" is a condition. "On request" is a condition. "Upon signing, X shall pay" sets a date, so it is a deadline with the relation `on`.
- "Subject to clause 5" is a reference, not a condition.

### times (`t`)

Every calendar date and every length of time, anywhere in the text including the signature block. This layer must be complete.

`{"id": "t2", "kind": "duration", "value": "30", "unit": "day", "role": "deadline", "at": "44|30 days"}`

- Dates: `value` is `YYYY-MM-DD`. Leave `value` out if any part is blank or missing.
- Durations: `value` is a number, `unit` is `hour`, `day`, `business_day`, `week`, `month`, `quarter` or `year`. For a blank, leave out `value` but keep `unit`. "The third business day following" is 3 `business_day`.
- The span is the date or duration itself: `30 days`, `thirty (30) days`, `5 (five) working days`. Not "within". "Annual" and "monthly" are not durations.
- Dates inside the names of laws or cited regulations don't count. Bare years don't count.
- A blank after "Date:" is a date with no value. Take the blank line itself, or the word "Date" if nothing follows it.
- `role`: `agreement` (date it was made), `effective`, `expiry`, `term` (how long it lasts), `renewal`, `notice` (length of a notice period), `deadline`, `signature`, `period` (a measuring or guarantee period), `other`.

### deadlines (`l`)

A limit on when something in a norm must or may happen.

`{"id": "l2", "relation": "within", "times": ["t2"], "anchor": "44|receiving the Goods", "at": "44|within 30 days of receiving the Goods"}`

- `at`: the whole phrase, including "within" and the starting event.
- `relation`: `within` (counted from an event), `before`, `after`, `by` (a fixed date), `on`, `at_least_before` (notice periods), `during`, `until`.
- "At any time" is not a deadline.
- A sentence that only gives a completion date ("Construction will be completed by July 31") is a deadline on the duty it completes, not a second norm.
- `anchor`: the words for the event the clock runs from or to. Leave out if there is none.
- `times`: the dates or durations it uses. Leave out for "promptly", "immediately", "as soon as reasonably practicable", which are deadlines too.

### amounts (`a`)

Every sum of money, percentage, rate, cap, floor and price formula. This layer must be complete for money and percentages.

`{"id": "a1", "kind": "fixed", "value": "150000", "currency": "USD", "role": "price", "at": "6|$150,000"}`

- `kind`: `fixed`, `percent`, `rate` (per something, or interest), `cap`, `floor`, `formula` (worked out from other things, with no single number).
- `value`: plain digits. `2.5` for 2.5%. Leave out if blank. `currency`: three letters, for money.
- When words and figures give one sum, take the whole expression as one span: `one hundred fifty thousand dollars ($150,000)`.
- A stated minimum or maximum percentage is still `percent`, with `minimum` or `maximum` in the role. Keep `cap` and `floor` for limits on money someone pays or owes.
- `per`: what a rate is per, such as `day`, `year` or `pound`. `base`: the words for what a percentage is of. `cap`: the id of the amount that limits it.
- `measure`: where the currency or scale is stated, if not in the sum itself. See the fifth batch's rulings.
- `role`: a word or two in lower case, such as `price`, `deposit`, `liability cap`, `interest`, `damages`.
- Quantities of goods are not amounts.

### norms (`n`)

What someone must, must not or may do. The heart of the set.

`{"id": "n7", "type": "obligation", "trigger": "40|shall", "action": "40|pay the Supplier's invoice", "bearers": ["p1"], "counterparties": ["p2"], "conditions": ["x4"], "deadlines": ["l2"], "amounts": ["a1"]}`

**Types**

- `obligation`: shall, must, "is required", will (when it is a promise), agrees to, undertakes to, is responsible for, is required to.
- `prohibition`: shall not, may not, must not, agrees not to, agrees to refrain from, "neither party shall". "Shall ensure that X does not" is an obligation.
- `right`: may, is entitled to, has the right to, reserves the right. A grant of a licence is a right of the person who receives it.
- `exemption`: is not required to, is under no obligation to, is not liable for.

**What counts as one norm**

- One norm for each separate duty on the same party. "The Supplier shall deliver the Goods and issue an invoice" is two.
- Several verbs for one act ("repair or replace", "indemnify and hold harmless") are one. So are "waived, amended or assigned" and "in writing and delivered by hand".
- A list introduced by one "shall" gives one norm for each printed item, if each item is a separate act. Each repeats the shared trigger. If the items only describe one act or thing, it is one norm.
- Standards for the goods or work ("the Goods shall be free from defects") are obligations of whoever supplies them.
- An agreed place for disputes ("shall be litigated in Colorado") is an obligation on both parties, though governing law is not a norm.
- Restating what a law already requires is not a norm.
- One duty on both parties is one norm with two bearers. "Either party may" is one right with both as bearers and both as counterparties.

**Not norms:** definitions, recitals, background facts, representations and warranties of fact, who owns what, governing law, entire agreement, counterparts, severability, how to read the contract, and "this Agreement shall terminate" or "title shall pass", where nobody has to act. Past acts ("the City has installed") aren't norms either.

**Fields**

- `trigger`: the words that make it a duty or right: `shall`, `agrees to`, `may`, `is entitled to`. For a prohibition include the "not".
- `action`: the verb and its objects, after the trigger. Leave out conditions, exceptions and deadlines where they sit at either end. If one sits in the middle, keep the span whole.
- `bearers`: who must act, or who holds the right. Work it out from passives ("payment shall be made" is the payer) only if the contract makes it plain. Otherwise leave it empty and add a note.
- If a duty is performed to one body but owed to another ("the Borough will report to the Department"), the counterparty is the body named in the duty.
- An amount belongs to a norm even if it is stated in another clause.
- `counterparties`: who the duty is owed to or the right is held against. For a two-party contract this is normally the other party. Leave empty for a stranger to the contract.
- `conditions`, `deadlines`, `amounts`: ids of what applies to this norm. A record can be shared by several norms.

### references (`r`)

Every mention of another clause or part, and of the contract's own schedules.

`{"id": "r1", "relation": "subject_to", "targets": ["c5.4"], "at": "42|clause 5.4"}`

- `at`: the reference words only: `clause 5.4`, `Conditions 3 and 4`, `the Schedule`.
- `targets`: clause ids. "This clause" points at the clause it is in. Leave out if it can't be found, or if the document it points at is another one, and in that case add `"external": true`. Laws and regulations are not references.
- `relation`: `subject_to`, `notwithstanding` (also "without prejudice to"), `breach_of` ("in breach of clause 4"), or `refers_to` for the rest.

### consequences (`q`)

What follows if a duty isn't met. This is what lets someone ask "what happens if they don't?"

`{"id": "q1", "scope": "duty", "duty": "n7", "norm": "n12", "at": "41|If the Supplier fails to deliver"}`

- `at`: the words that describe the failure.
- `norm`: what follows: a right to terminate, a duty to pay, repair or refund. It must be a norm you labelled.
- `scope`: `duty` when one duty is meant (give `duty`), `clause` when a whole clause is (give `clause`), `agreement` for "any breach of this Agreement".
- An indemnity for breach is a consequence. A chance to put the failure right is a right, not a consequence.
- One record for each pair. If failing a duty lets the other side do two things, write two.

## Rulings

Settled after the first full round, when labellers read a rule two ways. They win over anything above.

**Which statements are norms**

| Wording | Ruling |
| --- | --- |
| "shall not be liable for", "liability shall not exceed £X", "will not be in breach if", "nothing requires X to" | `exemption` for the protected party. Link the sum if there is one |
| "has no authority to", "neither party may" | `prohibition` |
| "may not be varied unless in writing" | `prohibition` on both parties, with the exception |
| "no variation is effective unless", "waiver of one breach is not waiver of another" | Not a norm |
| "shall comply with all applicable laws", or with a named Act | `obligation`. Only a plain statement of what the law says is left out |
| "warrants that the work will not infringe" (a promise about the future) | `obligation` or `prohibition`. A statement of present fact is left out |
| "waives any claim", "gives no warranty", "risk passes to" | Not a norm |
| "courts have exclusive jurisdiction" | `obligation` on both, action from "exclusive jurisdiction". Non-exclusive is not a norm |
| "renews unless either party gives 60 days' notice", "until terminated by notice" | A `right` with no trigger. The action is the notice |
| "should" in the contract's own text | `obligation` |
| "may only X with consent" | `right`, with "only with consent" as a condition |
| "will charge", "will invoice" by the one being paid | `right`, unless an invoice is required |
| Things that happen by themselves: rights lost, a term extended, a price adjusted | Not a norm, so not a consequence either |
| "to be agreed", "by mutual agreement" | Not a norm |
| Old wording quoted by an amendment ("previously read") | No norms or definitions. Dates and references still count |
| Duties in a notice or annex the party must act on | Norms, even if they repeat the body |
| Redacted items under "shall" | One norm each |

**How many**

- "Comply, and make its staff comply" is one norm. So is a list of insurance policies to hold.
- A general duty followed by "including" and a list is one norm, unless the list items are acts with their own timing or actor.
- A second sentence that adds something besides a date is a second norm.
- Template alternatives: label every alternative duty. Leave `value` out if several numbers are offered.
- When a failure covers two or three named duties, write one consequence for each. For more, use the clause.

**Times and amounts**

- "March 2020" is a date with no value. Seasons are not dates. Dates in page footers count, with the role `other`. Lengths inside product names don't.
- A length in a unit that isn't listed ("26 Reporting Periods") has no value and no unit.
- A time limit inside a condition ("not remedied within 30 days") is a deadline on the norm that follows.
- "With immediate effect" is a deadline.
- "Reasonable expenses" is not an amount. A redacted price table is one amount with no value.
- "Per year" is inside the span if it comes straight after the number.

**Everything else**

- A `meaning` keeps its leading "the" or "a".
- If "not" is printed away from "shall", the trigger is `shall` alone.
- A named unit inside a party is its own party only if the contract gives it duties by name.
- "J Smith, director of Acme (the Company)" is the business. A label that is plainly a slip for another ("Licensee" for "Assignee") is an alias, with a note.
- Two template parties with no labels are named `First party` and `Second party`.
- "This clause" inside 7.4 means the top-level clause 7. "This paragraph" means the item it is in.
- Mentions of the whole agreement, or of another agreement without a clause number, are not references. "As described above" isn't either.
- A bare "AGREEMENT" or "Signatories" title is not a clause. Where a template prints the same number twice, add `(alternative)` to the second label.

## Rulings from the second batch

Leases, loans, employment terms and forms raised these. They add to the rulings above and change none of them.

| Wording | Ruling |
| --- | --- |
| "leases to", "lets to" | A `right` of the tenant, like a licence |
| "hereby assigns", "charges", "grants a security interest in" | Not a norm. The transfer happens by itself |
| "agrees to waive", "will waive" | `obligation`. A plain "waives" is still not a norm |
| "is not entitled to a refund", "shall not be allowed a fee" | `exemption` for the party who would have had to give it. "Not entitled to object" or "to claim" is a `prohibition` |
| "Your leave allowance is 25 days" | `right` with no trigger |
| "Please keep your password safe" in the terms | `obligation`. Invitations ("please ask if unsure") and "please sign and return" are not |
| "Late payments shall accrue interest", "shall pay $X for each day late" | `obligation` of the late payer, with the rate linked. A sum taken off the price automatically is not a norm |
| "Nothing limits X's right to" | Not a norm, unless it is the only place that gives the right |
| "Shall not be unreasonably withheld" | `prohibition` on the one who approves |
| "may result in suspension", "is grounds for eviction" | `right` of the party who could act |
| "The parties will agree X" | Not a norm, like "to be agreed" |
| An act the text says is assigned to a form-filler ("enter the name here") | Not a norm |

- A list of what a plan, policy or report must contain is one norm.
- Different acts under one "shall not" ("assign, sublet, or take lodgers") are one norm each only if they are separately printed items or have different objects.
- Several grounds for one right are separate conditions on one norm. A `note` says "any of these" when the text does.
- Events of default that are not duties, such as insolvency, are conditions on the lender's right, not consequences.
- New wording that an amendment puts in is labelled in full, as children of the amending clause. Old wording follows the ruling above.
- A person who is named but has no duty or right in this contract, such as the borrower in some guarantees, is not a party.
- An agency that a party acts through is its own party only if it is given duties or rights by name.
- When a cross-reference is plainly misprinted, link the printed number and add a note. An exhibit that isn't attached is a reference with no target.
- If the text has lost a word that flips the meaning, label it as printed and add a note.
- Guidance, footnotes and drafting notes carry no norms. Their dates, amounts and references still count.
- A blank for a sum or rate is an amount with no value. Multipliers ("1.5 times") are not amounts. How often something happens ("five days a week") is not a time.
- "Fifth anniversary" is 5 `year`. A date with no year ("1 April") has no value.
- "X includes Y" is a definition only if nothing else defines X.
- Where two printed columns run together, a span may take in words from the other column. Add a note.
- Where numbering starts again in each article, labels carry the article: `III.4(a)`.

## Rulings for the third batch

Plain-English terms, old agreements, letters, long lists of parties and payment tables. The threads that use the set asked for the first four.

| Wording | Ruling |
| --- | --- |
| "you will need to", "you will be expected to", "you are required to" | `obligation`. "You may need to" is not a norm |
| "you must" in guidance inside the terms ("You must read this first") | `obligation` only if it lasts once the contract is made |
| "Interest is payable at", "a fee is due" with nobody named | `obligation` of the one the contract shows to be the payer. Leave `bearers` out, with a note, if it can't be told |
| "costs will not be recoverable", "is not eligible for grant" | `exemption` of the payer |
| "liability is limited to £X" with nobody named | `exemption` of every party it protects, with the sum linked |
| "It is agreed that X will", or present tense in a list of what each body does ("NHS England commissions") | `obligation` if the document sets it out as that party's part of the deal. A plain account of how things are is not |
| "will work together to", "will endeavour to" | `obligation` of each named party |

- **Lists inside lists.** "The Supplier shall: (a) ensure that: (i) … (ii) …" gives one norm for each lowest item that is a separate act. Every one repeats the outermost trigger, and its action is the lowest item's own words. Bullets and unmarked lines work the same way.
- **Not binding.** Label a memorandum that says it is not legally binding in the same way. Say so once in the file's top-level `notes`.
- **Letters.** In an exchange of letters the parties are the bodies agreeing, not the people who sign. Each numbered letter is a clause, titled as printed.
- **Long party lists.** Every named party is its own record, even when a list has forty, unless they are only members of a class that acts together ("the Participating Organisations" in an annex of ninety). Then the class is one party of kind `class`, with a note.
- **Parties named only at the signature.** Take `at` from the signature block.
- **Payment tables.** Every sum and date in a table counts. If the table says who pays what, one norm covers the whole table, linked to its amounts and deadlines.
- **References.** `external: true` means it points at another document. No target and no `external` means a part of this contract that isn't attached. Always choose one of the three.
- **Old numbering.** "ARTICLE 1." is `Article 1`. Words for numbers ("One thousand nine hundred and seventy") are dates with values.

**Settled after the third batch's two passes**

| Wording | Ruling |
| --- | --- |
| "shall have no further obligations" after the end | `exemption` of each party named |
| "Waivers must be in writing", "any modification requires written agreement", "may be ended by mutual consent" | Not a norm |
| "agrees to be bound by" | `obligation` |
| "consents to the release", "consents to jurisdiction" | Not a norm |
| "releases and discharges" | Not a norm, like "waives" |
| "No payment will be made until Z" | `exemption` of the payer, with Z as the condition. "Will only be paid when Z" is an `obligation` with Z as the condition |
| "We will not pay for X", "will not grant" | `exemption`. If it bans an act that isn't a payment or a grant, `prohibition` |
| "expects X to" from the one with the power, in a binding letter | `obligation` of X |
| "is the sole responsibility of", "will be responsible for deciding" | `obligation`. "At its absolute discretion" alone is a `right` |
| "has authority to" | `right` |
| "Nothing prevents X from" or "obliges X to" | As the second batch: only if nothing else gives it. "Prevent" is a `right`, "oblige" an `exemption` |
| "limited to 20,000 a year", "not more than two" | `obligation` |
| "will have 10 days to" | `right` with a deadline |
| Aims with no duty word ("Improve health outcomes") | `obligation` with no trigger, if listed as what a named party will do. A shared aim with no doer is not a norm |
| A model form that only explains what housing law says | Not a norm. The same words used as the agreement's own terms are |
| "A must sign", "please countersign and return" | Not a norm |
| "Y acknowledges X's right to" | A `right` of X, only if nothing else gives it |

- **Groups.** A label for several named parties ("the Defendants", "White Hat Parties", "Recognised Professional Bodies") is not a party of its own. Link each named member, and define the label. If the members are never named one by one, the label is one `class` party.
- **Staff, panels and boards** inside a party are the party, with a note.
- **A duty on people who aren't parties and aren't given it by a defined label** keeps `bearers` empty, with a note. In a software specification, what "the app shall" do is the developer's duty.
- **Software specifications.** One norm for each feature with "will", "shall" or "must".
- **Passives.** The action is the words after the trigger. If the thing comes first ("payment shall be made"), it stays outside and a note isn't needed.
- **Paid in instalments.** "Entitled to $X, to be paid in instalments" is one obligation of the payer with the amount and the deadlines.
- **A payment said twice**, once for how much and once for when, is one norm with both linked, unless the two come from different clauses.
- **"Upon receipt", "on demand".** A condition, unless the act is timed from it ("within 5 days of receipt", "immediately on demand").
- **"Next business day"** is a deadline with no time. "24 hour" in a name is not a time. "At least every six months" is a deadline with a 6 `month` time. A month with no year has no value.
- **A year shared by a list** ("March 31, June 30 and December 31, 2023") gives every date its value.
- **A multiple as a limit** ("at most 40 times the hourly rate") is a `cap` with no value.
- **An opening condition over a whole section** links to the norms at the first level below it only.
- **The date of another agreement** has the role `other`.
- **Codes and standards with paragraph numbers** (the Rent Standard) are laws, not references. An annex of another document is `external`.

## Rulings for the fourth batch

Tiers, worked calculations, caps, schedules with their own numbers, and amendments. The threads that use the set asked for these.

- **Tiers.** Each band's rate is one amount, a `percent` or `rate`, with a `note` that starts "whole:" if the rate applies to everything once the band is reached, "slice:" if it applies only to the part inside the band, or "unclear:" if the text doesn't say. The sums that mark the edges of the bands are amounts too, `fixed`, with the role `threshold`. A threshold counted in goods, visits or months is not an amount. One norm covers the whole scale and links every rate and threshold in it.
- **Worked calculations.** The rule for working out a sum is one `formula`. Take the span that states it, from the first operand to the last, even over several sentences in one unit. If it runs over several units, take the sentence that says how the result is reached and add a note that names the rest. Every sum and percentage inside it is also its own amount. Link the formula and its parts to the norm that makes someone pay the result.
- **Worked examples.** Sums in an example, illustration or sample table are amounts with the role `example`. They link to no norm. An example carries no norms.
- **Ratchets.** "Shall increase by 3% each year" is a `percent` with the role `increase`. It links to the norm that pays the sum it changes. It is not a norm of its own, unless someone has to act to make the change ("the Agent shall reduce the fee by 5%"). "Fees will be adjusted" with nobody named is not a norm.
- **Caps with exceptions.** The cap is a `cap` with its value, or a `formula` with the role `liability cap` if it is worked out ("the fees paid in the last 12 months"). The exemption links to it, and each exception ("except for fraud") is a condition on that exemption.
- **Roles for amounts.** Use one of these when it fits, before making up another: `price`, `fee`, `rent`, `royalty`, `commission`, `deposit`, `milestone`, `minimum commitment`, `tax`, `liability cap`, `audit threshold`, `threshold`, `increase`, `discount`, `service credit`, `damages`, `interest`, `insurance`, `expenses`, `loan`, `grant`, `penalty`, `share`, `example`.
- **Schedules with their own numbers.** Label the clause as printed and let `parent` carry the schedule and part. When the same number turns up twice, put the path in front: `Schedule 1.Part 2.3`. A reference such as "paragraph 3 of Part 2 of Schedule 1" is one reference, with the whole expression as its span and the lowest clause named as its target.
- **Letters after a dot.** "4.1.a" is the label `4.1.a`, a child of `4.1`. Keep the printed form. Don't change it to `4.1(a)`.
- **Amendments.** A reference to a clause of the agreement being changed ("Section 3.2 of the Agreement") is `external`, even if the amendment prints that clause again. When new wording refers to other clauses, target them only if they are printed here. "Section 5 is deleted", "is replaced" and "is renumbered" are not norms. The new number is the label.
- **Definitions elsewhere.** "Terms have the meaning given in the Agreement" is not a definition. "'X' has the meaning given in clause 4 of the Lease" is one, and its reference is `external`.
- **Definitions in tables.** The term's cell is the term, and the cell beside or below it is the meaning.
- **Roles only.** In a form that never names its parties ("the Concessioner", "you", "we"), the role is the party's name.
- **Missing text.** `[***]`, `[*]` and `[XXXXX]` in place of a sum or rate is an amount with no value. A missing time is a time with no value.

**Settled after the fourth batch's two passes**

| Wording | Ruling |
| --- | --- |
| "may be amended only in writing", "only by mutual agreement" | Not a norm |
| "The price shall be as in Exhibit D" with no payer named | `obligation` of the payer if nothing else orders the payment. Otherwise not a norm |
| "X is entitled to a fee", "a termination payment" | `obligation` of the payer if the contract shows who pays. Otherwise a `right` of X |
| "may terminate along with a termination payment" | A right to end, and a separate `obligation` to pay |
| "shall be billed to the Company" | `obligation` of the Company to pay |
| "shall be credited against royalties", "shall be offset", "shall be deemed" | Not a norm |
| "shall be calculated as follows", "will be compared with" | Not a norm. The amounts still count |
| "X may only use Y" | `prohibition` with the "may only" as trigger |
| "at its sole discretion, shall file" | `right` |
| "disclaims all liability", "is the exclusive remedy" | `exemption` of the party it protects |
| "liability shall be limited to: (a) … (d) …" | One exemption, with every sum linked |
| "shall be X's exclusive partner" | `obligation` of the partner, unless the text says who may not deal with others. Then a `prohibition` on that one |
| "at a mutually agreed time", "shall agree A%" | Not a norm. If the act itself is promised ("will display the banner as agreed"), it is an `obligation` |
| "will be negotiated separately" | Not a norm |
| "Renewal processing: 7 days" in a list of standards someone must meet | `obligation` with no trigger and a deadline |
| "Arbitration shall be final and binding" | Not a norm. The seat, the language and the size of the panel are obligations on both parties |
| "The execution will not violate any agreement" | Not a norm |
| Promises in the introduction ("Chase will pay Affiliate a fee") | A norm only if no clause repeats it |
| "cannot be claimed" after a missed date | `exemption` of the payer, and a consequence if missing the date breaks a duty |
| "as the Minister may require" inside a duty | Part of the duty, not a right |
| "agrees to all its terms" | `obligation` |
| A form's instructions on how to apply | Not a norm |
| "[***] shall [***]" with the act missing | Not a norm |

- **Standing.** Every party gets `standing`: `contracting` if it makes the contract (named as a party, signs it, or is the "you" or "we" of the terms), and `other` if it only has duties or rights in passing, such as an auditor, an escrow bank, a regulator or a committee. A company brought in by a later clause that says it is bound is `contracting`.
- **Recitals.** Never clauses, even when lettered or under a title. "Background" is a clause only when its paragraphs are numbered as part of the body.
- **Side-titles.** A title over one numbered clause is that clause's `heading`. A title over several is their parent.
- **"This Schedule"** when the whole text is the schedule is not a reference. "This Section" is read like "this clause": the top-level clause it is in.
- **Repeated numbers.** If a contract prints the same number twice by mistake, or a second (i) to (iii) in one clause, add " (alternative)" to the later one. In a schedule or exhibit, put the path in front only when the number clashes.
- **Inserted wording** keeps the label as printed, with the amending clause as parent. "This clause" inside it is `external`.
- **Terms defined twice.** "Has the meaning set out in Section 2.3" and the definition in 2.3 are two records.
- **Time limits.** "Continues for five days" is `after`. "Following completion" is a condition. A limit inside a condition ("notifies within one day") is a deadline on the norm that the condition is linked to, as in the first rulings. If there is no such norm, it stays unlinked. "The next Quarter" has no value.
- **Lengths.** "40 hours per week" is a frequency, not a time. "30-second commercial" and "12 Month Period" as a name are not times. "Q3 2019" is a date with no value.
- **Insurance minimums** are `floor` with the role `insurance`.
- **Permitted cases.** "May disclose (i) … (vii)" is one right with a condition for each printed case.
- **Payments in two clauses.** One that orders and one that only times it are one norm, with the deadline linked.
- **Indemnity grounds** listed as items ("(a) any breach") are part of the action.
- **Arbitrators, boards and heads of agencies.** An arbitrator is not a party: leave `bearers` empty, with a note. A board or head is the body it belongs to.
- **"We" and "you" forms.** The name is the role as printed, and "us", "our" and "your" are not aliases.
- **Shortened names in drafting notes** are not definitions.
- **Duty words in a definition** make a norm only if someone has to act ("provided that X gives notice").

## Rulings for the fifth batch

Short public contracts, forms and terms. The threads that use the set asked for the first four points.

- **Condition or part of the action.** Ask: take the words away, is the same act still owed or allowed, only now in every case? Then they are a condition. If what is left is a different or unfinished act, they belong to the action.
  - Conditions: "if the goods are damaged", "where practicable", "subject to the Minister's approval", "unless agreed in writing", "when requested".
  - Part of the action: the purpose ("in order to", "for the purposes of"), the manner ("in accordance with", "in writing", "at its own cost", "using reasonable care", "by post"), the thing itself ("information that is confidential", "any goods which are defective", "such fee as is due"), and the place.
  - A relative clause ("a Tenant who gives notice must") that picks out who acts is a condition only if it states an event ("who gives notice"). If it only describes ("who is a company") it is not.
- **Rights written as nouns.** "Power for the Landlord to enter", "reserving the right to", "together with a right of way over", "with full liberty to", "excepting and reserving the minerals" are each a `right`. The trigger is the noun and what governs it ("power for", "right of way"). The action is what may be done.
- **Duties with no duty word.** "Customer is to pay", "is billable", "is payable by", "the borrower to insure", "agree to", "it is a condition that you" are obligations. The trigger is the words that carry the force ("is to", "is billable"). "Is grounds for termination" is a `right` of the other party.
- **Where the currency and scale come from.** When a sum's currency or scale isn't in its own words ("25.481" under a heading "£m"), add `measure`: the span that gives it. Each number in the table points to the same span. `value` is the full sum after the scale, so `25481000`. Numbers in tables that count something else (weights, days, points, item numbers) aren't amounts. Percentages are.
- **"Where X means" lists.** The formula's span is the line with the equals sign. Each symbol explained below it is a definition.
- **Instalments with a stated total.** Each is an amount with the role `instalment`. The total has its own role. If they don't add up, label what is printed and add a note.
- **Forms.** A blank with a label ("Name of borrower: ____") names the role, not a new party. Tick-boxes give a norm only if the text beside them would be one. Instructions for filling in the form, privacy notices, and burden statements carry no norms.
- **Bonds and promissory notes.** "Are held and firmly bound" and "promises to pay" are obligations. "The condition of this obligation is that, if X, it is void" is a condition on that obligation. "Waives presentment" is not a norm.
- **Treaties and memoranda between states.** The governments are the parties. Ministries named only as the ones to carry it out are `other` if they get duties, otherwise not parties.
- **Terms that go into contracts.** The parties are the roles the clause uses ("the Contractor", "the Contracting Officer" for the Government). The officer is the Government, with a note.
- **An acknowledgment letter** ("We acknowledge and agree that") binds the one who signs it, or both if it is countersigned.

**Settled after the fifth batch's two passes**

| Wording | Ruling |
| --- | --- |
| "X may be required to keep records" | `right` of the one who can require it |
| "You may be liable for X", "claims may be made for" | `right` of the claimant |
| "Y will receive £X from Z" | `obligation` of Z, trigger "will" |
| "will consider issuing" | `obligation` to consider |
| "shall become immediately due and payable" | `obligation` of the debtor, with the breach as the condition |
| "It is anticipated that activities will include" | Not a norm |
| "This will be achieved through:" and a list; "intend to work together to:" and a list | `obligation` of each named party for each item. If nobody is named, not norms |
| "This support includes providing" | One `obligation` for each numbered paragraph. In running text it is part of the duty before it |
| "Entitlement is waived unless", "the guarantee shall cease to apply" | Not a norm. It happens by itself. "Shall not apply to" someone or something is an `exemption` of the payer |
| "Limited to" and a list or sum, for what may be claimed or adjusted | `exemption` of the payer |
| "gives its consent to X to establish" in a treaty | `right` of X |
| "shall retain authority to" | `right`. "Shall not affect the authority of" is not a norm |
| "Cooperate by not draining, not filling and not burning" | One `prohibition` for each act |
| "Applications shall be dealt with in" with no doer | `obligation` with empty `bearers`, unless the text shows who |
| Promises in "whereas" paragraphs | A norm only if no later part repeats them |
| "Claims will be handled under the Act", "the wage determination will apply" | Not a norm |
| "shall be held to be in default if" | A definition |
| Paragraphs marked "NOTE" or "Example" | No norms, unless the note promises an act |

- **Failures.** "If you fail to comply, X may" is a condition on X's norm and also a consequence. If the contract never states the duty, the scope is `agreement`.
- **Frequencies.** "Quarterly" and "monthly" for a duty are deadlines with no time. "Eight hours a day" and "a 39-hour week" are neither.
- **"First day of the second month following"** is a deadline with a 2 `month` time.
- **Dates in names of treaties and agreements** ("Treaty of Canterbury of 12 February 1986") don't count, like dates in names of laws.
- **Agencies.** An agency that signs for its government is one party with it, named as printed first, with the other as an alias, unless each is given its own duties. Then they are two.
- **Rows in a payment table.** Bodies named only there are one `class` party.
- **A company named with only duties under a law** is not a party. Someone who only signs, such as a spouse, is `contracting`.
- **Numbers.** Percentages of weight or strength, and formulas for quantities, are not amounts. A printed "$0.00" has the value 0. "(A+B+C)" over a column of sums is a formula. The edges of price bands count as `threshold` even with no norm.
- **Fees in a table headed "per annum"** are `rate`, per `year`.
- **Boxes in forms** are not clauses. A numbered box with terms printed in it is. Privacy notices after the signature are not clauses.
- **A title over the whole text** is not a clause.
- **Recitals numbered in one run with the body** are clauses.
- **Two runs of numbers** in one document: only the second run gets the path in front.
- **One payment stated in two paragraphs** is one norm.
- **References to unnumbered paragraphs** ("the fourth paragraph hereof") have no target, and a note.
- **An exception in its own clause** ("this does not apply to wilful misconduct") is one exception, linked to every norm it cuts back.
- **Counterparties.** Give one whenever the other side is plain, even if the sentence doesn't name it.

**Where two rulings meet**

- "May not X until Y" is an `until` deadline, with Y as the anchor.
- "On reasonable notice" is a deadline with no time when it counts down to an ending, and a condition when it goes before a visit or an inspection.
- "Subject to the conditions below" is a condition. "Subject to clause 5" is only a reference.
- The date in "the Agreement dated 5 May 1998" counts, with the role `other`. The date in the name of a treaty doesn't.
- A payment ordered in one clause and timed in another is one norm in batches 4 and 5. Batches 1 to 3 keep two.
- A schedule or exhibit whose numbers start again gets its path in front of every number (batch 5). In batch 4 only the numbers that clash have it.
- "Shall not apply to" one kind of payment or person is an exemption. "This section does not apply to wilful misconduct", said of several norms, is an exception linked to each.
- Footnotes and notes that only explain carry no norms. One that promises an act ("DOC will consider requests") does.

## Rulings for the sixth batch

Short contracts from seven countries and the EU. Amounts matter most here, so read each one twice.

- **Amounts, digit by digit.** Copy the figure from the text, not from memory. Then check four things: `value` has every digit and no extra one, `currency` is the country's own, `kind` fits, and the duty or right it belongs to links to it. "Per annum", "per night" and "per person" make it a `rate` with that `per`.
- **Currency.** A bare "$" is the contract's own country's dollar (`AUD`, `NZD`, `CAD`, `USD`). If another place says which currency it is, that place is the `measure`. "Francs" and other old money take the code of the time where one exists, otherwise leave `currency` out, make the `kind` `formula`, and add a note.
- **Old sterling.** "£4 10s. 6d." has the value 4.525. 1s. is 0.05 and 1d. is 1/240, to at most six decimals.
- **Sliding scales.** Every band has two kinds of amount: its rate, with the note "whole:", "slice:" or "unclear:", and its edges, with the role `threshold`. A number that is only an edge in tonnes, nights or days is not an amount.
- **Commission.** The percentage has the role `commission` and a `base`: what it is a percentage of ("the sale price", "Net Revenue").
- **Cancellation charges.** "50% of the fee is kept if you cancel within 14 days" is a `right` of the one who keeps it, with "cancel within 14 days" as the condition. "You will get a 50% refund" is an `obligation` of the one who refunds it.
- **"Plus GST" and "including VAT"** are not amounts. A stated tax rate is, with the role `tax`.
- **Ministers and the Crown.** "The Honourable X, Premier, acting for and on behalf of the State" is one party, the State. The name is the State's as printed, and the minister's title is in the note. The person's name is not an alias.
- **Several companies defined together** ("the Joint Venturers") are one party each. The group word is an alias of none of them. It is a definition, and a duty of the group has them all as `bearers`.
- **Variation agreements that put new clauses into another agreement.** The new wording is labelled in full. The bearers are the parties as this agreement names them.
- **Terms on a web page.** A heading with no number is a clause, with the heading as its `label`. "You" and "we" are the parties, named as the page names them ("the hirer", "Cadw").
- **Settlements and undertakings to a regulator.** Admissions, findings and history are not norms. "Agrees not to bring proceedings" is a `prohibition` on the regulator. A sum already paid is an amount, with a note.
- **Exchange of letters.** Terms quoted a second time in the reply are not labelled again. The reply's own sentence of agreement is not a norm.

**Settled after the sixth batch's two passes**

| Wording | Ruling |
| --- | --- |
| "There will be a 20% charge", "will be charged", "fees will apply" | `obligation` of the one who pays, unless the sentence names the charger as the one who may charge |
| "Is forfeited", "you will forfeit 50%", "will be retained" | `right` of the one who keeps it |
| Cancellation bands | One norm for each band, with the band as its condition and its percentage as its amount |
| "X is subject to Club's approval" | `right` of the Club to approve. "X shall be determined by Club" is a `right` too |
| "Sponsor shall receive ten tickets", "entitles the Sponsor to:" | `obligation` of the giver if known, with the trigger as printed. "Is entitled to" is a `right` of the one who receives |
| "Shall have no claim against X", "X is not responsible for", "there is no guaranteed access" | `exemption` of X |
| "No X may be sold" | `prohibition`. The trigger is "may", and the note says "no" |
| "You need our consent to X" | `right` to do X, with the consent as its condition |
| "Can only be obtained through X" | `prohibition` |
| "Agrees to be contacted", "consents to being filmed" | `right` of the other side |
| "The indemnity will not apply to" a kind of claim | `exemption` of the one who gives the indemnity |
| "May be amended by mutual consent", "may agree to" | Not a norm |
| "Will result in forfeiture" | Not a norm. It happens by itself |
| "X will not support the following projects" | `exemption` of X |
| "The licence fee shall amount to €2,000", with no payer named | `obligation` of the payer if the contract shows who it is, otherwise with empty `bearers` |
| Shares or money listed as consideration with no verb | `obligation` of the giver, with no trigger |
| Work lists with no duty word | One `obligation` for each printed item, if the list stands under a heading or line that says who does the work |
| "Including" and a list inside a sentence | One norm, unless an item has its own duty word |
| "Shall ensure that contracts contain" and a list | One norm |

- **Fractions.** "One-half of the Annual Fee" is a `percent` with the value 50 and a `base`. A fraction that doesn't divide evenly keeps six decimals. "Half the rate or $5, whichever is lower" is one `formula`. Fractions of votes are percentages too.
- **Ranges.** "7-10%" is two amounts, the lower with `minimum` in its role and the upper with `maximum`. If one of them can't be pointed at alone, it is one amount with no value and a note.
- **"Up to $10 per booking"** is a `cap` with a `per`. "At least $2.50 per box" is a `floor` with a `per`. "Insurance of up to $10,000,000" that a party must hold is a `floor`. "No less than" and "no more than" goods worth a sum are `floor` and `cap`.
- **Words and figures that disagree.** The words win if the other evidence supports them or there is none. Say so in a note.
- **European numbers.** "3.000 €" is 3000 where nothing suggests three decimals.
- **A percentage limit on a penalty** is a `percent` with the role `maximum penalty`.
- **Instalment tables.** The principal and the total due each date have the role `instalment`, with "principal" or "total" in the note. The interest has the role `interest`.
- **Prices given "for example"** by the one who charges them have the role `fee`. `example` is for worked calculations.
- **"$850,000 plus amounts paid under Section 5"** is a `formula`, and the $850,000 is a `fixed` amount too.
- **Sums inside a defined name** ("the $4,000,000 Payment") are not labelled again.
- **Old Australian and Irish pounds** are `AUP` and `IEP`. Francs of 1803 are `FRF`.
- **Service levels.** Uptime and response percentages are not amounts. Credits and refunds are.
- **Quoted letters in an exchange.** Dates, sums and percentages in the reply's quotation are still labelled, because those two layers must be complete, with a note "repeated". They link to no norm.
- **Ages** ("18 years or over") are not times.
- **Nights** are a duration with the unit `day` and a note. Minutes and seconds keep no value.
- **"One- or two-year"** is one time with no value. "Six-monthly" for a duty is a deadline with no time, like "monthly".
- **A minister given duties by title** is the State, like any head of a body. A department that signs beside its government is its own party only if it has its own duties.
- **"Recipient" and "Discloser"** when each party can be either: both parties are `bearers`, with a note. They are definitions, not parties.
- **"We" and "You"** defined in the text are definitions, one each, and not aliases.
- **"Upon completion"** and "after X is filed" that fix when a payment is due are deadlines, with X as the anchor.
- **The same duty on a web page** under several headings is one norm. A payment ordered, timed and given a method in several clauses is one norm too.
- **Headings on a web page** are parents of what follows them. Bullets with no mark are not clauses.
- **Clauses put in by a variation** keep their printed label, with the clause they go into in the path if it is printed ("4(5)").
- **Lettered items in a definition** are clauses only if something refers to them.
- **"Annexures may be attached"** and "set out below" are not references.
- **Row titles in a term sheet or notice** are clauses. They are definitions too if the text later uses the term.

**Where rulings meet, sixth batch**

- "No provision may be amended except in writing" is a `prohibition`, because it says "may not" or "no". "May be amended only in writing" is not a norm.
- "Is entitled to a fee" or to other money is the payer's `obligation`. "Is entitled to" do something is a `right`.
- "Subject to X's approval" inside a duty or right is a condition on it. A sentence that says nothing else ("Designs are subject to X's approval") is X's `right`.
- A scale of rates is one norm. Cancellation bands are one norm each. The time in the band ("within 14 days of arrival") is a deadline too, linked to the same norm.
- "Will not support X" and "will not store your bags" decline a service, so they are an `exemption`. "Will not disclose" is a `prohibition`.
- "To view documents you need a ticket" has a condition ("to view documents").
- "This clause" inside inserted wording points at the inserted clause if all of it is printed. Otherwise it is `external`.
- "Following completion" is a condition, unless it fixes when money is due. Then it is a deadline.
- Exclusive jurisdiction is an `obligation`. Plain consent to jurisdiction is not a norm.

## Common mistakes

- Missing the short duties inside long boilerplate, such as notices, records and confidentiality.
- Labelling "will" when it only predicts.
- Taking the condition into the action.
- Leaving out dates in signature blocks.
- Listing an alias that also means something else in the text.
