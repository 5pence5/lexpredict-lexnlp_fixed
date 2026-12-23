# Labelling guide

Version 1.2. For anyone, person or AI, who labels a contract in this set. The aim is that two labellers working apart write the same thing, so when a rule looks arbitrary, follow it anyway.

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

## Common mistakes

- Missing the short duties inside long boilerplate, such as notices, records and confidentiality.
- Labelling "will" when it only predicts.
- Taking the condition into the action.
- Leaving out dates in signature blocks.
- Listing an alias that also means something else in the text.
