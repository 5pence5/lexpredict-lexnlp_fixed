# Labelling rules: who must, may and must not do what

Read each passage as a careful contracts lawyer would. Record every **norm**: one bearer, one modal force, one action.

## What counts
Include a sentence or clause when somebody has to do something, is allowed to do something, must not do something, or is freed from having to do something. This holds even if the text does not say who (then `bearer` is null).

`kind`:
- `obligation`: shall, must, will (when it is a promise by a party, not a prediction), agrees to, undertakes to, covenants to, is required to, is responsible for, is obliged to, shall be liable for, "it is X's responsibility to".
- `prohibition`: shall not, may not, must not, will not, agrees not to, "neither party may", "no party shall", is prohibited from. "may only X" is a `right`, with the limit left inside the action or condition.
- `right`: may, is entitled to, has the right/option to, is authorised/permitted to, "reserves the right to". Also a present grant of a licence, right or option: the bearer is the person who RECEIVES it, the trigger is the grant verb ("grants", "hereby grants"), the counterparty is the grantor, and the action is what the grantee may do, or the thing granted if no act is named.
- `exemption`: need not, is not required/obliged to, shall have no obligation to, shall not be liable for, is not responsible for, "nothing herein shall require X to".

Exclude:
- Definitions, interpretation, governing law, term and survival statements, "shall be deemed", "shall mean", "this Agreement shall terminate/be binding/remain in force", amounts and prices merely stated ("the fee shall be $5").
- Facts, recitals, representations about the present or past, and acknowledgements. But "represents and warrants that it will ..." is an obligation.
- A norm merely mentioned inside a condition, a noun phrase or a description: "if Customer is required to ...", "fees that Customer must pay", "a person who may have access". A relative clause that itself lays down a rule counts ("..., which consent shall not be unreasonably withheld").
- "may" or "will" for possibility or prediction ("costs that may arise", "as may be amended").

Impersonal rules count when a person must act or refrain to comply: "All notices shall be in writing" (obligation, bearer null), "Payment shall be made in dollars" (obligation, null), "This Agreement may not be assigned" (prohibition, null), "This Agreement may be executed in counterparts" (right, null).

## Splitting
- A new modal is a new norm: "shall pay X and shall not do Y" is two.
- Verbs that share one modal in running text are ONE norm: "shall install, test and maintain the System".
- Labelled list items under one modal ("shall: (a) deliver ...; (b) keep ...") are one norm PER ITEM when each item has its own verb. All of them share the bearer and trigger. If the items are only nouns or objects, it is one norm.
- Items that carry their own subject are read on their own.

## Fields (every string copied EXACTLY from the passage, character for character, including line breaks and odd spacing)
- `ctx`: a substring that occurs only once in the passage and contains the trigger. Make it as short as possible.
- `trigger`: the words that carry the force, including the negation: "shall not", "may", "agrees to", "shall be entitled to", "is responsible for". For "no party shall" or "neither party may" the trigger is just "shall" or "may".
- `verb`: the single main action verb, or the head noun if there is no verb. "shall promptly deliver" gives "deliver"; "shall be paid" gives "paid"; "shall be responsible for all costs" gives "costs"; "shall be in writing" gives "writing".
- `bearer`: the shortest full noun phrase for who must, may or must not act, as written, including its determiner: "the Supplier", "Neither party", "it", "each of Buyer and Seller". For a passive, use the agent if named ("by Customer"), else null. Do not put a thing ("the Products", "This Agreement") here: use null. For "Customer shall ensure that its staff do not ...", the bearer is Customer.
- `bearer_resolved`: if the bearer is a pronoun or "such party", the noun phrase it refers to as written in the passage; else null.
- `counterparties`: list of persons the action is directed to or done for, if named inside the norm ("pay the Agent", "deliver to Buyer", "indemnify Seller", "for the benefit of X"), else [].
- `action`: from the main verb to the end of its objects and complements. Stop before any trailing condition, exception or timing phrase. For a list item, just the item, without its label.
- `conditions`: list. Whole phrases including the cue word that limit when the norm applies: if, when, where, upon, in the event, so long as, subject to, to the extent, provided that. They can come before the subject. If a condition governs all list items, repeat it on each.
- `exceptions`: list. Whole phrases including the cue: unless, except, other than (a carve-out from the norm, not from a noun), without the prior written consent of ..., save as. Do not record "notwithstanding ...".
- `timing`: list. Phrases that say when or how often: "within 30 days after receipt of the invoice", "promptly", "during the Term", "at all times", "on or before March 1", "annually". A phrase goes in only one of conditions, exceptions and timing.

## Output
JSON Lines, one line per passage, in passage order. A passage with no norms gets an empty list:
{"id": "dev-000", "norms": [{"kind": "...", "ctx": "...", "trigger": "...", "verb": "...", "bearer": "...", "bearer_resolved": null, "counterparties": [], "action": "...", "conditions": [], "exceptions": [], "timing": []}]}

## Settled borderline cases
- "is not entitled to", "has no right/authority to": prohibition. "shall not be relieved of": obligation.
- Appointments, waivers, present assignments, ownership and status statements, "no amendment shall be effective unless ...": exclude. "may not be amended except ...": prohibition.
- "X agrees that [thing] shall ...": the bearer is X. "X agrees that it will": bearer "it", trigger "will".
- "Upon <event>": condition, but "promptly/immediately upon ..." as one phrase and "upon expiration of the Term": timing. "Until ...": timing.
- A proviso with its own subject and modal is its own norm.
- Timing or conditions in the middle of an action stay in the action and are also listed in their own field.
- "shall be calculated/determined": obligation, null bearer. "shall be due/payable": obligation, null bearer, verb "due"/"payable".
- "may only": trigger "may", "only" at the start of the action.
