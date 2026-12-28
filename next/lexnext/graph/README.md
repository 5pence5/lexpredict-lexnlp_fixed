# Contract graph

One graph per contract. It joins duties to the parties who owe them, their deadlines and amounts, the conditions on them, and what follows if they are not performed. You can ask:

> What must the Supplier do within 30 days, and what does it cost if they don't?

The answer quotes the contract, and every quote has its exact position.

It is plain rules and needs only the standard library. A language model is optional.

## Ask a question

“Which activities are prohibited?” and “List the rights and obligations” ask for all extracted rules of those kinds. Add “under clause 2” to restrict the answer to that clause. If the text names no actor, a general ban such as “Parking is prohibited” will still appear. An empty result cannot establish that the activity is permitted. For “What must I do?” supply the caller's party ID in `asked_by`.

```python
from lexnext.graph import Amount, Facts, Deadline, Norm, Party, ask, build_graph, to_markdown

text = (
    "The Supplier shall deliver the goods within 30 days. "
    "If the Supplier fails to deliver the goods in time, the Supplier shall pay £500."
)


def at(words, after=0):
    start = text.index(words, after)
    return start, start + len(words)


remedy = text.index("If the")
start, end = at("within 30 days")
fee, fee_end = at("£500")
facts = Facts(
    doc="supply",
    text=text,
    parties=(Party(id="s", start=4, end=12, name="Supplier"),),
    norms=(
        Norm(id="deliver", start=0, end=51, kind="obligation", bearer=(0, 12)),
        Norm(
            id="pay",
            start=remedy,
            end=len(text) - 1,
            kind="obligation",
            bearer=at("the Supplier", text.index("time,")),
            conditions=(at("If the Supplier fails to deliver the goods in time"),),
        ),
    ),
    deadlines=(Deadline(id="d", start=start, end=end, relation="within", value=30, unit="day"),),
    amounts=(Amount(id="a", start=fee, end=fee_end, kind="fixed", value="500", currency="GBP"),),
)
graph = build_graph(facts)
print(to_markdown(ask(graph, "What must the Supplier do within 30 days, and what if they don't?")))
```

The question command requests just the graph inputs from the installed plug-ins. In Python you can do the same with `graph_kinds`. Use the same locale and engine for both calls. This keeps the links to defined terms, parties and clauses while skipping unrelated work such as classifying case citations.

```python
from lexnext import extract
from lexnext.graph import ask, build_graph, facts_from_result, graph_kinds

text = "The Buyer shall pay £400 within 14 days."
result = extract(text, locale="en", kinds=graph_kinds(locale="en"))
graph = build_graph(facts_from_result(result))
answer = ask(graph, "When must the Buyer pay?")
```

If you already have a complete extraction, pass it straight to `facts_from_result`. Keep full extraction when you also need other results, such as case citations, passage search with `FactPicker` or diagnostics from other plug-ins.

- `ask` reads plain English and is the weakest part. `read_question` shows how it understood a question.
- “Who keeps the plans and when can we obtain them?” searches for custody and release of the same item. With a named recipient or a specified caller, look for an explicit release to that party. Without a caller, the answer can quote terms for several recipients. Read the conditions and deadlines on the release itself. A separate restriction that cites the release clause may appear in `match.related`.
- “A valve broke after nine months. Who must repair it?” looks for a repair duty covering that item and a warranty linked to it. A definition can identify the valve as one of the goods. The age of the valve describes the problem. Check the start of the warranty, exclusions, any choice of repair or replacement, and when notice starts the repair period. The reader does not decide whether the warranty covers the fault.
- “A valve broke. Who must indemnify the Buyer?” asks for an express indemnity in favour of the Buyer for defects in that product. Here `Query.party` identifies the protected party and `match.who` identifies the party promising protection. Check the required cause, loss and claim before relying on that wording.
- When a timed duty is followed by “and Pike must confirm that this has been done”, a time search can quote the confirmation in `match.related`. Read it as context only. The first time limit may apply only to the first action, and naming Pike as the person who confirms completion does not make Pike responsible for that action. The JSON and MCP responses preserve each quotation separately.
- “Is training included?” and “Do we pay extra for updates?” look for express terms such as free delivery, a fee, or permission to charge for the service. A right to invoice is distinct from an unconditional duty to pay. With a named customer or a resolved “we”, `Query.party` identifies the customer and `match.who` still names the actor in the clause. Use `asked_by` to identify the speaker. Without that information the reader can return terms for several customers. A clause promising a service without mentioning its price does not establish that it is free.
- “Can Pike recruit Orla’s staff?” can return a ban together with the next sentence if that sentence expressly exempts an activity from “this restriction”. An exception with no named actor stays in `unnamed` when asking about Pike. Similarly, a dated price freeze can be followed by permission for the same party to raise those prices. Read the conditions on each quote. The reader does not decide if a price rise is allowed today. For just the prohibitions, set `Query.kinds` to `frozenset({"prohibition"})`.
- “When must Pike pay?” prefers matches that give a deadline. If none has a deadline, the reader keeps the undated matches for review. `Query.prefer_dated` carries this choice through replay. It differs from a `within` or `due_by` limit, which a duty must meet to appear.
- “When is our payment due and what interest accrues if it slips?” uses the same deadline preference. The reader selects the payment, then looks for remedies for paying late. A deadline for filing a report cannot serve as the due date of damages for failing to file it.
- “Can the Client dispute an invoice?” looks for a challenge to the invoice. A separate obligation to pay the undisputed part can appear with that right if the same party owes it in the next part of the clause. Each keeps its kind and deadlines. A manual `action_verb="dispute"` selects only the act of challenging the bill. For an open question about payment dates, a note flags the dispute provision if it repeats the ordinary deadline.
- “If Orla fails to pay within 3 days, Pike may terminate within 30 days” gives Pike 30 days. The 3 days belong to the condition. Look in `match.deadlines` for the time to act and `match.condition_times` for times mentioned in conditions and exceptions. Only the former count toward a `within` or `due_by` search.
- In “The Buyer shall pay £700 to cover rent for the period from 1 January 2027 to 30 June 2027 by 15 October 2026”, the six months identify the rent being paid. The graph keeps the period as evidence and links 15 October 2026 to the payment. For recurring payments the period can also limit how long the payments continue.
- Each `ConditionTime` quotes a time (`quote`) and its surrounding words (`context`). Its `kind` is `if` for a condition or `unless` for an exception. When a list has lost its boundaries, `failure` flags a possible missed deadline for review. Read the source to check which failure it belongs to. A period named without a length stays unquantified.
- In “Pike may recover the fee on demand”, the demand can tell you when Pike may exercise the right. A stated time limit takes precedence. In “Orla must pay on demand by Pike within a week”, the demand is a condition, Orla is the payer and the limit is a week. Check `match.conditions` for standalone requests.
- For wording that might identify the recipient, `Query.recipient_fallback` preserves the second search if no direct duty was found. `"named"` checks for a link to that recipient. `"two_party"` can also infer the other party when there are exactly two and no recipient is named. Check the cited words before relying on that inference. Manual searches have neither preference by default.
- Keep `Query.refusal` when saving a question. If a name was missing, a time limit could not be applied or the request was too vague, `find` preserves that reason and any suggestions. A manually constructed `Query()` intentionally lists everything. The refusal can contain a name or time phrase from the question. Its printed representation omits that field.
- To see what may follow a breach alongside ordinary results, use `ask(graph, "What must the Supplier deliver?", show_remedies=True)`. The same option works with `read_question` and `Query`. It looks up remedies only after selecting the obligations and prohibitions. It preserves the duties, their order and any refusal. It can include agreement-wide provisions and suggestions with `stated=False`. Check each quote before relying on a link. A missing link tells you nothing about whether the contract contains a remedy.
- To search by the failure itself, ask a breach question or set `Query(consequences=True)`. That search can also find the remedy by its own words, even if the duty was missed. Combining the two options runs that search once. With either option, an optional `confirm` callback can receive contract passages for each relevant duty.
- Topic searches can match inflections such as “copies” for “copy” or “filing” for “file”. These matches help find text. Links from a duty to remedies are decided separately. Check the quoted wording, especially for words with several meanings.
- “What must the Buyer give back?” looks for returns. “Can the Supplier put the fees up?” looks for increases. The quoted text stays as written. A match may be a prohibition or an exception, so read the whole passage.
- “Turn up for a meeting” can match “attend a meeting”. “Carry insurance” can match “maintain insurance”. A “monthly report” can be one sent at the end of each calendar month. These are search terms. A frequency alone does not set a time limit.
- “Can the Buyer open the warehouse?” looks for an act of opening by that party. A right to enter the warehouse is a different act. For a single direct question, `Query.action_verb` shows the action sought. The check uses words and close synonyms, so it can miss a paraphrase. Compound questions can use the broader topic search.
- “Who must answer a purchase order?” can find a duty to accept or reject that order. Asking about the decision itself requires evidence of both options. A duty to reply alone leaves the substance of the reply open.
- “Can the Buyer cancel orders?” and “Can the Buyer cancel this agreement?” ask about different actions. The graph and `FactPicker` check the object of the action when the wording is explicit. Read the quoted conditions, including any notice requirement. A relevant passage can limit or prohibit the action.
- In “agrees not to sell and to insure”, the second match keeps the full quote for context. Its `matched_action` points to “insure”. Read both together. The action alone can omit a negative or condition. Rebuild saved graphs from source to search joined promises separately.
- “What is Orla never permitted to do?” looks for prohibitions. “What is Orla never required to do?” looks for exemptions. “What is Orla required never to do?” asks about prohibitions again.
- “Which duties fall on Orla?” asks for Orla's obligations. “Which prohibitions and exemptions apply to Orla?” looks for both kinds. “Which duties fall to us?” uses the party id passed as `asked_by`.
- “What must Orla do if Pike fails to pay?” asks about Orla's duties. “What happens if Pike fails to pay?” asks about Pike's failure. For the first question `ask` checks the linked condition before ranking the duties. In “What must Orla sign if Pike fails to sign the lease?”, the word “sign” must match Orla’s own action. If the condition was missed or worded differently, the answer can be incomplete.
- “Who must sign this agreement?” looks for a duty to sign or execute the agreement itself. Signing an annex, delivering a signed copy or reporting that another party signed will not answer it. The same distinction applies to conditions and failures to sign. Ask about one document at a time. An option to sign Annex A or Annex B does not require the signer to choose A. A condition that requires both signatures cannot be satisfied by signing A alone. In “Under clause 3, who must sign Annex A?”, clause 3 locates the duty and Annex A is the document. Earlier queries that kept only the word “sign” still search more broadly. Reread the question to include the document.
- “Who must inspect the motors if Pike fails to deliver the report?” checks both the action and what it concerns. A duty to inspect the invoice for those motors will not answer it. “Who must act if Pike fails to deliver the report?” can find several different duties. Name the event and supply `asked_by` for “if we fail”. These checks use the command saved in `Query.condition`, including in previously saved conditional questions.
- “Who may terminate the agreement if Pike fails to deliver the report?” and “What may Orla terminate if Pike fails to deliver the report?” look for an express permission or right based on that event. “May Orla terminate?” can also surface a prohibition. Use `asked_by` in “What may we terminate if Pike fails to deliver the report?” to identify the holder. “What can Orla do if Pike fails to deliver the report?” remains a request for remedies for Pike’s failure.
- In “Under clause 1, who must pay if Pike defaults under clause 2?”, the answer must appear in clause 1 and its condition must cite clause 2. A reference to clause 2 of Schedule A is distinct from clause 2 of Schedule B. Ask about one reference in the condition at a time. The check compares labels without resolving the debt in the other clause.
- “Who must pay if Pike fails to pay us?” uses `asked_by` for the recipient in the condition. Without a speaker the reader asks for a name. The recipient of the resulting payment can be a different party. “What happens if Pike pays Orla?” looks for an express condition about making that payment. Reporting another party’s payment or failing to pay cannot supply that condition.
- “Who picks up the bill if Pike cannot pay Orla?” asks who else must cover the original amount. The answer requires a separate payer, a matching payment condition and words such as “pay that sum” or “pay the unpaid balance”. Interest, costs, permissions and the debtor’s own obligations cannot establish that duty. A broader “Who must pay if Pike cannot pay Orla?” can include other payments triggered by the default.
- “May the Tenant sublet the flat without the Landlord’s approval?” checks the requested act and the named approver in the linked exception. A question about permission can lead to a prohibition. Read the whole quote and its exceptions.
- For conditional duties and rights, `read_question` and `answer.query` keep the question text after date parsing, the terms used only for the trigger and the `asked_by` party id in `Query.condition`. Treat a saved query as containing the question, even though this field is omitted from its printed representation. `find(graph, query)` repeats the checks on the action and its trigger. Older queries without this field retain their original topic search.
- In “What if they fail to retain the records?”, `Query.failed_verb` keeps “retain”. A right to retain a deposit if somebody fails to copy the records cannot supply the missing verb. This check is local to the duty and its remedies. It leaves room for paraphrases elsewhere. `find` repeats the check when replaying the query. Older queries and searches without `consequences` retain their usual topic matching.
- A duty can follow an earlier breach and have remedies of its own. Suppose Orla must deliver goods, Pike must return a deposit if delivery fails, and Tor may cancel if Pike fails to return it. “What if Pike fails to return the deposit?” selects Pike’s duty, shows the original delivery condition and quotes Tor’s remedy. The answer leaves open whether either event occurred.
- “What can Pike do if Orla fails to deliver?” looks for Orla’s duty and what follows from its breach. The same applies to “If Orla fails to deliver, what are Pike’s options?” These questions set `Query.remedy_for` to Pike’s id and `consequences=True`. The graph checks who holds the right or receives the benefit. If no link identifies Pike, look in `answer.closest` and `answer.look_at` for passages to review. Always check `Consequence.stated` and the text.
- “What if Pike has not sent the report?” asks about a failure by Pike. “What if Pike is not sent the report?” can lead to another party’s duty to send it. When a clause names the party in default but the original duty is missing, the name on the remedy alone cannot identify who failed.
- “What can Pike do if Orla pays the late fee?” searches Pike’s conditional permissions. A negated failure such as “if Orla does not fail to pay” sets `Query.event_problem` and returns a reason to clarify the event. A question about a specific permission, such as “What is Pike permitted to do if Orla fails to deliver?”, searches Pike’s conditional permissions.
- “Which bills must Orla settle?” looks for payments of bills and invoices. Issuing the invoice and settling a dispute over it are different acts. For “What must Orla pay?”, remitting a sum can count as payment. To find documents as well, ask “What must Orla remit?”
- “Does Pike get a rebate?” looks first for Pike’s own right to receive it. A permission to charge a fee or a statement of rebates is insufficient. A copy of a report can answer a question about receiving the report. A summary of it can answer a question about the summary. If another party must give Pike the rebate, `ask` names the party bound. “Pike shall be paid a rebate by Orla” identifies Orla as the payer. If only the recipient is clear, check the note about the missing sender.
- For “Does Pike get a rebate from Orla?”, `read_question` records Pike in `Query.party`. Keep `Query.receipt` to replay the question with `find`. It stores the sender’s id, whether to look for the sender’s duty and whether a source or time limit was unclear. It adds no question text. Use `asked_by` for “we” or “from us”. The search checks both parties against the current graph each time.
- “What must Orla send to Pike?” keeps Orla as the actor. For a single named recipient, `Query.receipt` stores `["to", recipient_id]` in JSON. The same check applies to “What happens if Orla fails to send the records to Pike?” A promise to send those records to someone else cannot establish the duty. Use `asked_by` for “send to us”. Ask about one recipient at a time.
- A manual `Query` and older ordinary queries without `receipt` search the named bearer’s own actions. Reread the original question to include an indirect receipt. Older conditional queries can still recover the sender from `Query.condition`.
- Save a query with `query.to_json()` and restore it with `Query.from_json(text)`. `Query.from_dict` reads a complete `query.to_dict()` or `dataclasses.asdict(query)` result, including lengths, source spans and dates. It also accepts the current command's `row["answer"]["query"]` after JSON decoding. Incomplete and unrecognised records are rejected to keep lost filters from broadening a search.
- Save the graph separately with `graph.to_json()` and use the same contract when you call `find(graph, saved_query)`. The query does not identify the contract. Treat saved questions and answers as sensitive. Only unpickle data you trust.
- “Can Orla pay Pike a rebate?” and “Must Orla pay a rebate to Pike?” check the item and the recipient together. A fee for processing a rebate is a different payment. A ban or a permission can answer a direct question. These questions can use an explicit recipient in the payment phrase even if the `owed_to` link is missing. A passive clause such as “Pike shall be paid a rebate” leaves the payer open.
- “What is the upper limit on the Supplier’s liability?” checks the Supplier’s own limits. “What is the upper limit on what anyone pays out?” leaves the party open. Use `asked_by` for “what we pay”. The graph needs a liability exemption linked to a cap amount.
- “What is the cap on the Supplier’s liability to the Buyer?” stores the Supplier in `Query.party` and the Buyer in `Query.payee`. With `caps=True`, the search checks the linked recipient and wording such as “liability to the Buyer”. Conflicting evidence rules the clause out. A limit expressly shared by the parties can also appear with a note. Read any conditions on the cap before applying it.
- “When must Orla pay Pike a rebate?” and “Who pays Pike a rebate?” use the same check for the item and recipient, limited to obligations. “When does Pike receive a rebate from Orla?” can also find an express right to receive it. A matching clause may leave the time open. Check its `deadlines` before relying on a date.
- “When is Pike paid a rebate by Orla?” puts Orla in `Query.party` and Pike in `Query.payee`. A limit can precede or follow “by Orla”. The saved query keeps both parties, the item, the time limit and any clause reference. If “by Orla” could describe approval or other work, the search asks for a clearer payment question.
- “What does Orla owe Pike?”, “How much must Orla pay Pike?” and “How much is Pike owed by Orla?” read Orla as `Query.party` and Pike as `Query.payee`. “Who must pay me?” takes the recipient from `asked_by`. Ask about one payer and one recipient at a time. This searches for a payment that names Pike as its recipient. It requires an `owed_to` link in the payment itself. Missing links or indirect wording can leave out a debt. With `consequences=True` it also finds duties linked to such a payment on breach. Check `Consequence.stated` before relying on that link.
- “What happens if Orla fails to pay Pike?” sets `payee_on_duty=True` and `consequences=True`. This checks Pike against the original payment and shows all its remedies, including nonfinancial ones. In a two-party contract an explicit right for Pike on an unpaid invoice can also locate the invoice. A note flags that the payment clause does not name the payee. For “What does Orla owe Pike if they copy the plans?”, the payment can itself be the remedy. The answer checks the recipient of that payment.
- If two parties share a name or a role, use the full name. A question like “What must Halden pay?” with both Halden One and Halden Two sets `Query.ambiguous_party`. Both `ask` and `find` then return a reason to clarify the name.
- A form with two unlabelled name fields can show “First party” and “Second party” in introduction order. These labels distinguish the fields. Both legal names are still unknown.
- In “Each party is called the Recipient when it receives a drawing”, either party can act as Recipient. `match.who` can therefore list both parties. Check the role note and the definition in `match.related` to decide who holds that role for a given drawing. Clause and passage limits can hide the definition.
- A definition such as “Pike Tools Ltd, hereinafter called ‘the Operator’” can supply a missing party alias. The graph checks the full name and the quoted label against the extracted party and term. The `names` link points back to that declaration.
- An introduction such as “Orla Tools Ltd (‘Maker’ or the ‘Supplier’)” can restore a missing legal name. The quoted labels must match the extracted definitions and at least one must be used as a duty's actor. The graph keeps the party id and puts the party in its original place in the list.
- A term that says “Orla, Pike and Rowan (collectively, the ‘Vendors’)” binds those three parties when the contract names the Vendors. The term must cover the entire list, including the names with their party spans. The graph also accepts a joint label defined alongside a shared role if the members match exactly. In “each an ‘Approved Inspector’ and together the ‘AIs’”, both “each Approved Inspector” and “the AIs” refer to that group. “The Approved Inspector” alone is still ambiguous.
- The graph can also read “Each of Orla and Pike is called a ‘Vendor’ and collectively the ‘Vendors’” when two term records cover the same declaration up to their respective labels. A later declaration can include the Vendors in another group. Conflicting party names or a definition limited to one paragraph prevent this inference.
- An agreement in an exhibit, schedule, appendix or annex may call two of the companies “Assignor” and “Assignee”. If its opening repeats both full names and gives each a distinct role, the graph can bind explicit uses linked to those definitions within the attachment. The roles stay local. Use the company name to search across the contract.
- “It is the Provider’s responsibility to inspect” and “It shall be the duty of the Provider to inspect” identify the Provider as the duty holder. The link quotes the named holder even when the reader extracted “It” or missed the subject. “The Provider’s agent’s responsibility” leaves the Provider unbound.
- If a duty has no tagged subject, the graph can recover a complete name immediately before an active verb phrase, as in “The Installer must inspect the valves”. A heading or a tagged condition can come first. “The Installer must be notified” leaves the person responsible for notifying them unresolved.
- In “the invoice must be approved in writing by the Customer”, the actor link cites “be approved in writing by the Customer”. In “the invoice must be issued on a form approved by the Customer”, the Customer approves the form. The clause leaves the issuer unidentified.
- “8 The Installer shall” can supply the actor for instructions in clauses 8.1 and 8.2 if a colon introduces both actions. The lead may also join an earlier duty to the list, as in “The Installer will review the plans and will”. Each numbered child must start with a tagged action. A missing item, new subject, heading or passive opening blocks the inference.
- A definition like “Orla and Pike are collectively referred to as the ‘Parties’” limits “each Party” to those two names, even if the facts also identify a regulator. The graph needs a single complete definition and a unique reading of each side. A separately named observer can still hold duties and rights. The words “a third party” alone identify no one. If the contract calls the Buyer and the Vendors each a “Party”, then in “If the Buyer defaults, the other Party may cancel” the Vendors hold that right together. A reference to just one vendor leaves the other side unresolved.
- In “Island State (Owner), acting through the Northern Bay Service (NBS)”, the graph can separate the duties of NBS from those of the Owner. It needs a unique definition for the agency name and a later provision naming the agency as an actor. It can also read an office named in full, such as “Island State Department of Fisheries (the Department)”, when the government record lists both office names. The graph marks the agency with `Party.rule == "graph.agency"` and `contracting=False` on its node. You can ask about its duties by name. “Each party” and “the other party” still refer only to contracting parties. The original extraction stays unchanged.
- In “The EFX project manager must pay Orla”, the graph looks for the full title. Without a clear match it leaves the payer open. An exact match for EFX alone identifies the employer, and Orla is the payee.
- Suppose the contract says `The Project shall be managed by EFX’s Principal Investigator (the "Project Manager").` If a later duty explicitly names “the EFX Project Manager”, the graph can give that office its own duties. Check the appointment and the duty in the evidence for the `bound` link. The office has `Party.rule == "graph.appointment"` and `contracting=False` on its node. It stays outside “all parties”. This reading requires one clear appointment with a double-quoted title and a known employer. Other uses of the title outside direct duties, including a replacement or a signature, block it.
- In a government agreement the graph can also recognise a separate office “acting on behalf of” a single named government body. To identify a regulator it needs both “regulated by” and a nearby reference to that regulator’s powers or responsibilities. In either case the body must appear by name as the subject of at least two later obligations or prohibitions. An existing party name or a competing definition blocks this reading.
- The graph can read “we” or “the three companies” after a partnership identifies its speakers. In “We are made up of three companies”, a following bullet list must repeat exactly the full names of the three parties in the opening agreement. The count can be two, three or four. A competing first-person definition prevents this inference.
- If a contract opens with “Agreement between Council of Elm and Council of Pine” and repeats those full names before “agree as follows”, a later duty can refer to “the two Councils”. The link cites both complete lists. The institutional titles and count must agree. The graph identifies the named members of the group without deciding a voting threshold.
- In “we (the North Harbour Authority) will fund repairs”, the parenthesis can identify the speaker for later direct promises in the same clause. It must repeat a previously introduced party’s full name in a tagged mention. Another speaker or definition blocks the inference. The graph keeps “we” local and cites the parenthesis.
- “It is your duty as the Installer to store the keys” and a separate “from you as the Installer” can identify who must act in “You must return the keys”. Both statements must name the same unique party through marked mentions. The link quotes the instruction’s subject and both statements. This applies to direct obligations and prohibitions between the party’s introduction and the first attachment. It leaves party aliases and rights unchanged.
- For a shared alias, all members must be identified at the same reference. “One of the Vendors” or “a majority of the Vendors” leaves the members unspecified. The graph does not assign that duty to everyone in the group.
- `find(graph, Query(party="s", within=Length(30, "day"), consequences=True))` searches exactly. Use this from code, or let a language model fill in the `Query`.
- `within` includes a deadline equal to the limit. Set `strict_within=True` for “under 30 days”. If a month might fit depending on the calendar, the match says so in `notes`. The same field warns when the words and digits of a deadline disagree. The time filter follows the digits.
- “What must the Buyer pay within 7 days of delivery?” checks the time limit and the starting event on the same deadline. A delivery fee due five days after acceptance does not qualify. For a schedule, see `matched_instalments` for the qualifying rows. Keep `Query.condition` when replaying the search. It can contain the question text. Ask about one clear starting event at a time. Ambiguous, negated or alternative events can leave the answer empty.
- “Which payments are due by 30 June 2027?” uses the same inclusive cutoff as “before 1 July 2027”. In code, import `date` from `datetime` and use `find(graph, Query(due_by=date(2027, 6, 30)))`. The filter requires a fixed deadline. It respects how a duty uses a defined date and skips relative periods, lower limits and dates with conflicting readings.
- For instalments, a single qualifying date brings back the duty. Its `notes` identify matching dates and `deadlines` keeps the schedule for context. Use one unambiguous date in the question. For ambiguous dates, ranges and other unsupported calendar limits, `Query.calendar_problem` explains why `ask` and `find` return no matches. Rebuild older graphs to include instalments and corrected date directions.
- `ahead` matches the required minimum notice. A window of 30 to 90 days before delivery requires 30 days' notice. The same window after delivery allows 90 days. The graph keeps both numbers in `minimum` and `value`.
- Ask for one timing condition at a time. “Sooner than 7 days before delivery” requires at least 8 days. For an exact day or competing limits, `ask` can return an empty answer with the unsupported time limit in `answer.reason`.
- Read `Deadline.date` together with `relation`. For 3 May, `on` means that day, `by` includes that day, `before` excludes it and `not_before` makes it the first permitted day. A choice of dates leaves the day unset with a caution. Use the [timeline](../extractors/deadlines/README.md#dates) to calculate a cutoff or check a time of day.
- For whole days and weeks, “more than two weeks before” requires 15 days and “less than two weeks after” allows 13. Business days stay on their own scale. A required gap of clear days excludes both endpoints. If a window conflicts or a strict limit needs a calendar date to count, the time filter skips it. Ask without the filter to see the words and a note to check them. Rebuild older graphs from the contract to include these limits.
- `Query(clause="2(a)")` searches that paragraph and its children in the main contract. Use `Query(clause="Schedule 1, 2(a)")` to search inside the schedule. `Query(passages=(Span("terms", 30, 180),))` selects duties stated wholly in that range of document `terms`. When both filters are present, both must match.
- `answer.unnamed` holds duties that fit but where it is not clear who must act. `answer.reason` says why there is no answer. Show both.
- **An empty answer never means that the contract is silent.** A clause may have been missed or not linked. `answer.look_at` holds the passages to check, found by searching the text itself. Each match has its own `look_at` when consequences were asked for and none was found for it. Show these too, and do not turn them into "none".
- `cost_of_delay(graph, amount_id, units_late, base)` calculates a delay charge with its cap. Count the units named by `per`, including business days where specified. Give the base in the currency of any stated monetary rate or cap. The function returns `None` for conflicting currencies, two different named bases, an unresolved formula, an unsupported unit or a figure that needs checking. An amount's `caution` also appears in the duty's notes. Rebuild older graphs from the contract to include cautions, `cap_currency` and `cap_base`.
- A duty can point to a price table in another clause. Each `amount` edge with rule `price_table` records the reference, the individual cell and the table including its heading. The answer quotes the table once so you can read the rows and columns together. A single cell may be a threshold, a share or a total. `cost_of_delay` returns `None` for those cells.
- For “pay the maintenance fee as specified in Schedule A”, check the cited fee section. The `named_price` rule links a single monetary figure when the name identifies one section and the wording states the price. Its quote includes the billing terms and any credits. If the section gives alternatives or needs a further reference, check `match.price_review`. Both quotes carry the section’s own citation. Rebuild older graphs for these links.
- For “pay a royalty as follows” with one clear figure in the next line, `single_price` keeps the wording with the amount and its base, such as “5% of net sales”. A payment on its own does not establish a delay charge. When the reader detects another rate, an uncertain base or a qualification, check `match.price_review` for the complete wording. A blank line can separate two rates.
- For an inline list of rates, `rate_list` keeps the role names with the prices. Check which role applies. Neither rates in a list nor instalments supply a delay charge.
- For explicitly listed fees, `fee_list` keeps fixed and recurring charges with their labels. The answer quotes the full list once. A setup fee and a monthly service charge have different billing periods, so the reader leaves them separate. It also excludes them from delay calculations.
- When a labelled fee list mixes currencies, alternatives or unclear rows, `match.price_review` gives the passage to check. The reader leaves its figures out of `amounts`. The command and MCP interface also return `price_review` with source positions.
- A payment, redemption or withdrawal may name a defined percentage with several limits. Each `defined_limits` edge cites the use of the term, one percentage and the full definition. The answer quotes the definition once. Check which limit applies to the amount taken and which applies to the remaining balance.
- For repeated instalments, `instalments` links each share or amount to its own payment event. On each row's `amount` edge, `attrs["payment_time"]` gives the start and end offsets in the source. A pair such as “25% ($250) on signing” shares one event. A total that directly introduces the schedule has no payment time. In “pay $500 as follows: $100 within 7 days and $400 within 30 days”, a seven-day limit selects only the $100 row. The quotation retains the $500 total and both payments. A conflicting currency or missing row can prevent grouping.
- A search with `due_by` or `within` quotes the individual rows it can confirm in `match.matched_instalments`. For example, given “$100 by 3 May 2030; $300 by 28 June 2030”, a 3 May cutoff singles out the first payment. `match.amounts` keeps the whole schedule. Two filters can match different deadlines of one duty, so check the notes if no single row matches both.
- Read the notes before using a schedule. Where the figures allow it, the graph checks the printed shares and amounts using exact arithmetic. Check the base for a percentage on its own. Count each payment once, even when the text also gives the total.
- A blank like “USD [***] per hour” keeps its currency, unit and quotation. The value stays `None`, with a warning if the currency was inferred. If a blank occurs inside a formula, including “the higher of USD ___ and USD 75”, check the entire formula. The visible number alone cannot establish the charge.
- `graph.to_dict()` gives JSON. `to_mermaid(graph)` draws it.

## Pick the facts for any question

`choose_facts` takes a question in everyday words and returns the passages that answer it, best first. It uses no model and sends nothing anywhere.

```python
from lexnext import extract
from lexnext.graph import FactPicker, choose_facts

text = "4.1 The Buyer shall pay each invoice within 30 days of receipt."
result = extract(text)
for fact in choose_facts(result, "How soon do we have to pay a bill?"):
    print(fact.clause, fact.text, "|", fact.says)

picker = FactPicker(result)  # reads the contract once, for many questions
picker.choose("Who has to pay?", most=3)
```

Each pick has the literal words (`text`, `start`, `end`), what was found in them (`says`, such as "duty of The Buyer; time limit: within 30 days of receipt", or "left blank in this contract"), the clause number, the kind and a score.

The clause number identifies the sentence or list item that matched. The quote can also include its heading and surrounding sentences.

For a direct question about a named party's act, the picker can also show a literal match as `kind="passage"` when the reader missed the act or could not resolve the actor. Read the quotation to check who can do what.

- It knows eight things that almost everyone asks: the parties, the date, the law and courts, the length, ending without a reason, when to pay, late payment and the liability cap. For these a passage must show the signs of such an answer, and one that only comes close, such as an insurance minimum for a cap, loses points.
- For other questions it combines clause search with the subject of the question and usually returns whole paragraphs.
- For a short list with one actor and one kind of duty, “What must the Buyer do?” can return the whole list under its opening clause. “What must the Buyer sign?” can quote just the numbered item and cite it separately. If the items share a condition or offer alternatives, the quote can include the other items for context.
- For a direct list such as “What must the Supplier do within a week?” the picker checks the actor, kind and time limit on the same action. A name and its role work alike. An ambiguous actor returns no picks. Missing facts or links can hide a duty.
- For “What must the Buyer pay the Seller?” the picker checks the payment to the Seller, including any clause or time limit in the question. It quotes the sentences containing the matching actions in contract order. If the recipient is missing from the extracted payment, the picker can miss it. Use `ask` to distinguish a debt from the remedies for its nonpayment.
- For an excerpt without a party list, the picker can still check who acts in the quoted duty, such as “Orla” in “Orla shall notify Pike”. It cannot infer that “each party” includes Orla or that Orla and “the Supplier” are the same person from those words alone.
- For “What is the cap on the Supplier's liability to the Buyer?” the picker looks for an extracted upper limit tied to the Supplier and naming the Buyer as recipient. It can also return limits shared by all parties. A general question about liability can find an untyped limit if the wording and amount appear together. Check any exceptions in the surrounding clauses.
- Direct time filters also compare complete calendar dates, as in “Under clause 4, what must the Buyer do by 30 September 2028?” The picker links deadlines on the first such request and reuses the links. If a passage refers to “Reply Time” or “Closing Date”, check the definition too. Use `ask` to see the evidence for those links. For incomplete dates and broader questions the picker searches for the words and figures.
- When nothing fits it returns nothing. That does not prove that the contract is silent, and a pick does not prove that it is not. For questions outside those eight it still shows something for about four in ten questions that the contract does not answer.
- The score only compares picks of one question.
- It works on English contracts.

Measured once on 12 US contracts that it was not tuned on (CUAD), with 288 questions written by AI readers who had not seen this code. "Found" means that at least half of a passage the reader quoted is in the pick.

| | `choose_facts` | clause search, words only | `ask` |
|---|---|---|---|
| First pick is a right passage, of 212 | 130 | 104 | 21 |
| A right passage among five | 170 | 154 | 29 |
| Every needed passage among five | 146 | 129 | 17 |
| Shows nothing when the contract is silent, of 69 | 44 | 1 | 58 |
| Characters shown for a question | 1,594 | 2,284 | 208 |

The gain comes from the eight common questions (first pick right for 64 of 92, search 38). For the others the first pick is as often right as with search, 66 of 120. An earlier version did worse than search on those (30 against 50 of 120, on 12 other contracts), and was changed for that reason before this measurement.

For a local check, run `python -m tests.graph.score_picks -v` from `next/`. This uses the invented contracts and duty questions in the graph development split. The picker reads the raw text. A passage counts if it covers at least half of a labelled action, including actions that are specific consequences. The report shows how often the first pick helps, how much the first five cover and how much text they show. This checks retrieval only. The development figures are separate from the CUAD results above.

## Amendments

```python
family = build_family(base_facts, [first_amendment, second_amendment], as_of=date(2026, 1, 1))
family.graph  # what is in force on that date
family.effects()  # the duties before and after each change
family.source(quote)  # which document really says it, and where
family.problems  # instructions that were not applied: read these first
```

An instruction that is conditional, partial or unclear is not applied. It goes in `problems`, and the text stays as it was. To read or print the result, use [`lexnext.inforce`](../inforce/README.md), which also has newer scores. `match_base` ranks the contracts that an amendment may belong to.

## Links

| Link | Joins |
|---|---|
| `contains` | a document or clause to what is stated in it |
| `bound`, `owed_to` | a duty to the party who must act, and to the one who benefits |
| `if`, `unless` | a duty to its conditions and exceptions |
| `due`, `amount` | a duty to its time limits and sums |
| `condition_time` | a duty to a time in a condition, exception or possible failure. The first evidence span gives the surrounding words |
| `on_breach` | a duty to what applies when it is not performed. `scope` is `duty`, `clause` or `agreement` |
| `limits` | a cap to the duties whose cost it limits |
| `uses`, `defines`, `names` | defined terms |
| `refers_to`, `overrides` | clauses to each other |
| `amends`, `makes`, `changes` | an amendment to its contract and clauses |

Graphs saved before `condition_time` still load. Rebuild from the source to populate these links. Older readers with a fixed set of link names can reject graphs containing the new link.

Each link has the rule that made it, the words that support it and a `confidence`. **That confidence is a ranking set by hand, not a measured probability.**

## What follows if a duty is not performed

Most remedies in real contracts name no duty: "either party may terminate if the other materially breaches this Agreement". The graph reads each such clause once, for who has to be in breach and how much of the contract it covers, and then applies it to the duties of that party. An answer states a consequence only when:

- a clause covers any breach by the party who owes the duty (rule `any_breach`), or any late payment (`late_payment`), or
- a clause tells of a failure of this very duty, such as "if the Tenant fails to insure the premises" or "any breach of clause 7" (rule `names_duty`), or
- a model you supply confirms it, or
- the next sentence says so in words that can only mean this duty, such as "Failure to do so will ...". This is rare: it was found in 9 of about 1,800 contracts, and all 9 were right on an AI reading.

Links that rules make in any other way are wrong about as often as right, so they are listed as passages to check. `Consequence.stated` tells the two apart. A clause that covers any breach has no duty of its own in the answer (`duty` is empty), and a model is not asked about it. When it is not clear who has to be in breach, the clause is only listed to check (`maybe_any_breach`). The same goes for a clause about one unpaid sum (`maybe_names_duty`), because a contract holds many sums and the clause rarely says which one it means. If you supply a model and it cannot tell whether a `names_duty` link is right, that link is also only listed to check. `certain` is about the rules only: it is false when nothing but shared words joins a remedy to a duty.

### How good the clauses for any breach are

Measured from raw text, with labels and readings made by an AI. No lawyer has checked them.

| 32 dataset contracts not used for this before, run once | Before (`certain` links) | Now |
|---|---|---|
| Remedies for any breach that were found | 9 of 37 | 26 of 37 |
| All labelled remedies that were found, those for one duty or one clause included | 15 of 105 | 43 of 105 |
| Passages given as a remedy that match a labelled one | 14 of 19 | 41 of 50 |

Small fixes came after that run. On the same contracts, no longer new, the code as it is now finds 25 of 37 and 42 of 105, and 40 of 47 passages match.

Finding a remedy is easier than tying it to the right duties. The AI that wrote the rules read samples of 52 stated links, a few from each contract that had any:

| | Right | Arguable | Wrong |
|---|---|---|---|
| The same 32 contracts (14 had such links), first run | about 25 | 13 | 14 |
| 10 other contracts, after fixing patterns seen in that sample | 32 | 14 | 6 |

A further fix, for remedies that cover only broken warranties, came after the second sample and takes out five of its six wrong links, all from one contract. It has not been measured on new contracts. **So expect between one link in ten and one in four to be wrong.** The usual causes are a "duty" that is only a statement, a duty tied to the wrong party, and long lists of events.

### How good the clauses for one duty are

These rules did badly at first, and it took two rounds of fixes on contracts that were then no longer new. Each row is a set of real contracts not seen before, run once with the code fixed beforehand. The AI that wrote the rules read every passage they gave in the first and last sets, and the first 92 of the second. No lawyer has checked the readings. "Arguable" includes passages tied to the right duty and to a wrong one as well.

| New contracts | Passages read | Right | Arguable | Wrong |
|---|---|---|---|---|
| 55, first version | 44 | 13 | 5 | 26 |
| 145, after fixes | 92 | 47 | 17 | 28 |
| 114, after more fixes | 77 | 36 | 25 | 16 |
| The same 114, without clauses about unpaid sums | 57 | 32 | 16 | 9 |

Clauses about unpaid sums were the weak part (4 of 20 clearly right), so they are now only listed to check. That choice was made after reading the last set, so the last row is not a fresh result. **Expect about one passage in six to be tied to the wrong duty, and more than half to be clearly right.**

Many remedies are still missed. Before looking at any output, the same AI marked 32 such remedies in 32 of the 114 contracts. The rules for one duty found 13 of them, 6 with an extra wrong duty. The usual reasons for a miss are wording the rules do not know, events listed in another clause, and duties that were not extracted in the first place.

### Ask a model too

```python
from lexnext.graph import by_asking

confirm = by_asking(send)  # send(system, prompt) returns the model's reply as text
answer = ask(graph, "What happens if the Supplier delivers late?", confirm=confirm)
```

The model reads the links the rules made and up to 8 more passages for each duty, so it can also find a remedy the rules missed. Each question holds about 2,000 characters of the contract, so do not send them to a model outside your control without permission. Any function from a `BreachLink` to `True`, `False` or `None` works in place of `by_asking`.

### The setup that was measured

A plain yes or no from a general model was not strict enough. `by_deciding` asks a decision model, which gives a share to each answer, and states a consequence only when it is sure enough. It also asks whether the first passage is a duty at all.

```python
from lexnext.graph import LocalDecisions, by_deciding, sort_with
from lexnext.models import open_model

small = open_model("/models/breach-sort")
confirm = by_deciding(LocalDecisions("http://127.0.0.1:8080"), sort=sort_with(small))
```

- **The decision model** is Perplexity's pplx-decider-flash-v1.3 (4 billion parameters, Apache 2.0), run on your own computer by llama.cpp's `llama-server`. The file measured is `pplx-decider-flash-v1.3-Q4_K_M.gguf` from https://huggingface.co/fxoz/pplx-decider-flash-v1.3-GGUF, with SHA-256 `be71648b53548959a995f5a4404264d9edefeab775ff51d3b6a14b3b882c7600`. Start it with `llama-server -m FILE --host 127.0.0.1 --port 8080 -np 1 -c 2048 -b 2048 -ub 2048 --cache-ram 0`. `LocalDecisions` refuses any address outside this computer.
- **The small model** throws out about nine passages in ten before the slow model sees them, and its score counts too. It is Ettin 150M, trained on 4,036 pairs from CUAD contracts (CC BY 4.0) that an AI labelled. It is not published yet. `sort=` takes any function that scores a duty and a passage, and works without one, but neither was measured.

Results on 785 duties from 457 contracts not used for training or tuning, with all settings fixed beforehand. AI readers judged each stated link twice, without knowing that it was a stated one in the larger of the two runs. No lawyer has checked them.

| | Stated | Both readers say right | Arguable | Both say wrong |
|---|---|---|---|---|
| Rules alone, `certain` links (an earlier set, one reading) | 63 | 26 (41%) | 9 | 28 (44%) |
| With both models | 52 | 36 (69%) | 8 | 8 (15%) |

So about one consequence in seven that the models state is still wrong, and most real consequences are missed: in the smaller run it stated 5 of the 31 that both readers called right. An answer with nothing stated never means that nothing follows. The slow model takes about 6 seconds a passage on 4 processor cores.

Five of the eight wrong ones came from lists of default events that had been read as duties. Those are now left out when the list is numbered, which has not been measured again.

When a remedy cannot be tied to a duty it is marked `unlinked` and answers show it as such. Pass `judge=` to `build_graph` to have your own function, such as a language model, choose among the candidate duties.

## How good it is

All labels were made by an AI and no lawyer has checked them. F1 combines how much was found with how much was right, from 0 to 1.

**Real contracts, held back.** 17 public contracts from the project's dataset, which this code was not tuned on. "Given facts" means the duties, dates and sums were already labelled, so it measures the linking alone. "Raw text" includes the extractors as they stood on 23 December 2026.

| Link | Given facts | Raw text |
|---|---|---|
| Who is bound | .78 | .37 |
| Deadline | .85 | .48 |
| Amount | .62 | .19 |
| What follows a breach of one duty | .18 (4 of 28 found, 12 wrong) | .05 |

The rules were changed a little after the first run on this set, using other contracts. The first run gave .76, .85, .62 and .18.

**Breach links on 14 more real contracts, held back and run once.** They were picked at random from CUAD and labelled by AI for this test, with duties and parties given.

| | Before `certain` | Now, stated links only |
|---|---|---|
| Links to one duty that are right | 65% | 79% (65 of 82) |
| Remedies tied to a right duty | 11 of 22 | 8 of 22 |
| Remedies tied to a wrong duty | 17 | 6 |
| Remedies for any breach found | 8 of 25 | 8 of 25 |

Stated links are wrong less often, and most remedies are still missed. Counting the links marked for checking, 11 of 22 are tied to a right duty. On the 14 contracts used to write these rules 98% of stated links were right, so expect new wording to do worse. The other scores on this page were measured before this change.

**Invented contracts, held back.** Six contracts written for this test, given facts, on their first run: who is bound .96, deadline .96, amount 1.00, breach of one duty .51 (precision .94, recall .35). Plainly worded questions were fully answered three times in four; loosely worded ones about one time in sixteen. The misses were then used to improve the rules, so today's higher scores on these files prove nothing.

**Amendments, held back.** 20 real amendments with 149 instructions, on their first run: 77% found, with precision 77%. Operation and target were both right with F1 .59. After the review fixes it is .57, because more unclear instructions are reported and not applied. On 437 ordinary contracts, which amend nothing, it wrongly read a change it would apply in 2. Later, 22 other real contracts were checked by an AI: of 105 changes, 47 were fully right. New wording that ran on into the next instruction and whole sections replaced where only a part changes were the dangerous faults. Both are now fixed for the forms seen there, but have not been checked on fresh amendments. A change to a whole clause is left to a person whenever anything suggests that only a part is meant.

What this means in practice:

- On real contracts, treat a breach link as a pointer to read, not as an answer, even when it is `certain`. Many are missed too.
- From raw text, before clauses for any breach were read on their own, AI judges read 63 `certain` breach links in 63 contracts that were not used to tune anything: 26 right, 9 arguable, 28 wrong. The rules for doubtful links more than halved the number of `certain` links, but did not make the rest reliable. Most errors start with a wrongly read duty or with a remedy for some other failure. That is why those links are not shown as consequences unless something confirms them.
- "Not found" does not mean that the contract is silent. In a test on 32 whole contracts from the original files, an earlier version said "no consequence is stated" or "nothing covers that" for 16 of 31 breach questions where the contract states one. It now says that none was found, and where to look.
- Do not rely on a consolidated text while `problems` has entries.

Known gaps: passive duties that name nobody, remedies in another clause with no reference, a date or condition on the line that introduces a list of changes, and any language but English. Linking takes about 4 seconds for a contract with 800 duties.

To measure again: `tests/graph/score_links.py`, `score_questions.py`, `score_amendments.py`, `score_dataset.py` and `score_end_to_end.py`.
