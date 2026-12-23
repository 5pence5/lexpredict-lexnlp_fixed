# Labelling guide: definitions, conditions, constraints in contract passages

Label only from the passage text. Do not look at any extraction library or its source.
Read each passage line by line and be exhaustive: missing items matter as much as wrong ones.
Write one JSON file: {"<passage id>": {"definitions": [...], "conditions": [...], "constraints": [...]}, ...} with every passage id present.
All snippets must be copied exactly from the passage (same line breaks, spaces, quote characters, typos).
"at" is an exact snippet that occurs ONCE in the passage and BEGINS with the item (for a definition: begins with the first
letter of the term, after any quote mark; for others: begins with the cue). Extend it until it is unique.
Spans are given by "from" and "to": exact snippets (3-8 words, or the whole span if shorter). The span starts where "from"
starts and ends where "to" ends. Both are searched after the item's position, unless noted otherwise.

## definitions
Every place where the passage gives a meaning or a short name to a term.
{"term": exact term without quotes, "at": ..., "kind": "means"|"reference"|"inline", "meaning_from": ..., "meaning_to": ...}
- means: X means / shall mean / includes / is defined as / refers to / "X": ... The meaning runs from after the operator
  to the end of the whole definition, with sub-items and provisos that belong to it, without the final full stop or semicolon.
- reference: X has the meaning set forth in / as defined in Section 2 or another agreement. The meaning is the source ("Section 2.1 of the Loan Agreement").
- inline: a label given to the phrase before it: (the "Company"), ("SEC"), (FDA), hereinafter called "X", each a "Party".
  The meaning is the noun phrase that is named; its from/to are searched BEFORE the item. Use null for both if it is not in the passage.
- Several terms defined together ("A" or "B"; collectively the "Parties") are separate items.
- An unquoted term counts when the text really defines it ("Affiliate means any entity ..."; "(hereinafter the Company)").
- Not definitions: ordinary use of a defined term, "This Agreement includes all exhibits", stock tickers, headings, quoted titles of documents
  or marks which are not used as a label, "including".

## conditions
Every cue that makes a duty, right or statement depend on something, or takes something out of it, or overrides something.
{"cue": exact cue words, "at": ..., "type": "condition"|"exception"|"override"|"temporal", "clause_from":..., "clause_to":...}
- condition: if, when/where/whenever (only when conditional), in the event (that/of), provided that, subject to, so long as, upon (only when it is a
  triggering event: "upon termination"), to the extent, conditioned on, assuming, in case.
- exception: unless, except (as/that/for/to the extent), other than, excluding, save, "provided that ... shall not" stays condition.
- override: notwithstanding, without limiting, without prejudice to, regardless of.
- temporal: until, as soon as, while, during (only when it bounds a duty or right).
- Not: "where"/"when" that only describes a place or time ("the premises where the goods are stored"), "subject to" meaning exposed to is still labelled.
- cue: the full cue ("provided, however, that", "in the event that", "except as").
- The clause is what follows the cue: the condition itself, up to the end of that clause (before the main clause resumes), without the closing comma or full stop.

## constraints
Every limit on a quantity, time or value.
{"cue": exact cue words, "at":..., "op": ">="|"<="|">"|"<"|"==", "value": exact text of the limit, "value_type": "duration"|"money"|"percent"|"date"|"number"|"event"|"other"}
- at least, not less than, minimum of -> ">=". no more than, not exceed, up to, maximum of, within (time), no later than -> "<=".
  more than, exceeding, after -> ">". less than, before, prior to -> "<".
- "within thirty (30) days after receipt": one item, cue "within", op "<=", value "thirty (30) days". Do not add another for "after".
- "at least 10 days prior to the Closing": one item, cue "at least", value "10 days". Do not add another for "prior to".
- "prior to the Closing" alone: value "the Closing", value_type "event", op "<". Likewise "after the Effective Date": ">" event.
- postposed cues count too: "ten or more" (cue "or more", op ">=", value "ten").
- For a cue after its value, value is searched on both sides. Not limits: "within the Territory", "within its control", "thereafter", "after-tax".
