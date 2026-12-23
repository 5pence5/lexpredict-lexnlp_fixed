# Labelling guide: time in contracts

The annotators quoted each item in a `time` field. In `passages.jsonl` that field is replaced by `start` and `end` (code points).


You get passages cut from real contracts. For each passage list every TIME ITEM, in order of appearance. Work only from this guide and the passage. Quote text verbatim from the passage (you may collapse line breaks/runs of whitespace to one space).

Each item is an object:
{"kind": ..., "time": "<verbatim>", ...}

## kind "period" — a quantity of time ("thirty (30) days", "12 months", "a period of two years", "ten-day", "48 hours", "one (1) Business Day")
- time: just the quantity and unit, incl. any repeated number and day qualifier: "thirty (30) days", "five (5) Business Days", "10 calendar days", "30-day". Leave out "within", "at least", "prior", "a period of". For "10 days'" include no trailing apostrophe.
- amount: number (e.g. 30, 1.5). A range "30 to 60 days" / "thirty (30) or sixty (60) days": one item, amount = the last number and "amount_min" = the first. "a year"/"one year" = 1. Conflicting number and words ("thirty (60) days"): use the digits.
  If the amount is blank/redacted ("[***] days", "___ days"): amount null.
- unit: hour|day|week|month|quarter|year
- day_type: "business" for Business Days/working days/banking days/trading days; "calendar" ONLY if the text says "calendar days" or "consecutive days"; otherwise null (all units).
- relation: how the period is measured from an event or date:
  - "after": runs forward from the trigger ("within 10 days after/of/from/following X", "for 2 years following X", "10 days after X", "X + thirty days have elapsed since", "a period of 12 months beginning on X", "30 days from X")
  - "before": runs back from the trigger ("at least 90 days before X", "30 days prior to X", "the 12 months preceding X", "60 days in advance of X")
  - "notice": length of advance notice where the text does not name another event the notice precedes ("upon 30 days' prior written notice", "thirty (30) days written notice", "on 60 days notice", "give 10 days' advance notice"). If it says "30 days' notice prior to X" or "written notice at least 30 days before X", use "before" with trigger X.
  - "none": not tied to an event in the passage ("a term of five years", "for successive one-year periods", "net 30 days", "the 30-day cure period", "no more than 5 days per month", "every 6 months")
- limit: for relation after/before/notice only: "max" = no more than / within / not later than N after; "min" = at least / not less than / no earlier than N; "exact" = simply N ("on the date 30 days after", "for 2 years following", "30 days prior written notice", "30 days prior to"). Judge by the wording attached to the quantity itself, not legal effect. "within 30 days prior to X" is "max". "no later than 30 days before X" is "min" (the gap must be at least 30 days). "not more than 60 nor less than 30 days before X": range (amount_min 30, amount 60), limit "range".
- trigger: verbatim text of the event or date the period is measured from. null for relation "none". 
  - Take the whole noun phrase or clause that identifies the event, without the connecting word (after, of, from, prior to) and without a trailing comma/clause that resumes the sentence. "within 10 days after receipt of written notice from the Licensor, the Licensee shall" → "receipt of written notice from the Licensor". "within 30 days after the end of each calendar quarter" → "the end of each calendar quarter". "10 days after it receives the invoice" → "it receives the invoice".
  - Include 'of/from/by/to' phrases that belong to the event; exclude relative clauses after a comma and exclude material about what must be done.
  - "10 days thereafter" → trigger "thereafter". "such date"/"such notice" → that phrase as written.
  - For "notice": the notice noun phrase after the quantity, as "written notice", "prior written notice to the other party", "notice of such breach".
  - The trigger may come before the quantity: "following X, Licensor shall have 10 days to cure" → 10 days, after, trigger X, max. "if the breach is not cured within 30 days" → no trigger named with the quantity: relation "none"? NO: mark relation "after", trigger null ("implicit": true), limit max. Use implicit only when a limit runs from something the wording leaves unsaid.
  - Alternatives "the earlier of 10 days after A or 5 days after B": two items.  "within 10 days after the later of (a) X and (b) Y": one item, trigger = "the later of (a) X and (b) Y".
- each: true if the trigger recurs ("each calendar quarter", "any fiscal year end", "every month"), else omit. Only for "each/every/per"-type wording, incl. "calendar month-end" plural meaning every one. Not "any breach".

## kind "event" — a deadline set by an event or date, no quantity, using one of these cues:
  - prompt cues: promptly, immediately, forthwith, "as soon as practicable/possible/reasonably practicable", "without (undue/unreasonable) delay" — ONLY when linked to a named event (promptly after X, immediately upon X, immediately following X). time = the cue with connecting word ("promptly after", "immediately upon"). limit "prompt".
  - deadline cues: "no later than X", "not later than X", "on or before X", "by X", "on or prior to X" where X is an event, date or recurring day. time = cue words ("no later than"). limit "max". relation: "after" for prompt cues, "by" for deadline cues.
  trigger: as above. ("by" meaning agency, "by reason of", is not a deadline. Bare "prior to X", "upon X", "until X" with no cue above: skip.)
  If the deadline cue is followed by a quantity ("no later than 10 days after X"): only the "period" item.

## kind "date" — an absolute calendar date: "January 1, 2020", "the 5th day of March, 1999", "12/31/2010", "March 2004", "December 31" (no year)
- time: verbatim. iso: "2020-01-01", "2004-03" (no day), "--12-31" (no year). Blank parts: use null for iso ("____ day of June, 2001" → null).
- Skip bare years ("in 2005", "calendar 2005").

## kind "recurring" — a repeated time not already covered: "monthly", "each calendar quarter", "annually", "every six months", "the first day of each month", "per year", "on the 15th of each month", "semi-annual"
- time: verbatim full phrase incl. the day part ("the first (1st) day of each month"). freq: hour|day|week|month|quarter|year; interval: number (every six months → month, 6; semi-annually → month, 6; biweekly → week, 2; quarterly → quarter, 1).
- Also list it when it is inside a trigger ("the end of each calendar quarter" → item "each calendar quarter"; for "the last day of each month", the full phrase).
- "every six months": only "recurring", not also a period. "per annum" interest rates count (year,1). "one per week" → "per week". Skip product or defined names ("Monthly Report", "Annual Fee").

Ignore: ages, warranty names, bare "day"/"time" words, defined-term names like "the Notice Period", form footers/headers/source lines (e.g. "Source: ACME, 10-K, 3/1/2004"), and quantities cut off by the passage edge.

Output: one JSON object per line: {"id": "<passage id>", "items": [...]} — one line for EVERY passage, items [] if none. Must parse as JSON.

# Additions (v1.1) — these settle the unclear cases and win over v1
1. Ordinals counted from an event ("the third (3rd) Business Day after X", "the tenth day following X") are "period" items: time = "third (3rd) Business Day", amount 3, limit "exact"; with "by / no later than / on or before the ..." limit is "max" for after and "min" for before. "first Business Day following X" = 1. "the next Business Day", "the last Business Day prior to" and "second anniversary" (no counted unit): skip.
2. Prompt cues count only when directly attached to the event: "promptly after X", "immediately upon X", "immediately when X", "promptly thereafter", "as soon thereafter as practicable" (trigger "thereafter"). Skip split ones ("Upon X, Y shall immediately ..."; "promptly notify ... if X"). "immediately prior to/preceding": skip. A pure state description still counts if the wording matches.
3. A date or recurring day used as a trigger or after a deadline cue is ALSO listed as its own "date"/"recurring" item.
4. Leading windows ("the first 90 days of the Term") = relation "none".
5. "the preceding three months", "the following three months" with no event named = before/after, trigger null, implicit, "exact". "days past due / overdue" = after, null, implicit, with the limit from the wording.
6. "after twelve months following X", "until/unless N have elapsed since X" = limit "min". "more than N after" = "min". "less than N notice" = "max".
7. Cure or response periods: give the trigger when the SAME sentence names the starting event in an "after / following / upon / from / on receipt of X" phrase or an "If X, the party has N days to" clause whose event plainly starts the clock (trigger = that event's phrase or clause, without "if"); otherwise null and implicit.
8. "recurring" includes generic adjectives ("annual minimum" → "annual", "monthly billings" → "monthly", "daily quantity" → "daily", "on an annual basis" → "annual"), every mention, and "in any calendar year", "a week" in "five days a week", "each Contract Year" (year). Skip capitalised names ("Annual Fee").
   "the first day of the month", "the tenth day of the subsequent month" = recurring, month, full phrase. Lists of evenly spaced months ("first day of January, April, July and October") = recurring with that spacing (month 3 is written quarter 1); uneven lists = year 1.
9. "a twelve-month period beginning not later than X": period relation "none" plus event "not later than" X.
10. No visible unit ("[***] period"): skip.
