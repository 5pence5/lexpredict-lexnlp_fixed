# Deadlines

Finds the time in a contract written in English, ties each deadline to the event that starts it, and works out the date when enough is known. Rules only: no model, no dependencies, the same answer every time.

```python
import lexnext

text = "The Licensee shall cure the breach within ten (10) Business Days after receipt of notice."
(deadline,) = lexnext.extract(text, locale="en", kinds={"deadline"}).extractions
deadline.value.relation, deadline.value.limit  # ("after", "max")
deadline.value.offset  # DurationValue(count=Decimal("10"), unit="day", business=True)
deadline.value.event, deadline.value.role  # ("receipt", "cure")
(trigger,) = deadline.parts_of("trigger")
text[trigger.start : trigger.end]  # "receipt of notice"
```

## What it finds

| Kind | Example |
|---|---|
| `deadline` | "within 10 days after receipt", "on 30 days' notice", "no later than the Closing", "promptly after a breach" |
| `period.lookback` | "fees paid in the 12 months before the claim": it measures something and is not a deadline |
| `period.event` | "during the Term", "until the Closing", "upon completion of the works": a time tied to an event with no amount. It is no deadline and `timeline` leaves it out. The value is an `EventPeriod` with `relation` `during`, `until`, `from`, `after`, `upon` or `during_and_after` |
| `duration` | "thirty (30) days", "six to nine months", "1 year and 6 months" |
| `recurrence` | "each calendar quarter", "the first day of each month", "twice a year". In "the annual funding agreement" the word only describes something and the attribute `role` is `name` |
| `date`, `date.effective` | "5th day of March, 2020", "15-Mar-2021", and "14^(th) day of October, 2014", as raised letters come out of a web page. The start of the contract is `date.effective` when it is not the day the contract is made: "shall come into force on 1 May 2020", "the term shall commence on ..." |
| `date.agreement` | The day the contract is made or dated: "THIS DEED is made on 17 December 2004", "entered into as of June 2, 2009". The attribute `effective` is true when it also starts that day. A date in the heading, or beside "Executed this" at the end when the start has none, counts too. `timeline` uses it for "the date hereof" |
| `date.signature` | A day on which somebody signed: "Date: 1/26/2020" beside a signature, "Done at Havana, this 29th day of April 2016", a digital signature's stamp, a notary's day, the date of a letter that greets its reader or is part of an exchange of notes. "Executed as of 1 May" is not one. A day that is also `date.agreement` or `date.effective` is returned under both kinds. A blank line is not returned |
| `calendar.business_day` | the contract's definition of Business Day, matched to a holiday calendar |
| `calendar.roll` | "if it is not a Business Day, the next Business Day" |

A deadline has a link of kind `anchored_to` to the date in the contract that it starts from, when there is exactly one: in its own words, or through a defined term such as "Effective Date".

Dates in the page footers of filings ("ACME INC, 10-K, 3/30/2020") are left out on purpose: they are not part of the contract. Lines that a printer or a web page added ("Printed from www.example.org on 4 Feb 2031 Page 12", "Page last updated 3 March 2030", "Page 3 of 9") are skipped too. A deadline that goes on over such a line keeps its event, but its position in the text spans the line.

Times in drafting notes, in sample forms under the heading "Example" and in quotations of what somebody wrote in the past are no deadlines. A date in a sample form has the attribute `example`. A date in another calendar has no value, and the attribute `calendar` names it. "4% per annum" is a rate, "annual leave" a kind of leave and "hourly paid staff" a kind of staff, so none of them is a `recurrence`. The labels count them, which costs 1.4 to 1.5 points on repeated times (92.5 in the tuning half, 95.5 in the test half) with version 1.18.0; all other figures stay the same. Where words and figures differ ("sixty (6) days"), both the duration and the deadline have the attribute `words_say`.

A blank in a template still gives a deadline, without an `offset`: "within [XX days] of becoming aware", "for [insert number] years from the date of this Agreement". "At 60, 90 and 120 days after X" gives three deadlines.

`calendar.business_day` has `notes` on what its calendars leave out. Only a definition without notes is matched fully.

`limit` is about the gap between the event and the deadline. "No later than 30 days **before** X" leaves at least 30 days, so it is `min`.

`deadline` values carry a `role`, which is `payment` when the act nearest to the time is paying.
"Monthly in arrears", "on the usual quarter days" and "at the Closing" have no length, so they stay
`recurrence` or `period.event`, with the attribute `role` set to `payment` where they say when money is
paid. The role does not say which payment: a refund and the main price look the same here.
A template's "[30] [60] OR [90] days" has no value, and its attribute `choices` lists the numbers.

## Dates

```python
from datetime import date
from lexnext.extractors.deadlines.timeline import timeline

for entry in timeline(contract, {"receipt of the invoice": date(2026, 5, 1)}):
    print(entry.meaning, entry.due.date if entry.due else entry.missing)
```

- It uses the contract's own Business Day definition, its clause for days that are not Business Days, and its defined dates. You can pass a `calendar` or `roll` to replace them.
- A written date can set a particular day (“delivery is due on 1 June 2028”), a last day (“deliver by 2028-06-01”) or a first allowed day (“shall not deliver before 1 June 2028”). In the last case `meaning` is `earliest`. A positive duty to deliver *before* June 1 sets May 31 as the last day. A choice such as “by June 1 or by June 5” needs review.
- A written time such as “by 5 pm UTC on 1 June 2028” gives a `datetime`. UTC, GMT and explicit offsets like UTC+05:30 are supported. A time without a zone stays local with a warning. A named local zone, “midnight”, or a strict cutoff such as “before 5 pm” needs review. The portfolio calendar lists whole days, so check the time in the source.
- A deadline can start from another one: "five days after the expiration of 60 days following the Effective Date".
- In “more than one month and less than three months before 31 December 2028”, the two month counts give 30 November and 30 September. Both days are excluded. The first allowed day is 1 October and the last is 29 November. “At least” and “at most” include the stated distances. A mixture such as 30 business days and 45 calendar days, or conflicting limits, calls for review.
- A deadline keeps the stated counts. The attributes `lower_open` and `upper_open` mark a strict minimum and maximum distance respectively. The corresponding duration range records the same exclusions in `low_inclusive` and `high_inclusive`.
- “30 or 60 days after closing” offers a choice of lengths. The deadline has no single offset. The timeline leaves the date unset with `missing_code="choice"`. “30 to 60 days” instead gives both ends of a window.
- Include the deciding words when supplying an event such as "the merger or the sale, whichever occurs first". A date supplied for "whichever is later" cannot start that clock. Different dates supplied for the same event under names like "Closing" and "the Closing" leave a conflict for review.
- Where a period states both dates, such as "12 months from July 1, 2026 to June 30, 2027", the start is the trigger and the written end is the due date. Check the steps for first-day counting and the doubts for a length that does not agree with those dates.
- Give a `datetime` for hours, minutes or seconds. The reader counts “1 hour and 30 minutes” as 90 minutes. A time zone lets the count follow elapsed time across a clock change. For example, 24 hours after 1:30 a.m. on the New York spring change is 2:30 a.m. the next day. Use `fold=1` for the second occurrence of a repeated hour. A local time skipped by a clock change needs correction. Calendar days still count from the local date.
- It works out the end of the contract's own term ("begin on the Effective Date and continue for three years"), so that "60 days before the expiration of the Initial Term" gets a date. That assumes no renewal and no early end, and says so.
- Every date comes with its `steps` and `assumptions`. Those that may be wrong for this contract are also in `doubts`: a holiday calendar that is missing, a notice that counts as given later than it was sent, a term that can be read as ending on either of two days. `entry.certain` is true only for a date without doubts.
- When something is missing, the entry says what in `missing`, with a fixed `missing_code` such as `event_date`, and gives no date.
- A limit counted in hours needs an event `datetime`. The result keeps the time zone if you give one. For whole days, the count uses the event's own calendar date.
- Repeating deadlines need a `window`. Both dates are inclusive. Each datetime uses its local calendar day. The report goes back or forward to find the events that can give a due date inside it. For example, a 2026 report on payments due three years after each quarter end uses the four quarter ends of 2023. For a range, `due` is the later date and `window_start` gives the earlier one. Several deadlines can fall on the same day.

Built-in calendars: `US-FEDERAL`, `US-FED`, `US-NYSE`, `US-NY`, `GB-ENG`, `GB-SCT`, `GB-NIR`, `EU-TARGET`, `CA-ON`, `DE` and `WEEKENDS`. `joint` combines them, and `from_dates` or `from_holidays_package` adds others. They are checked for 1995 to 2040, and a date outside those years carries a note.

**This is arithmetic, not legal advice.** Courts, statutes and the rest of the contract can change how time is counted.

### With a trained model

`finds.read_finds(text, finds)` takes time limits that a model has marked in the text and returns the results above. The model says where the time limit and its event are; the amount, the direction and the limit are still read from the words by the rules. No model comes with this package, and none is needed for `extract`.

### The contract's own date, with a local model

A contract holds many dates, and rules often cannot tell which one is its own. `read_contract_date` lets a language model choose. The rules find the dates near the start and the end, and the model answers with a number from that list, or none. So the date always stands in the text.

```python
from lexnext.ai import Ollama
from lexnext.extractors.deadlines.ai_date import read_contract_date

found = read_contract_date(text, model=Ollama("gemma4:e4b"))
if found:
    print(found.value, found.role, text[found.start : found.end])  # role: "made" or "starts"
```

`date_request(text)` shows what would be sent. Nothing runs unless you call this, and a model on another machine must be named first (see [`lexnext.ai`](../../ai/README.md)).

Measured with Gemma 4 E4B (4-bit, llama.cpp) on contracts from six countries. The labels were made by AI and no person has checked them, so this is agreement, not accuracy. "Rules" take the first `date.effective` of this package, or else the first date in the opening 1,500 characters, which did better than `date.effective` alone.

| | Has a date: right | Wrong | Missed | Has none: rightly none | Date given anyway |
|---|--:|--:|--:|--:|--:|
| 35 contracts not used for the prompt: rules | 12 of 18 | 3 | 3 | 15 of 17 | 2 |
| The same: model | **15** | 0 | 3 | 15 | 2 |
| 35 kept back, scored once: rules | 9 of 17 | 7 | 1 | 13 of 18 | 5 |
| The same: model | **13** | 1 | 3 | 15 | 3 |

The gain is mostly in fewer wrong dates. When the model answers none, do not fall back on the rules: in the first set they still gave a date for four such contracts, and it was wrong each time. The model's one "wrong" date is the right day written in another place. It took 5 to 6 seconds a contract on four cores of a cloud server and up to 8 GB of memory. Expect about 20 seconds on a laptop, whose processor usually lacks the server's special instructions (AMX). [Money terms](../money/README.md#more-caps-with-a-local-model) gives settings that need less memory.

A date with a blank ("this __ day of May 2021") is not in the list when it has no year, and only the first 6,000 and last 2,500 characters are read.

## How good it is

440 passages from CUAD contracts. The labels were written by an AI and no person has checked them, so this is **agreement with AI labels, not accuracy**. F1, in percent:

| | Tuning half | Test half |
|---|---|---|
| Deadline with a length ("10 days after X"): found | 98.5 | **94.9** |
| ... with the right length, direction, limit and event | 96.6 | **90.2** |
| Deadline without a length ("promptly after X"): fully right | 94.7 | 74.1 (only 26 examples) |
| Dates | 98.9 | 96.7 |
| Repeating times | 94.0 | 96.9 |

The tuning half is current. The test half was not measured again after `period.event`, blanks and lists of periods were added. It was measured four times, totals only, the last time with the same result as the third: before two independent reviews (88.3 for fully right), after their findings were fixed (89.8), and after the check of due dates below. The 95% interval is about 85 to 94. The event counts as right when it shares at least half its words with the label; with exactly the same words the figure is 85.5.

### Signature dates

90 contracts that nobody had tuned on (50 US filings, 40 UK documents, half of them treaties), labelled by two AI readers apart. This is agreement with AI labels, not accuracy. The rules before 1.15.0 returned no signature dates. The first version of this reader, scored once, found 50 of the 67 (95% range 59 to 88%), and 51 of the 54 it returned were right. The mistakes were then used to improve it, so its score of 60 of 67 on the same contracts is not a fair one.

Version 1.16.0 added dates at the top of letters, "is executed on 1 May" in the opening words and dates split across table cells. It was scored once on 128 other contracts (100 US filings, 28 UK documents), labelled the same way. Of 50 signature dates, 1.15.0 found 42 and 1.16.0 found 46 (95% range 82 to 98%). Of the dates returned, 42 of 45 and 46 of 49 were right (85 to 100%). The step from 42 to 46 rests on few dates. With contract facts model 2.0.0 the old version was right in 46 of 61 and the new one in 46 of 51. Afterwards two of the wrong dates were fixed.

It still misses a page signed "as of" a day, "Negotiated at Berlin on 1 May" before a notary, and the label "Time:". It does not say who signed on each date: a trial of that named the wrong person too often.

### Due dates

Two AI readers, separately and without this code, worked out due dates from the words of real CUAD contracts, tuning half only. The days of the events were invented, and chosen to be tricky: month ends, holidays, notices that count as received later. **No person has checked the readers.** They agreed with each other on 219 of 220 dates.

| | First 127 deadlines | 93 fresh ones, first run |
|---|---|---|
| Same date as the readers | 66 | **65** |
| Another date | 24 | 6 |
| No date | 37 | 22 |

The first set was used to find and fix faults, so only the second is a fair measure. `entry.certain` was true for 61 of its 71 dates that were given: 60 of those 61 agree with the readers. After the second set's faults were fixed as well, 72 of its 93 agree, which is no longer a fair measure.

    python scripts/score_deadlines.py

## Known limits

- "Before June 15", "prior to X" and "upon X" without a length are not reported as deadlines.
- The later or earlier of several events is recognised, but no date is worked out for it.
- "Three months and 10 days" is one duration without a single count, so it gets no date.
- 03/04/2020 is read as the other dates in the document show, then by locale. Plain `en` is read as American, and the other reading is kept.
- Contract years and fiscal years are not turned into dates.
- Some deadlines get no date because the event stands in an earlier sentence, or is not named.
- "A period not to exceed 12 months from the request" is read forward, even when it is about the past.
- Holidays of places without a built-in calendar are left out, and the result says so.
