# ruff: noqa: D103, E501
"""Original contract wording for the synthetic PDF benchmark (written for this project, MIT).

Mini-notation used in the strings:
  [a|b|c]  one alternative is picked        {C} {S}  the two parties' defined terms
  {X}      cross reference to a clause      {N}      number of days, e.g. "thirty (30)"
  {M}      amount of money                  {D}      date          {P}  percentage
A clause is (title, text, items, tail); an item is a string or (text, [sub-items]).
"""

from __future__ import annotations

type Item = str | tuple[str, list[Item]]
Clause = tuple[str, str, list[Item], str]
Topic = tuple[str, list[Clause]]


def c(title: str, text: str, items: list[Item] | None = None, tail: str = "") -> Clause:
    return (title, text, items or [], tail)


# --------------------------------------------------------------------------- dev wording
BANK_DEV: list[Topic] = [
    (
        "Supply of the Services",
        [
            c(
                "Engagement",
                "The {C} appoints the {S} to provide the Services from the Start Date, and the {S} accepts that appointment on the terms of this Agreement. [No other terms, whether printed on an order form or implied by trade custom, apply to the Services.|Terms printed on any order, invoice or acknowledgement have no effect.]",
            ),
            c(
                "Standard of performance",
                "The {S} shall perform the Services:",
                [
                    "with the care and skill to be expected of [an experienced|a well-run] provider of similar services;",
                    "using people who are suitably trained, supervised and, where the law requires it, licensed;",
                    (
                        "in line with:",
                        [
                            "the Service Description;",
                            "the Security Policy, as updated under {X}; and",
                            "every law that applies to the {S}'s business; and",
                        ],
                    ),
                    "so as not to disrupt the {C}'s day-to-day operations more than is reasonably necessary.",
                ],
                "If two of these requirements conflict, the {S} shall tell the {C} and follow the stricter one until the {C} decides otherwise.",
            ),
            c(
                "Key dates",
                "The {S} shall meet each date marked as critical in the Implementation Plan. If it becomes likely that a critical date will be missed, the {S} shall notify the {C} within {N} days, explain the cause and propose a recovery plan. Acceptance of a recovery plan does not waive any right the {C} has under {X}.",
            ),
            c(
                "Changes",
                "Either party may ask for a change to the Services by sending a written change request. No change binds the parties until a change note has been signed by both of them, and the {S} shall continue to perform the unchanged Services in the meantime. [Work done before signature is at the {S}'s own risk and expense.|The {S} may not charge for preparing a change note.]",
            ),
            c(
                "Non-exclusivity",
                "Nothing in this Agreement stops the {C} from buying [similar|comparable] services from a third-party supplier or from carrying them out in-house.",
            ),
        ],
    ),
    (
        "Charges and Payment",
        [
            c(
                "Charges",
                "The {C} shall pay the Charges set out in {SCH}. Unless that Schedule says otherwise, the Charges are fixed for the Initial Term and include all travel, subsistence and out-of-pocket costs.",
            ),
            c(
                "Invoices",
                "The {S} shall invoice the {C} monthly in arrears. Each invoice must:",
                [
                    "quote the purchase order number;",
                    "show the period to which it relates and the Services supplied in that period;",
                    "separate out any [sales tax|value added tax] that is payable; and",
                    "be sent to the address given in {X}.",
                ],
            ),
            c(
                "Time for payment",
                "The {C} shall pay each properly rendered and undisputed invoice within {N} days of receiving it. Payment does not amount to acceptance of the Services or to a waiver of any claim.",
            ),
            c(
                "Disputed sums",
                "If the {C} disputes an invoice in good faith it shall pay the undisputed part and give the {S} written reasons for withholding the rest. The parties shall try to settle the dispute under {X}, and any sum then found to be due must be paid within {N} days of the settlement.",
            ),
            c(
                "Late payment",
                "Interest accrues on overdue sums from the due date until payment at {P} per cent a year above the base lending rate of the {S}'s principal bank, compounded [quarterly|annually]. The parties agree that this is a [substantial|fair and adequate] remedy for late payment.",
            ),
            c(
                "Set-off",
                "The {C} may set off against the Charges any sum that the {S} owes it under this Agreement, provided that it gives at least {N} days' notice showing how the sum has been worked out.",
            ),
        ],
    ),
    (
        "Confidentiality",
        [
            c(
                "Duty of confidence",
                "Each party shall keep the other's Confidential Information secret, use it only to perform or enforce this Agreement, and protect it with at least the same degree of care that it applies to its own commercially sensitive information.",
            ),
            c(
                "Permitted disclosure",
                "A party may disclose Confidential Information:",
                [
                    (
                        "to those of its:",
                        [
                            "employees and officers;",
                            "professional advisers, auditors and insurers; and",
                            "approved subcontractors,",
                        ],
                    ),
                    "to the extent that a court, regulator or stock exchange with authority over it so requires; and",
                    "with the prior written consent of the party to whom the information belongs.",
                ],
                "The disclosing party is answerable for any onward disclosure by a person who receives information under this provision.",
            ),
            c(
                "Exclusions",
                "The obligations in this [clause|provision] do not apply to information that is or becomes public other than through a breach, that was already lawfully known to the recipient, or that the recipient develops independently without reference to the other party's Confidential Information.",
            ),
            c(
                "Return of materials",
                "On expiry or termination, or sooner on request, each party shall return or securely destroy the other's Confidential Information, except for one archive copy kept solely for record-keeping. That copy stays subject to {X} for as long as it is held.",
            ),
            c(
                "Duration",
                "The duties in this [clause|provision] last for five years after this Agreement ends, save that trade secrets remain protected for as long as they retain that character.",
            ),
        ],
    ),
    (
        "Data Protection",
        [
            c(
                "Roles",
                "To the extent that the {S} handles Personal Data for the {C}, the {C} is the controller and the {S} is the processor. [The subject matter, nature and purpose of the processing are described in the Data Annex.|The particulars of processing appear in the Data Annex.]",
            ),
            c(
                "Processor duties",
                "The {S} shall:",
                [
                    "process Personal Data only on the {C}'s documented instructions;",
                    "ensure that everyone with access to Personal Data is bound by a duty of confidence;",
                    (
                        "maintain [appropriate|proportionate] safeguards, including:",
                        [
                            "encryption of portable devices;",
                            "role-based access controls; and",
                            "an annual penetration test;",
                        ],
                    ),
                    "assist the {C}, at the {C}'s reasonable cost, to respond to requests from individuals; and",
                    "delete or return all Personal Data when the Services come to an end.",
                ],
            ),
            c(
                "Incidents",
                "The {S} shall tell the {C} without undue delay, and in any case within forty-eight hours, after becoming aware of a Personal Data breach. The notice must describe the likely consequences and the steps taken or proposed to contain the breach.",
            ),
            c(
                "Sub-processors",
                "The {S} shall not engage a sub-processor without the {C}'s prior written authorisation and remains fully liable for each sub-processor's acts and omissions as though they were its own.",
            ),
            c(
                "International transfers",
                "Personal Data must not be moved outside the Territory unless the transfer mechanism described in {X} is in place and the {C} has approved it in writing.",
            ),
        ],
    ),
    (
        "Intellectual Property",
        [
            c(
                "Background rights",
                "Each party keeps ownership of all Intellectual Property that it owned before the Start Date or that it develops independently of this Agreement.",
            ),
            c(
                "Deliverables",
                "All Intellectual Property in the Deliverables [vests in|belongs to] the {C} on creation. The {S} assigns those rights to the {C} with full title guarantee, by way of present assignment of future rights where necessary, free from encumbrances.",
            ),
            c(
                "Licence back",
                "The {C} grants the {S} a non-exclusive, royalty-free licence to use the Deliverables for the sole purpose of providing the Services. The licence ends automatically on termination and may not be sub-licensed except to a subcontractor approved under {X}.",
            ),
            c(
                "Infringement claims",
                "If a third party alleges that the Services infringe its rights, the {S} shall at its own cost:",
                [
                    "obtain for the {C} the right to continue using the affected item;",
                    "modify or replace the item so that it no longer infringes, without loss of functionality; or",
                    "if neither of those options is commercially practicable, refund the Charges paid for the item.",
                ],
            ),
            c(
                "Moral rights",
                "The {S} shall procure that every individual who contributes to a Deliverable waives, as far as the law allows, any moral right in it.",
            ),
        ],
    ),
    (
        "Warranties",
        [
            c(
                "Mutual warranties",
                "Each party warrants to the other that:",
                [
                    "it is duly formed and validly existing under the laws of the place in which it is established;",
                    "it has the power and authority to enter into and perform this Agreement; and",
                    "doing so will not put it in breach of any other agreement or court order by which it is bound.",
                ],
            ),
            c(
                "Supplier warranties",
                "The {S} warrants that the Services will conform in all material respects with the Service Description for ninety days after delivery, and that no Deliverable will contain any virus, time-lock or other malicious code when handed over.",
            ),
            c(
                "Remedy",
                "If the Services do not meet a warranty in this [clause|provision], the {S} shall re-perform them promptly and free of charge. If re-performance does not cure the defect within {N} days, the {C} may obtain a pro-rata refund and exercise its rights under {X}.",
            ),
            c(
                "Disclaimer",
                "Except as set out in this Agreement, all warranties, conditions and other terms implied by statute, common law or course of dealing are excluded to the fullest extent permitted by law.",
            ),
        ],
    ),
    (
        "Limitation of Liability",
        [
            c(
                "Liability not limited",
                "Nothing in this Agreement limits or excludes a party's liability for:",
                [
                    "death or personal injury caused by its negligence;",
                    "fraud or fraudulent misrepresentation; or",
                    "any other liability that cannot lawfully be limited or excluded.",
                ],
            ),
            c(
                "Excluded loss",
                "Subject to {X}, neither party is liable to the other for loss of profit, loss of anticipated savings, loss of goodwill or any indirect or consequential loss, [however it arises|whether or not that loss was foreseeable].",
            ),
            c(
                "Cap",
                "Subject to {X}, each party's total liability in any Contract Year, whether in contract, tort (including negligence), breach of statutory duty or otherwise, shall not exceed the greater of {M} and {P} per cent of the Charges paid or payable in that Contract Year.",
            ),
            c(
                "Apportionment",
                "Where both parties have contributed to a loss, the liability of each is reduced to the extent that the act or omission of the other caused or increased it. A party that claims compensation must take reasonable steps to mitigate its loss.",
            ),
        ],
    ),
    (
        "Term and Termination",
        [
            c(
                "Term",
                "This Agreement begins on the Start Date and continues for the Initial Term. It then renews for successive periods of twelve months unless either party gives at least {N} days' written notice before the end of the current period.",
            ),
            c(
                "Termination for cause",
                "Either party may end this Agreement with immediate effect by written notice if the other:",
                [
                    "commits a material breach that cannot be put right;",
                    "commits a material breach that can be put right but fails to do so within {N} days of a notice requiring it;",
                    (
                        "suffers an Insolvency Event, which means that the other party:",
                        [
                            "is unable to pay its debts as they fall due;",
                            "enters into an arrangement with its creditors generally; or",
                            "has a receiver, administrator or trustee appointed over any of its assets; or",
                        ],
                    ),
                    "undergoes a change of control to which the first party has not consented.",
                ],
            ),
            c(
                "Termination for convenience",
                "The {C} may end this Agreement at any time after the first anniversary of the Start Date by giving the {S} at least {N} days' written notice and paying the Charges for Services properly performed up to the termination date.",
            ),
            c(
                "Consequences",
                "On termination the {S} shall hand over all work in progress, return the {C}'s property and give such hand-over assistance as the {C} reasonably requests for up to {N} days. Accrued rights survive, as do {X} and any other provision meant to have continuing effect.",
            ),
        ],
    ),
    (
        "Insurance",
        [
            c(
                "Required cover",
                "Throughout the Term and for six years afterwards the {S} shall maintain, with a reputable insurer:",
                [
                    "professional indemnity insurance of at least {M} for each claim;",
                    "public liability insurance of at least {M} for each occurrence; and",
                    "employer's liability insurance of not less than the amount required by law.",
                ],
            ),
            c(
                "Evidence",
                "The {S} shall produce a broker's letter or certificate confirming that cover is in force within {N} days of a request, and shall not do anything that would entitle an insurer to avoid a policy.",
            ),
            c(
                "Shortfall",
                "If the {S} fails to maintain the cover required by {X}, the {C} may arrange it and recover the premium from the {S} as a debt.",
            ),
        ],
    ),
    (
        "Dispute Resolution",
        [
            c(
                "Escalation",
                "If a dispute arises, either party may refer it in writing to the parties' contract managers. If they cannot settle it within {N} days it passes to a [director|senior executive] of each party, who shall meet at least once in a good-faith effort to resolve it.",
            ),
            c(
                "Mediation",
                "A dispute that is not settled under {X} shall be put to mediation before a mediator agreed by the parties or, failing agreement, nominated by the Centre. The mediator's fees are shared equally.",
            ),
            c(
                "Court proceedings",
                "Neither party may start court proceedings until the steps above have been followed, except to seek urgent injunctive relief or to stop a limitation period from running out.",
            ),
            c(
                "Continued performance",
                "The parties shall go on performing their obligations while a dispute is being resolved.",
            ),
        ],
    ),
    (
        "Personnel and Subcontracting",
        [
            c(
                "Key personnel",
                "The {S} shall not remove or replace any of the Key Personnel without the {C}'s consent, except in cases of resignation, long-term illness or gross misconduct. A replacement must have at least equivalent experience.",
            ),
            c(
                "Subcontracting",
                "The {S} may subcontract a part of the Services only if:",
                [
                    "the {C} has approved the subcontractor in writing;",
                    "the subcontract contains duties no less strict than those in {X}; and",
                    "the {S} pays the subcontractor within {N} days of a valid invoice.",
                ],
                "The {S} is responsible for the acts and omissions of its subcontractors as if they were its own.",
            ),
            c(
                "Non-solicitation",
                "For the Term and twelve months afterwards neither party shall solicit for employment anyone employed by the other who was materially involved in the Services. A general recruitment advertisement that is not aimed at those individuals does not breach this restriction.",
            ),
            c(
                "Site rules",
                "While at the {C}'s premises the {S}'s people shall follow the site rules and the reasonable directions of the site manager on health, safety and security.",
            ),
        ],
    ),
    (
        "General",
        [
            c(
                "Notices",
                "A notice under this Agreement must be in writing and delivered by hand, by recorded post or by e-mail to the address stated on the first page. It is treated as received on delivery if delivered by hand, on the second Business Day after posting, or at the time of transmission if sent by e-mail within Business Hours.",
            ),
            c(
                "Entire agreement",
                "This Agreement is the whole agreement between the parties about its subject matter and replaces all earlier discussions, correspondence and understandings. Neither party has relied on a statement that is not set out in it.",
            ),
            c(
                "Assignment",
                "Neither party may assign, charge or otherwise transfer this Agreement without the other's prior written consent, which must not be unreasonably withheld or delayed.",
            ),
            c(
                "Force majeure",
                "A party is not in breach for a delay or failure that results from an event beyond its reasonable control, so long as it notifies the other promptly and uses reasonable efforts to limit the effects. If the event lasts for more than {N} days, either party may end this Agreement by notice.",
            ),
            c(
                "Severance",
                "If a court finds a provision to be invalid or unenforceable, the rest of this Agreement is unaffected and the parties shall negotiate in good faith to agree a valid substitute.",
            ),
            c(
                "Counterparts",
                "This Agreement may be signed in any number of counterparts, each of which is an original and all of which together make up one instrument.",
            ),
            c(
                "Governing law",
                "This Agreement and any non-contractual obligation connected with it are governed by the laws of {LAW}, and the courts of {LAW} have exclusive jurisdiction.",
            ),
        ],
    ),
]

RECITALS_DEV: list[str] = [
    "The {S} carries on the business of supplying [managed technology|facilities support|logistics planning] services to commercial customers.",
    "The {C} wishes to obtain those services for its operations in the Territory, having run a competitive selection process that closed on {D}.",
    "The parties have agreed that the {S} will supply, and the {C} will pay for, the Services on the terms that follow.",
]

DEFS_DEV: list[tuple[str, str]] = [
    (
        "Affiliate",
        "any entity that controls, is controlled by or is under common control with a party.",
    ),
    (
        "Business Day",
        "a day other than a Saturday, a Sunday or a public holiday in the place where the {C} has its registered office.",
    ),
    ("Charges", "the sums payable for the Services, worked out in accordance with {SCH}."),
    (
        "Confidential Information",
        "all information, in any form, that a party discloses to the other in connection with this Agreement and that is marked confidential or ought reasonably to be regarded as confidential.",
    ),
    (
        "Contract Year",
        "a period of twelve months starting on the Start Date or on any anniversary of it.",
    ),
    (
        "Deliverables",
        "the documents, software and other materials that the {S} creates for the {C} in the course of the Services.",
    ),
    ("Initial Term", "the period of [three|four|five] years beginning on the Start Date."),
    (
        "Key Personnel",
        "the individuals named in the Implementation Plan or any replacement approved under {X}.",
    ),
    (
        "Services",
        "the services described in {SCH}, as varied from time to time by a signed change note.",
    ),
    ("Start Date", "{D} or, if later, the date on which the last party signs."),
]

# --------------------------------------------------------------------------- held-out wording
BANK_TEST: list[Topic] = [
    (
        "Sale and Delivery of Goods",
        [
            c(
                "Orders",
                "The {C} may order Goods by issuing a purchase order that states the quantity, the part number and the requested delivery point. An order becomes binding once the {S} confirms it or, if sooner, once the {S} begins to pick the Goods for dispatch.",
            ),
            c(
                "Delivery",
                "Delivery takes place when the Goods are unloaded at the delivery point. The {S} must:",
                [
                    "pack the Goods so that they reach their destination undamaged;",
                    "enclose a delivery note giving the order number and the batch code;",
                    (
                        "where Goods are hazardous:",
                        [
                            "label them in English and in the language of the destination;",
                            "attach a current safety data sheet; and",
                            "use a carrier certified to move them; and",
                        ],
                    ),
                    "give at least two working days' warning of the arrival time.",
                ],
            ),
            c(
                "Title and risk",
                "Risk passes on delivery. Title passes when the {S} has been paid in full, and until then the {C} shall store the Goods separately, keep them insured at replacement value and allow the {S} to enter its warehouse to inspect or repossess them.",
            ),
            c(
                "Rejection",
                "Goods that are short, damaged or off-specification may be rejected by notice given within {N} days after delivery. The {S} shall collect rejected Goods at its own cost and, as the {C} chooses, replace them or issue a credit note for the price.",
            ),
            c(
                "Forecasts",
                "On the first working day of every quarter the {C} shall send the {S} a rolling twelve-month forecast. Forecasts are prepared in good faith but do not commit the {C} to buy, except as stated in {X}.",
            ),
        ],
    ),
    (
        "Rent and Outgoings",
        [
            c(
                "Base rent",
                "[Tenant|The occupier] shall pay base rent of {M} a year in equal monthly instalments, in advance, on the first day of each calendar month, without demand and without deduction.",
            ),
            c(
                "Operating costs",
                "Operating costs include:",
                [
                    "cleaning, lighting and heating of the common areas;",
                    "premiums for the building policies described in {X};",
                    "wages of on-site maintenance staff; and",
                    "a management fee of {P} percent of the other operating costs.",
                ],
                "They do not include leasing commissions, capital improvements or fines that result from the landlord's own default.",
            ),
            c(
                "Annual statement",
                "Within {N} days after each year-end a statement of actual operating costs shall be delivered. Any overpayment is credited against the next instalment, and any underpayment falls due {N} days after the statement is delivered.",
            ),
            c(
                "Audit",
                "The books that support the annual statement may be examined once a year during office hours. If the examination shows an overcharge above {P} percent, the cost of the examination shall be reimbursed.",
            ),
        ],
    ),
    (
        "Loan Terms",
        [
            c(
                "Commitment",
                "Subject to {X}, the lender shall advance to the borrower one or more loans in an aggregate principal amount of up to {M}. Amounts repaid may [be|not be] borrowed again.",
            ),
            c(
                "Interest",
                "Each loan bears interest on the unpaid principal at the Reference Rate plus {P} percent, calculated on the basis of a 360-day year for the actual number of days elapsed. Interest is payable on the last day of each interest period.",
            ),
            c(
                "Conditions to funding",
                "The lender need not fund a loan unless on the funding date:",
                [
                    "it has received a borrowing request at least three banking days earlier;",
                    "each representation in this Agreement is accurate in all material respects;",
                    "no default exists or would result from the loan; and",
                    (
                        "it has received, in form and substance satisfactory to it:",
                        [
                            "a certified copy of the board approval;",
                            "a legal opinion of the borrower's counsel; and",
                            "evidence that the security interests have been perfected.",
                        ],
                    ),
                ],
            ),
            c(
                "Prepayment",
                "The borrower may prepay a loan in whole or in part on {N} days' notice, together with accrued interest and any break-funding cost. Partial prepayments must be in multiples of {M}.",
            ),
            c(
                "Financial covenant",
                "The borrower shall not permit its leverage ratio, tested at the close of each fiscal quarter on a trailing four-quarter basis, to exceed 3.50 to 1.00.",
            ),
        ],
    ),
    (
        "Representations",
        [
            c(
                "Organization",
                "The {S} is a corporation in good standing under the laws of its state of incorporation and is qualified to do business wherever the nature of its activities makes qualification necessary.",
            ),
            c(
                "Litigation",
                "No action, suit or investigation is pending or, to the {S}'s knowledge, threatened that would reasonably be expected to impair its performance, other than the matters listed in the disclosure letter.",
            ),
            c(
                "Tax",
                "The {S} has filed on time all tax returns that it was required to file and has paid, or set aside adequate reserves for, all taxes shown to be due.",
            ),
            c(
                "Compliance",
                "Neither the {S} nor, so far as it is aware, any of its agents has:",
                [
                    "offered or accepted an improper payment or other unlawful inducement;",
                    "traded with a sanctioned person or territory; or",
                    "received notice of a violation of any environmental, labor or export-control law.",
                ],
            ),
        ],
    ),
    (
        "Indemnification",
        [
            c(
                "By the seller",
                "The {S} shall defend, indemnify and hold harmless the {C} and its directors, employees and agents against any third-party claim arising out of a defect in the Goods, the negligence of the {S}'s personnel or a breach of {X}.",
            ),
            c(
                "Procedure",
                "The party seeking indemnity shall:",
                [
                    "give prompt notice of the claim, although a delay relieves the other party only to the extent that it is prejudiced;",
                    "allow the indemnifying party to control the defense and settlement; and",
                    "co-operate at the indemnifying party's expense.",
                ],
                "A settlement that admits fault or imposes a non-monetary obligation needs the indemnified party's approval.",
            ),
            c(
                "Sole recourse",
                "Apart from claims for fraud or for specific performance, the rights in this [Section|provision] are the only recourse for the matters it covers.",
            ),
            c(
                "Insurance proceeds",
                "Indemnified amounts are net of insurance recoveries. If an insurer pays after the indemnity has been honoured, the recipient shall turn over the duplicate amount within {N} days.",
            ),
        ],
    ),
    (
        "Employment Terms",
        [
            c(
                "Position",
                "The executive will serve as [chief operating officer|vice-president of engineering] and will devote substantially all working time to the role. Service on one outside board is allowed if it raises no conflict of interest.",
            ),
            c(
                "Compensation",
                "Base salary is {M} a year, paid in accordance with the payroll calendar. The compensation committee will review it annually and may raise it, but may not lower it other than as part of an across-the-board reduction for senior management.",
            ),
            c(
                "Benefits",
                "The executive is eligible for:",
                [
                    "health, dental and vision coverage on the same footing as other senior staff;",
                    "twenty-five days of paid leave in each calendar year;",
                    "an annual bonus with a target of {P} percent of base salary; and",
                    "reimbursement of reasonable business expenses supported by receipts.",
                ],
            ),
            c(
                "Severance",
                "If employment ends without cause, the executive will receive base salary for {N} days after separation, provided that a release of claims has been signed and has become irrevocable.",
            ),
            c(
                "Post-employment limits",
                "For nine months after separation the executive shall not work for a direct competitor within the region described in {X}. A court may shorten this period if it finds the restriction to be excessive.",
            ),
        ],
    ),
    (
        "Records and Inspection",
        [
            c(
                "Books",
                "The {S} shall keep complete and accurate records of its performance for seven years, in enough detail to allow the {C} to verify compliance.",
            ),
            c(
                "Access",
                "On {N} days' notice the {C} or its auditor may, no more than once in any twelve-month period:",
                [
                    "visit the facilities where the Goods are made;",
                    "copy the relevant ledgers, test reports and certificates; and",
                    "interview the quality manager.",
                ],
            ),
            c(
                "Corrective action",
                "If an inspection reveals a non-conformity, the {S} shall send a corrective-action plan within {N} days and carry it out without further charge. A repeat non-conformity counts as a material breach for the purposes of {X}.",
            ),
        ],
    ),
    (
        "Security Interest",
        [
            c(
                "Grant",
                "As security for prompt payment and performance, the borrower grants the lender a continuing first-priority security interest in all of its present and after-acquired equipment, inventory, accounts, deposit accounts and general intangibles, together with their proceeds.",
            ),
            c(
                "Further assurances",
                "The borrower shall sign and deliver every document, and take every other step, that the lender reasonably asks for to perfect or protect its interest, and authorizes the lender to file financing statements in any jurisdiction.",
            ),
            c(
                "Remedies",
                "While an event of default is continuing the lender may:",
                [
                    "declare all outstanding sums immediately due and payable;",
                    "collect accounts directly from the account debtors;",
                    (
                        "dispose of the collateral at a public or private sale:",
                        [
                            "after ten days' notice of the time and place;",
                            "on such commercially reasonable terms as the lender may choose; and",
                            "with the right to bid on its own behalf; and",
                        ],
                    ),
                    "exercise every other right of a secured party under applicable law.",
                ],
            ),
            c(
                "Release",
                "When all secured obligations have been paid in full and the commitment has ended, the security interest terminates automatically and the lender shall file the necessary releases at the borrower's expense.",
            ),
        ],
    ),
    (
        "Miscellaneous",
        [
            c(
                "Amendment and waiver",
                "An amendment is effective only if it is signed by an authorized officer of each party. Waiver of one default is not waiver of a later one, and a delay in enforcing a right is not a waiver of it.",
            ),
            c(
                "Independent contractors",
                "The parties are independent contractors. Neither is the partner, joint venturer, franchisee or employee of the other, and neither may make commitments in the other's name.",
            ),
            c(
                "Communications",
                "Formal communications must be sent by overnight courier or by confirmed electronic mail to the persons identified on the signature page, and take effect on the next working day after dispatch.",
            ),
            c(
                "Choice of law",
                "The internal laws of {LAW} apply, without regard to conflict-of-laws principles. EACH PARTY WAIVES TRIAL BY JURY IN ANY ACTION THAT ARISES OUT OF THIS AGREEMENT.",
            ),
            c(
                "Electronic signatures",
                "Signatures delivered electronically have the same force as hand-written originals.",
            ),
            c(
                "Expenses",
                "Each party bears its own legal, accounting and other professional costs of negotiating this Agreement, save as provided in {X}.",
            ),
        ],
    ),
]

RECITALS_TEST: list[str] = [
    "The {S} [manufactures|assembles and distributes] precision components at its plant and sells them through a dealer network.",
    "The {C} buys components of that kind for incorporation into its own products and expects its requirements to grow after {D}.",
    "It is in the interest of both parties to fix the terms on which orders will be placed and filled.",
]

DEFS_TEST: list[tuple[str, str]] = [
    (
        "Applicable Law",
        "every statute, regulation, by-law, ordinance and binding order that governs a party or the Goods.",
    ),
    ("Collateral", "the property in which a security interest is granted under {X}."),
    (
        "Event of Default",
        "any occurrence that, after notice or lapse of time or both, would entitle a party to end this Agreement.",
    ),
    (
        "Goods",
        "the components and spare parts listed in {SCH}, in the revision current when an order is confirmed.",
    ),
    (
        "Permitted Lien",
        "a lien for taxes that are not yet delinquent, or a mechanic's or warehouseman's lien arising in the ordinary course.",
    ),
    (
        "Reference Rate",
        "the rate per annum published each working day as the overnight benchmark, rounded upward to the nearest one-eighth of one percent.",
    ),
    (
        "Specification",
        "the drawings, tolerances and test protocols for the Goods that the parties have initialled.",
    ),
]

# Long lists give the ambiguous labels: (i) after (h), (l) and (v) as letters.
LONG_LISTS: dict[str, tuple[str, list[str]]] = {
    "dev": (
        "Without the {C}'s prior written consent the {S} shall not:",
        [
            "give any press statement about this Agreement;",
            "use the {C}'s name or logo in its marketing;",
            "incur a liability on the {C}'s behalf;",
            "alter the Service Description;",
            "relocate the service desk;",
            "dispose of any asset belonging to the {C};",
            "accept instructions from anyone other than the contract manager;",
            "suspend any part of the Services;",
            "increase the headcount charged to the {C};",
            "replace the software used to provide the reports;",
            "store the {C}'s records off-site;",
            "lend equipment to a third party;",
            "vary the opening hours of the help-line;",
            "grant security over the Deliverables;",
            "merge the {C}'s records with those of another customer;",
            "carry out maintenance during Business Hours;",
            "appoint an agent to collect the Charges;",
            "settle a claim that involves the {C};",
            "change the format of the monthly report;",
            "remove any safety notice;",
            "connect unapproved devices to the {C}'s network;",
            "vacate the premises early;",
            "waive a right against a subcontractor; or",
            "agree to do any of these things.",
        ],
    ),
    "test": (
        "The monthly report must contain the following particulars:",
        [
            "the number of orders received;",
            "the number of orders filled on time;",
            "a list of late deliveries and the reason for each;",
            "stock on hand at month-end;",
            "open quality notices;",
            "scrap and rework figures;",
            "changes to the approved tooling;",
            "calibration dates for the test rigs;",
            "accidents and near misses;",
            "hours lost to stoppages;",
            "raw-material price movements;",
            "the names of new sub-tier suppliers;",
            "export licences applied for;",
            "customs holds;",
            "returns processed;",
            "credits issued;",
            "forecast accuracy;",
            "planned shut-downs;",
            "audit findings still open;",
            "packaging trials;",
            "carbon-reporting data;",
            "visitors to the plant;",
            "warranty claims; and",
            "anything else of note.",
        ],
    ),
}

# Four levels of nesting: 1.1 / (a) / (i) / (A).
DEEP: dict[str, Clause] = {
    "dev": c(
        "Step-in",
        "If a serious service failure occurs the {C} may take over the affected Services, provided that:",
        [
            (
                "it first gives the {S} a notice that:",
                [
                    "identifies the affected Services;",
                    (
                        "states whether the {C} will use:",
                        [
                            "its own staff;",
                            "the staff of another supplier; or",
                            "a combination of the two; and",
                        ],
                    ),
                    "estimates how long the step-in will last;",
                ],
            ),
            "it hands the Services back as soon as the {S} shows that it can resume them; and",
            "the {S} is paid for any help that it gives during that period.",
        ],
    ),
    "test": c(
        "Product recall",
        "If either party believes that a recall is needed:",
        [
            (
                "it shall at once tell the other:",
                [
                    "which batches are affected;",
                    (
                        "whether the cause appears to lie in:",
                        [
                            "the raw material;",
                            "the machining process; or",
                            "handling after delivery; and",
                        ],
                    ),
                    "what stock can be isolated;",
                ],
            ),
            "the parties shall agree the wording of any public statement; and",
            "the cost shall be borne by the party whose act or omission led to the recall.",
        ],
    ),
}

# Paragraphs that begin with a number or a reference but carry no clause label.
TRAPS: list[str] = [
    "{X_ABOVE} above does not apply to Services that were ordered before the Start Date, which continue to be governed by the terms in force when the order was placed.",
    "30 days after the end of each quarter the parties' representatives shall meet to review performance against the plan and to record any agreed actions.",
    "2.5 per cent of the sums payable in the first Contract Year shall be kept back until the final acceptance certificate has been issued.",
    "12 months' written notice is needed to bring this arrangement to an end during the first renewal period.",
]

SCHEDULE_TOPICS: dict[str, list[Topic]] = {
    "dev": [
        (
            "Service Description",
            [
                c(
                    "Service desk",
                    "The {S} shall run a service desk that is staffed from 8.00 a.m. to 6.00 p.m. on every Business Day and shall log each request within fifteen minutes of receiving it.",
                ),
                c(
                    "Reporting",
                    "Each month the {S} shall supply a report that covers:",
                    [
                        "service levels achieved;",
                        "open incidents by priority; and",
                        "planned maintenance for the next period.",
                    ],
                ),
                c(
                    "Maintenance windows",
                    "Planned maintenance may be carried out only between midnight and 5.00 a.m. on a Sunday, on at least {N} days' notice.",
                ),
                c(
                    "Exit support",
                    "During the last ninety days of the Term the {S} shall work with any successor to ensure an orderly hand-over of the Services.",
                ),
            ],
        ),
        (
            "Charges",
            [
                c(
                    "Fixed charges",
                    "The fixed monthly charge is {M}. It covers all of the Services other than those listed as chargeable extras.",
                ),
                c(
                    "Chargeable extras",
                    "Work outside the scope of the Services is charged at the day rates shown in the table. A day is eight working hours, excluding breaks, and part-days are charged pro rata.",
                ),
                c(
                    "Indexation",
                    "On each anniversary of the Start Date the {S} may raise the day rates by no more than the percentage increase in the retail price index over the preceding twelve months.",
                ),
            ],
        ),
        (
            "Data Annex",
            [
                c(
                    "Subject matter",
                    "The {S} processes contact details and usage records of the {C}'s staff in order to run the service desk.",
                ),
                c(
                    "Categories of data",
                    "The categories of Personal Data are:",
                    [
                        "names and work contact details;",
                        "device identifiers; and",
                        "call recordings.",
                    ],
                ),
                c(
                    "Retention",
                    "Call recordings are kept for six months and then erased, unless they are needed for a dispute that is still running.",
                ),
            ],
        ),
    ],
    "test": [
        (
            "Specification and Pricing",
            [
                c(
                    "Unit prices",
                    "Unit prices are stated in the table and hold firm for the first two quarters. After that they move with the alloy index as explained below.",
                ),
                c(
                    "Alloy surcharge",
                    "The surcharge equals:",
                    [
                        "the average index value for the preceding month;",
                        "less the baseline value on the Effective Date; and",
                        "multiplied by the net weight of the part.",
                    ],
                ),
                c(
                    "Volume rebate",
                    "If purchases in a calendar year exceed {M}, the {S} shall credit a rebate of {P} percent of the excess within {N} days after year-end.",
                ),
            ],
        ),
        (
            "Acceptance Tests",
            [
                c(
                    "Sampling",
                    "From each batch the {S} shall draw a random sample of not fewer than thirty-two pieces and measure the critical dimensions.",
                ),
                c(
                    "Pass criteria",
                    "A batch passes if no more than one piece falls outside tolerance. Otherwise the batch is quarantined and sorted by hand at the {S}'s expense.",
                ),
                c(
                    "Certificates",
                    "Each delivery must be accompanied by a certificate that states the heat number, the hardness reading and the inspector's initials.",
                ),
            ],
        ),
    ],
}

TABLES: dict[str, list[tuple[str, list[str], list[list[str]]]]] = {
    "dev": [
        (
            "The day rates are as follows:",
            ["Grade", "Role", "Day rate"],
            [
                [
                    "A1",
                    "Programme director, including attendance at quarterly steering meetings",
                    "£1,250.00",
                ],
                ["A2", "Project manager", "£975.00"],
                ["B1", "Senior engineer", "£860.00"],
                ["B2", "Engineer", "£690.00"],
                ["C1", "Service desk analyst (early or late shift)", "£410.00"],
                ["C2", "Administrator", "£325.00"],
            ],
        ),
        (
            "The {S} shall meet these service levels:",
            ["Ref", "Service level", "Target", "Credit"],
            [
                [
                    "SL1",
                    "Priority 1 incidents acknowledged within 15 minutes, at any time of day",
                    "98%",
                    "5%",
                ],
                ["SL2", "Priority 1 incidents fixed within 4 hours", "95%", "5%"],
                ["SL3", "Priority 2 incidents fixed within 1 Business Day", "93%", "3%"],
                ["SL4", "Telephone calls answered within 30 seconds", "90%", "2%"],
                [
                    "SL5",
                    "Availability of the customer portal, measured over a calendar month and excluding planned maintenance",
                    "99.5%",
                    "4%",
                ],
                ["SL6", "Monthly report delivered by the fifth Business Day", "100%", "1%"],
            ],
        ),
        (
            "The milestones and dates are:",
            ["Milestone", "Date", "Payment"],
            [
                ["Kick-off meeting", "6 January 2025", "10%"],
                ["Design sign-off", "28 February 2025", "20%"],
                ["Pilot at two sites chosen by the parties", "14 April 2025", "20%"],
                ["Full roll-out", "30 June 2025", "35%"],
                ["Final acceptance", "29 August 2025", "15%"],
            ],
        ),
    ],
    "test": [
        (
            "Prices in effect on the Effective Date:",
            ["Part no.", "Description", "Qty", "Unit price"],
            [
                [
                    "K-1040",
                    "Bearing housing, cast, with four mounting holes and grease port",
                    "500",
                    "$18.40",
                ],
                ["K-1041", "Bearing housing cover", "500", "$4.15"],
                ["K-2200", "Drive shaft, hardened", "250", "$36.90"],
                ["K-2210", "Coupling sleeve", "250", "$9.75"],
                ["K-3305", "Seal kit (nitrile)", "1,000", "$2.05"],
                [
                    "K-3306",
                    "Seal kit (fluorocarbon), for service above 150 degrees",
                    "400",
                    "$6.60",
                ],
            ],
        ),
        (
            "The repayment schedule is set out here:",
            ["Installment", "Due date", "Principal", "Balance"],
            [
                ["First", "March 31, 2026", "$250,000", "$1,750,000"],
                ["Second", "June 30, 2026", "$250,000", "$1,500,000"],
                ["Third", "September 30, 2026", "$500,000", "$1,000,000"],
                ["Fourth", "December 31, 2026", "$500,000", "$500,000"],
                ["Final", "March 31, 2027, or on acceleration if earlier", "$500,000", "$0"],
            ],
        ),
        (
            "Contacts for day-to-day matters:",
            ["Function", "Name", "Contact details"],
            [
                ["Purchasing", "R. Okafor", "Building 4, Quayside Works, ext. 4417"],
                ["Quality", "M. Lindqvist", "Test laboratory, ext. 4502"],
                ["Logistics", "T. Barros", "Dock office, North Gate, ext. 4390"],
                ["Finance", "J. Whitcombe", "Head office, second floor, ext. 4021"],
            ],
        ),
    ],
}

FOOTNOTES: dict[str, list[str]] = {
    "dev": [
        "Drafting note: the {C} is to confirm this period before signature.",
        "This figure excludes tax and was last reviewed on {D}.",
        "See also the guidance issued to contract managers in the procurement handbook.",
        "Subject to approval by the {S}'s board at its next meeting.",
    ],
    "test": [
        "Amount to be updated once the closing balance sheet has been delivered.",
        "The parties' tax advisers have been asked to comment on this sentence.",
        "Bracketed language is still under negotiation.",
        "Compare the equivalent wording in the {D} term sheet.",
    ],
}

PARTIES: dict[str, list[tuple[str, str]]] = {
    "dev": [
        ("Harrowgate Mill Estates Limited", "Brightwater Systems Limited"),
        ("Tamsin Foods plc", "Orrin & Vale Logistics Limited"),
        ("Copperfield Health Trust", "Lantern Analytics LLP"),
        ("Pinecrest Holdings, Inc.", "Juniper Ridge Technologies, LLC"),
        ("Larkmoor Council", "Stanedge Facilities Limited"),
        ("Bluefin Marine Corp.", "Quillon Software, Inc."),
    ],
    "test": [
        ("Ashgrove Turbines, Inc.", "Meridian Castings Company"),
        ("Dunmore Rail Works Limited", "Fenwick Tooling Limited"),
        ("Saltbox Appliances, LLC", "Corvane Industries, Inc."),
        ("Northlight Avionics Ltd", "Hale & Mercer Metals Ltd"),
    ],
}
TERMS: dict[str, list[tuple[str, str]]] = {
    "dev": [("Customer", "Supplier"), ("Client", "Provider"), ("Company", "Contractor")],
    "test": [("Buyer", "Seller"), ("Purchaser", "Vendor")],
}
TITLES: dict[str, list[str]] = {
    "dev": [
        "Master Services Agreement",
        "Managed Services Agreement",
        "Framework Agreement for the Supply of Support Services",
        "Consultancy and Support Agreement",
        "Outsourcing Agreement",
        "Facilities Management Agreement",
    ],
    "test": [
        "Supply and Purchase Agreement",
        "Amended and Restated Manufacturing Agreement",
        "Loan and Security Agreement",
        "Distribution and Tooling Agreement",
    ],
}
SIGNATORIES: list[str] = [
    "Alma Restrepo",
    "Colin Hartnell",
    "Priya Venkatesan",
    "Jonas Eide",
    "Margaret O'Dowd",
    "Tobias Kerr",
    "Lena Fourie",
    "Samuel Achterberg",
]
