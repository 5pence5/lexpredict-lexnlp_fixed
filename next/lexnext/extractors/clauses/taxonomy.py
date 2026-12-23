# ruff: noqa: E501
"""The clause types: their names, and what belongs in each."""

from __future__ import annotations

from typing import Final

_TABLE: Final = """
governing_law|Governing law|Which law governs the contract
jurisdiction|Jurisdiction and venue|Which courts may hear disputes, submission to them, service of process
arbitration|Arbitration|Disputes go to arbitration, and how it runs
dispute_resolution|Dispute resolution|Negotiation, escalation or mediation of disputes, or a dispute process in general
jury_waiver|Jury trial waiver|Giving up trial by jury
assignment|Assignment|Whether a party may assign, delegate, sublet or transfer the contract
successors|Successors and assigns|The contract binds and benefits successors and permitted assigns
change_of_control|Change of control|What happens on a merger, sale or change of control of a party
term|Term and renewal|When the contract starts and ends, how long it lasts, renewal and extension
termination|Termination|Rights to end the contract, employment or service early, and how
effect_of_termination|Effect of termination|What happens after the contract ends: wind-down, return of property, final payments
survival|Survival|Which terms continue after the contract ends or closes
indemnification|Indemnification|One party covers another's losses or claims, and the claims procedure
limitation_of_liability|Limitation of liability|Caps on liability, or excluding kinds of loss such as consequential damages
warranty|Product or service warranty|A promise about the quality or performance of goods or services, and the remedy
warranty_disclaimer|Warranty disclaimer|No other warranties, "as is", implied warranties excluded
representations|Representations and warranties|General statements of fact by a party about itself or the deal
insurance|Insurance|Duty to hold insurance, and its terms
confidentiality|Confidentiality|Keeping information secret, limits on its use and disclosure, returning it
publicity|Publicity|Press releases, announcements, use of a party's name
data_protection|Data protection|Personal data, privacy and information security
ip_ownership|Intellectual property ownership|Who owns intellectual property, inventions or work product, and its protection
license_grant|License grant|Permission to use intellectual property, software, marks or content, and its scope
non_compete|Non-compete|A party may not compete
non_solicit|Non-solicitation|A party may not solicit or hire staff, or solicit customers
exclusivity|Exclusivity|Dealing only with each other, or saying the relationship is not exclusive
non_disparagement|Non-disparagement|Not speaking badly of a party
first_refusal|Right of first refusal or offer|Priority to buy, match or negotiate
payment|Payment terms|When and how money is paid: invoices, due dates, late payment
interest|Interest|Interest rates and how interest is worked out
fees|Fees and price|How much is paid: fees, prices, royalties, commissions, compensation for services
expenses|Costs and expenses|Who bears or repays expenses, costs or attorneys' fees
taxes|Taxes|Who is responsible for taxes, and tax treatment
tax_withholding|Tax withholding|Withholding or deducting tax from payments
audit_records|Records and audit|Keeping books and records, and rights to inspect or audit
force_majeure|Force majeure|Excuse for events beyond a party's control
notices|Notices|How formal notices are given, and addresses for them
severability|Severability|The rest survives if one provision is invalid
entire_agreement|Entire agreement|This is the whole agreement and replaces earlier ones
amendments|Amendments|How the contract may be changed
waiver|Waiver|Delay or failure to enforce is not a waiver, or how rights may be waived
remedies|Remedies|What a party may do after a breach or default, and whether remedies are cumulative
equitable_relief|Injunction and specific performance|Injunctions, specific performance or irreparable harm
setoff|Set-off|Setting amounts owed against each other, or a ban on it
counterparts|Counterparts and signatures|Signing in counterparts or electronically
headings|Headings|Headings do not affect meaning
interpretation|Interpretation|Rules for reading the contract, such as gender, number, "including" and joint drafting
definitions|Definitions|Meanings of defined terms
further_assurances|Further assurances|Signing further documents and doing further acts to give effect to the contract
third_party_beneficiaries|Third-party beneficiaries|Whether people outside the contract get rights under it
relationship|Relationship of the parties|Independent contractors, no partnership, joint venture or agency
time_of_essence|Time of the essence|Time limits are strict
effectiveness|Effectiveness|When or how the contract or an amendment takes effect
conditions|Conditions precedent|What must happen before a duty, loan or closing
closing|Closing|Time, place and mechanics of completing the deal
use_of_proceeds|Use of proceeds|What borrowed or raised money may be used for
events_of_default|Events of default|What counts as default or breach, and acceleration
liens|Liens|Limits on or absence of liens over assets
indebtedness|Indebtedness|Limits on or statements about debt
subordination|Subordination|One claim or interest ranks behind another, including attornment and estoppel certificates
guaranty|Guaranty|A guarantee of another's obligations
security_interest|Security interest and collateral|Granting or managing security over assets
prepayment|Prepayment and redemption|Paying or redeeming debt or securities early
financial_reporting|Financial statements and reports|Delivering or vouching for financial statements and reports, and other periodic reports
litigation|Litigation|Whether there are pending or threatened proceedings, or how they are handled
no_conflicts|No conflicts|Signing breaks no law, charter or other contract
authority|Authority and enforceability|Power to sign, due authorization, binding obligation
organization|Organization and good standing|A party is properly formed, exists and is qualified, or must stay so
consents_approvals|Consents and approvals|Consents, approvals, permits or filings that are needed or held
capitalization|Capitalization|Share capital and who holds it
subsidiaries|Subsidiaries|A party's subsidiaries
solvency|Solvency|A party is solvent
compliance_with_laws|Compliance with laws|Duty to follow laws, or a statement that a party does, including export rules
anti_corruption|Anti-corruption and sanctions|Bribery, sanctions, money laundering, Patriot Act
environmental|Environmental|Hazardous substances and environmental law
erisa|ERISA and benefit plans|US employee benefit plan law
affiliate_transactions|Affiliate transactions|Limits on or facts about deals with affiliates or related parties
brokers|Brokers|Broker or finder fees
duties|Duties and services|What a person is engaged to do: position, services, scope of work
salary|Salary|An employee's base pay
bonus|Bonus|Bonus or incentive pay
benefits|Employee benefits|Benefit plans and perquisites
vacation|Vacation and leave|Holiday, sick leave and other leave
severance|Severance|Pay and benefits on losing a job
death_disability|Death, disability or retirement|What happens on death, disability or retirement
vesting|Vesting|When equity or benefits become owned
forfeiture|Forfeiture and clawback|Losing or repaying awards or pay
section_409a|Section 409A|US deferred compensation tax rules
equity_exercise|Exercise and conversion|Exercising options or warrants, converting securities, and the price
transfer_restrictions|Transfer restrictions|Limits on transferring securities or awards, legends, lock-ups
stockholder_rights|Stockholder rights|Voting, dividends and other shareholder rights, or their absence
adjustments|Adjustments|Adjusting numbers or prices, such as after a stock split
no_employment_right|No right to employment|At-will employment, no promise of continued service
registration_rights|Registration rights|Registering securities for sale
plan_administration|Plan administration|Who runs a plan, who is eligible, and its purpose
release|Release|Giving up claims against someone, or promising not to sue
cooperation|Cooperation|Duty to cooperate or assist
recitals|Recitals|Background to the contract and "whereas" clauses
delivery|Delivery and risk|Delivering goods, documents or money, title and risk of loss
acceptance_testing|Orders, specifications and acceptance|Purchase orders, forecasts, specifications, testing and acceptance
rent|Rent|Rent and operating costs of property
security_deposit|Security deposit|A deposit held as security
premises|Premises|Use, access, utilities, parking and surrender of leased property
repairs_alterations|Repairs and alterations|Maintaining, repairing or changing property
casualty_condemnation|Casualty and condemnation|Damage to, destruction of or compulsory purchase of property
agent_provisions|Agents and trustees|Appointment, powers, reliance, resignation and replacement of an agent or trustee
increased_costs|Increased costs and rate changes|A lender's extra costs, illegality, unavailable rates and breakage
grant_funding|Grant funding|Terms of a grant: its amount and purpose, eligible spending, claims, clawback and unspent funds
staff_transfer|Staff transfer|Employees moving with the work (TUPE), their terms, pensions and related information
freedom_of_information|Freedom of information|Public access to information laws, transparency and publishing the contract
equality|Equality and non-discrimination|Equal treatment, discrimination, harassment and diversity
service_levels|Service levels|Service standards and measures of performance, credits or deductions for missing them, improvement plans
order_of_precedence|Order of precedence|Which document or provision wins when they conflict
exit_management|Exit and handover|Planning and carrying out a handover to the customer or a new supplier
business_continuity|Business continuity|Continuity and disaster recovery plans, backup and emergencies
change_control|Change control|The procedure for changing services, scope or price, and changes in law
minimum_purchase|Minimum purchase|A minimum order, volume, spend, sales or quota commitment, or its absence
governance|Contract management|Committees, meetings, named representatives and how the parties manage the relationship
conflicts_of_interest|Conflicts of interest|Avoiding and disclosing conflicts of interest
health_safety|Health, safety and safeguarding|Health and safety, accidents, and protecting children or vulnerable adults
"""

TYPES: Final[dict[str, tuple[str, str]]] = {
    kind: (title, description)
    for kind, title, description in (row.split("|") for row in _TABLE.strip().splitlines())
}
"""Type to title and description, in reading order."""
