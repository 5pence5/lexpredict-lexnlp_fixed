# ruff: noqa: E501
"""Maps the caption a drafter gave a clause to clause types.

Used to label training clauses, and at run time to take a clause's own heading
into account. The model itself is trained on text without headings. Written by
hand from counts of headings in public filings.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Final

_AGR: Final = r"(?: (?:of|to|under|in) (?:the |this )?(?:agreement|contract|lease|note|plan|indenture|deed|licen[sc]e|tenancy|grant))?"
_NO: Final = r"(?:no |non )?"

# type -> regular expressions matched against a whole normalised caption part
ALIASES: Final[dict[str, str]] = {
    "governing_law": r"(?:governing|applicable|controlling|choice of|proper) laws?|laws? governing|governed by|governing law and construction|laws?|conflicts? of laws?(?: .*)?",
    "jurisdiction": r"(?:consent|submission|submit)? ?(?:to )?(?:exclusive )?(?:personal )?jurisdictions?(?: of courts)?|venues?|(?:choice of )?forum(?: selection)?|service of process|(?:exclusive )?(?:jurisdiction|venue)|consent to service(?: of process)?|courts|agents? for service(?: of process)?",
    "arbitration": r"(?:binding |mandatory )?arbitrations?|agreement to arbitrate|arbitration (?:of disputes|procedures?|agreement)",
    "dispute_resolution": r"(?:informal )?(?:disputes?|dispute resolutions?|resolution of disputes|settlement of disputes|mediation|escalation)(?: procedures?| process)?",
    "jury_waiver": r"(?:mutual )?waiver of (?:right to )?(?:a )?(?:trial by jury|jury trials?)|jury(?: trial)?(?: waiver)?|jury trial",
    "assignment": rf"{_NO}(?:assignments?|assignability|assignable|nonassignability|nonassignment)(?: by .*)?{_AGR}|restrictions? on assignment|prohibition (?:on|of|against) assignment|assignment (?:or|and) (?:delegation|transfer|subletting|sublease)|alienation|sub ?letting|subleasing|delegation(?: of duties)?|assignment of (?:rights|agreement|contract)(?: .*)?|sub ?contract(?:ing|ors?)",
    "successors": r"(?:permitted )?(?:successors?|heirs)(?: and| or)?(?: permitted)? ?(?:assigns|assignees|assignment|legal representatives)?|successors? and assigns(?: bound)?|binding (?:effect|agreement|nature)|benefits? of (?:the )?(?:agreement|parties)|parties bound|binding on successors|inurement|persons bound|successors bound",
    "change_of_control": r"(?:definition of |effect of )?change (?:in|of) control(?: .*)?|fundamental (?:changes?|transactions?)|corporate transactions?",
    "term": rf"(?:initial )?(?:term|duration)(?: and (?:renewal|duration))?{_AGR}|term of employment|(?:automatic )?renewals?(?: terms?| options?)?|extensions?(?: of term| options?)?|options? to (?:renew|extend)|commencement(?: and duration)?|employment (?:term|period)|expiration(?: date)?|term of (?:the )?plan|(?:contractual|minimum|fixed) term|duration of .*|expiry(?: date)?",
    "termination": rf"(?:early )?terminations?{_AGR}(?: (?:for|without|upon|by|with) .*)?|termination of (?:employment|services?|agreement)(?: .*)?|rights? (?:to|of) (?:terminate|termination)|events of termination|grounds for termination|cancellation|notice of termination|(?:\w+ s )?(?:break (?:clause|right|option|notice)|right to (?:break|determine))(?: .*)?|determination|winding up|termination (?:rights?|events?)|resignation",
    "effect_of_termination": r"(?:effects?|consequences?) of (?:expiration|termination|expiry)(?: .*)?|(?:rights|obligations|procedures?|duties|payments)(?: and obligations)? (?:upon|on|after|following) (?:expiration|termination)(?: .*)?|wind ?down|post termination(?: .*)?|return of (?:materials|property|company property|documents)",
    "survival": r"survival(?: .*)?|survivorship",
    "indemnification": r"(?:mutual |general |limited )?(?:indemnification|indemnity|indemnities|indemnifications|hold harmless)(?: (?:by|of|for|from|to|obligations?|procedures?|generally|claims?).*)?|defense of claims|third party claims?|contribution",
    "limitation_of_liability": r"(?:limitations?|limits?|exclusions?|cap|exculpation)(?: (?:of|on|from))? (?:liability|liabilities|damages)(?: .*)?|liability(?: cap| limitations?)?|(?:no |waiver of |exclusion of )?(?:consequential|indirect|special)(?: \w+)* damages|waiver of consequential damages|limited liability|damages",
    "warranty": r"(?:limited |product |express |licensor |seller |supplier )*(?:warranty|warranties|guarantee of quality)(?: (?:by|of|period|claims?|remedy).*)?",
    "warranty_disclaimer": r"(?:warranty )?disclaimers?(?: of (?:warranty|warranties|implied warranties|all warranties|other warranties))?|no (?:other )?(?:implied )?warrant(?:y|ies)|as is(?: .*)?|exclusion of warranties",
    "representations": r"(?:mutual |general |additional )?representations?(?: and warrant(?:y|ies)| warranties(?: and (?:covenants|agreements))?)?(?: (?:of|by) .*)?|investment representations?",
    "insurance": r"(?:maintenance of |evidence of |general )?(?:insurance|insurances|liability insurance)(?: (?:requirements?|coverage|policies|by .*|proceeds))?|maintenance of insurance|waivers? of subrogation|d and o insurance",
    "confidentiality": r"(?:confidentiality|confidential (?:information|treatment|materials?)|non ?disclosure|nondisclosure|confidential|proprietary information|trade secrets|protection of confidential information|return of confidential information|non ?disclosure of confidential information)(?: (?:agreement|obligations?|undertaking|of .*))?",
    "publicity": r"(?:no )?(?:publicity|public (?:announcements?|statements?|disclosures?)|press releases?|use of names?|announcements|publications?|advertising)(?: .*)?",
    "data_protection": r"data (?:privacy|protection|security|processing)(?: .*)?|(?:personal data|privacy|information security|personal information|(?:uk )?gdpr)(?: .*)?|hipaa(?: compliance)?",
    "ip_ownership": r"(?:ownership(?: of (?:intellectual property|work product|inventions|developments|materials|data|rights|documents|proprietary rights).*)?|(?:intellectual property|proprietary)(?: rights)?(?: ownership)?|inventions?(?: assignment)?|assignment of (?:inventions|intellectual property|developments).*|work(?:s)? (?:product|made for hire|for hire)|reservation of rights|patents|copyrights?|trademarks?|ownership rights|patent rights|title to intellectual property)",
    "license_grant": r"(?:grants? of (?:the )?(?:licen[sc]es?|rights?|sublicenses?)|licen[sc]es?(?: grants?)?|licen[sc]e to .*|sub ?licen[sc](?:es?|ing)(?: rights)?|trademark licen[sc]e|licen[sc]e (?:rights|restrictions)|patent licen[sc]e|grant of licen[sc]e to .*)",
    "non_compete": r"(?:covenants? )?(?:not to compete|non ?compet(?:e|ition)|noncompet(?:e|ition))(?: (?:agreement|covenants?|provisions?))?|(?:agreement|covenant) not to compete|competition|competitive (?:activity|activities|business)",
    "non_solicit": r"(?:non ?solicitation|nonsolicitation|no solicitation|non ?solicit|no hire|no raid|non ?interference|covenant not to solicit)(?: of (?:employees|customers|clients).*)?|solicitation of employees",
    "exclusivity": r"(?:exclusivity|exclusive (?:dealing|rights|appointment|supplier|arrangement)|non ?exclusivity|nonexclusivity|no ?shop)(?: .*)?",
    "non_disparagement": r"(?:mutual )?(?:non ?disparagement|nondisparagement|no disparagement|disparagement)",
    "first_refusal": r"(?:rights? of first (?:refusal|offer|negotiation)|first refusal(?: right)?)(?: .*)?|preemptive rights",
    "payment": r"(?:payments?|payment (?:terms|of .*fees?|schedule|procedures?|method)|terms of payment|(?:method|manner|time|form) (?:and time )?of payment|repayments?|invoic(?:es?|ing)(?: and payment)?|billing|late (?:charges?|fees?)|fees and payments?|general payment terms|place of payment|payments generally)",
    "interest": r"(?:interest(?: rates?)?|computation of interest|default (?:rate|interest))(?: .*)?",
    "fees": r"(?:fees?|service fees?|management fees?|compensation|consideration|royalt(?:y|ies)(?: .*)?|commissions?|pricing|prices?|charges|purchase price|consulting fees?|commitment fees?|administrative fees?|milestone payments?|license fees?)",
    "expenses": r"(?:(?:reimbursement|payment) of )?(?:(?:business|reasonable|transaction) )?(?:fees and |costs and )?(?:expenses?|costs)(?: (?:reimbursement|of .*))?|costs and expenses|fees and expenses|expense reimbursement|costs expenses(?: .*)?|(?:attorneys?|attorney s|attorneys|legal) fees(?: .*)?|undertaking for costs",
    "taxes": r"(?:payment of )?(?:taxes|tax|vat|value added tax|tax matters|tax returns|tax status|tax treatment|sales tax|transfer taxes|property taxes|real estate taxes|gross up|taxes and assessments|tax consequences|federal income tax.*)",
    "tax_withholding": r"(?:tax )?withholding(?: taxes| tax| of taxes| obligations?| requirements?)?|withholding and deductions|responsibility for taxes",
    "audit_records": r"(?:books(?: and| of)? (?:records|account).*|records?(?: (?:retention|keeping).*)?|audits?(?: rights?)?|record ?keeping|maintenance of (?:books and )?records|inspection(?:s| rights?| of (?:books|property|records).*)?|books and records.*|right to audit|visitation.*|audit and inspection)",
    "force_majeure": r"force majeure(?: .*)?|excus(?:ed|able) (?:performance|delays?)|acts of god|unavoidable delays?",
    "notices": r"(?:all |manner of |giving of |form of )?notices?(?: (?:etc|generally|provisions?|to (?:the )?(?:parties|company|holders|trustee).*|addresses|and (?:communications|other communications|consents|demands).*))?|addresses for notices?|communications|electronic (?:communications?|delivery|notices?)(?: .*)?|notifications?",
    "severability": r"(?:severability|separability|severance of provisions|partial invalidity|invalidity|invalid provisions?|enforceability of provisions|severability clause|savings clause|validity|partial unenforceability|divisibility|unenforceability|illegality of provisions|blue pencil|reformation)(?: (?:of|and) .*)?|severable",
    "entire_agreement": r"(?:entire|whole|complete|sole|final) (?:agreement|understanding|contract|plan)(?: .*)?|integration(?: clause)?|merger clause|prior agreements?(?: superseded)?|no oral agreements|integrated agreement|no other agreements?|supersed(?:es|ing|ure).*",
    "amendments": rf"{_NO}(?:oral )?(?:amendments?|modifications?|alterations of agreement|changes in writing|variations?|supplements)(?: (?:in writing|etc|only in writing|generally|by .*))?{_AGR}|supplements and amendments|amendments? to be in writing",
    "waiver": r"(?:no |non |effect of )?(?:implied )?waivers?(?: (?:of (?:breach|default|rights|compliance|performance|past defaults)|generally|in writing|by .*))?|non ?waiver|nonwaiver|delay or omission not waiver|no (?:implied )?waiver.*|failure to enforce|forbearance",
    "remedies": r"(?:cumulative |other |additional )?(?:rights and )?remedies(?: (?:cumulative|not exclusive|upon .*|on .*|generally|of .*))?|(?:cumulative|non ?exclusive) (?:rights|remedies)|rights cumulative|default remedies|defaults and remedies|cure rights?",
    "equitable_relief": r"(?:specific (?:performance|enforcement)|(?:equitable|injunctive) (?:relief|remedies)|injunctions?|irreparable (?:harm|injury))(?: .*)?",
    "setoff": r"(?:rights? of )?(?:set ?offs?|offsets?|recoupment)(?: .*)?|no (?:set ?off|offset)|set off",
    "counterparts": r"(?:execution in )?(?:multiple )?counterparts?(?: (?:execution|facsimile|signatures?|originals|and .*))?|(?:facsimile|electronic|electronically transmitted)(?: \w+)* (?:signatures?|execution)|execution (?:of|in|and) .*counterparts|electronic execution(?: .*)?|signatures?",
    "headings": r"(?:section |paragraph |article |descriptive |effect of )?(?:headings|captions|titles)(?: (?:descriptive|and .*|for .*|not .*))?|titles and (?:headings|subtitles|captions)|table of contents headings",
    "interpretation": r"(?:rules? of )?(?:construction|interpretations?|interpretive provisions|usage)(?: (?:of .*|generally|and .*))?|(?:other |certain )?interpret(?:ive|ation) (?:provisions|matters)|(?:number and gender|gender and number|gender|references|terms generally|joint drafting|no strict construction|waiver of rule of construction|ambiguit(?:y|ies)|drafting|other definitional provisions|computation of time.*|accounting terms.*|time periods|mutual drafting)",
    "definitions": r"(?:certain |general |additional |other )?(?:definitions?|defined terms|terms defined.*|capitalized terms|certain defined terms|definition of terms)(?: .*)?",
    "further_assurances": r"further (?:assurances?|acts|actions?|documents|instruments|cooperation)(?: .*)?|additional (?:documents|instruments)",
    "third_party_beneficiaries": r"(?:no |absence of )?(?:third party|third person|intended) (?:beneficiar(?:y|ies)|rights)(?: .*)?|no rights? (?:in|of|to) third parties|rights of third parties|benefits of indenture|parties in interest|contracts? rights of third parties act.*",
    "relationship": r"(?:no )?(?:independent contractors?|relationship(?: (?:of|between) (?:the )?parties)?|(?:no )?(?:partnership|joint venture|agency)(?: or (?:joint venture|partnership|agency))?|status(?: of consultant| as independent contractor)?|independent parties)(?: (?:status|relationship))?",
    "time_of_essence": r"time(?: is)?(?: of)?(?: the)? essence(?: .*)?|time",
    "effectiveness": r"(?:effective (?:date|time)|effectiveness)(?: .*)?|conditions to effectiveness(?: .*)?",
    "conditions": r"(?:conditions?(?: (?:precedent|to .*))?|closing conditions|conditions precedent.*|conditions to closing)",
    "closing": r"(?:the )?closings?(?: (?:date|deliver(?:y|ies)|time|costs?).*)?|time and place of closing|deliveries at closing",
    "use_of_proceeds": r"use of (?:proceeds|loan proceeds|advances)(?: .*)?|application of proceeds",
    "events_of_default": r"(?:events? of )?defaults?(?: (?:defined|by .*))?|events of default.*|breach(?: of agreement)?|acceleration(?: .*)?|cross default",
    "liens": r"(?:limitations? on |negative pledge |no |permitted )?liens(?: .*)?|encumbrances|negative pledge",
    "indebtedness": r"(?:limitations? on |incurrence of |permitted )?(?:indebtedness|debt|additional indebtedness)(?: .*)?",
    "subordination": r"subordination(?: .*)?|agreement to subordinate|attornment|estoppel certificates?|non ?disturbance",
    "guaranty": r"(?:the |unconditional |subsidiary )?(?:guarant(?:y|ee|ees|ies))(?: (?:absolute.*|of (?:payment|obligations|performance).*|unconditional))?|obligations (?:absolute|unconditional).*",
    "security_interest": r"(?:grant of |creation of )?security interests?(?: .*)?|collateral(?: .*)?|grant of security|release of collateral|pledge",
    "prepayment": r"(?:optional |voluntary |mandatory )?(?:prepayments?|redemptions?)(?: .*)?|optional redemption",
    "financial_reporting": r"(?:delivery of |annual |quarterly )?financial (?:statements?|information|reports?|reporting)(?: .*)?|reports?|reporting(?: requirements)?|compliance certificates?|sec reports.*",
    "litigation": r"(?:no |absence of |pending )?(?:material )?(?:litigations?|legal proceedings|actions|proceedings)(?: .*)?|no litigation",
    "no_conflicts": r"(?:no |non ?|absence of )?(?:conflicts?|contravention|violations?|conflicting agreements|breach or violation)(?: (?!of (?:interests?|laws?)\b).*)?|noncontravention|no defaults?",
    "authority": r"(?:(?:corporate |due )?(?:power|authority|authorization|authorizations)(?: .*)?|due (?:authorization|execution).*|binding obligations?|enforceability|enforceable obligations?|authorization enforce(?:ment|ability)|power and authority.*|valid and binding.*)",
    "organization": r"(?:due |corporate )?(?:organization(?: .*)?|existence(?: (?:and|of (?:the )?company).*)?|incorporation|good standing(?: .*)?|formation(?: of (?:the )?(?:company|partnership|trust).*)?|qualification(?: .*)?)|(?:maintenance|preservation) of (?:corporate )?existence.*|corporate (?:existence|status).*",
    "consents_approvals": r"(?:governmental |required |third party |no )?(?:consents?|approvals?|consents and approvals|governmental (?:approvals?|authorizations?|consents?))(?: (?:required|of .*|and (?:approvals|filings).*))?|regulatory approvals?|permits(?: .*)?|licenses and permits",
    "capitalization": r"(?:capitalization|capital stock|authorized (?:shares|stock)|common stock|outstanding shares)(?: .*)?",
    "subsidiaries": r"(?:formation of |additional )?subsidiaries(?: .*)?",
    "solvency": r"solvency(?: .*)?",
    "compliance_with_laws": r"(?:compliance(?: with (?:all |applicable )?(?:laws?|legal requirements|regulations|law and .*|laws and .*|governmental.*))|legal compliance|compliance|laws and regulations|compliance with securities laws.*|export(?: controls?| compliance).*)",
    "anti_corruption": r"prevention of (?:bribery|corruption|fraud)(?: .*)?|(?:anti ?corruption|anti ?bribery|foreign corrupt practices|fcpa|sanctions|ofac|anti ?money laundering|anti ?terrorism|patriot act|usa patriot act|money laundering)(?: .*)?",
    "environmental": r"(?:environmental|hazardous (?:materials?|substances?|waste))(?: .*)?",
    "erisa": r"(?:certain |compliance with )?erisa(?: .*)?|employee benefit plans",
    "affiliate_transactions": r"(?:transactions|dealings|agreements|contracts) with (?:affiliates|related parties|interested persons)|(?:affiliate|related party|affiliated) transactions|limitations? on transactions with affiliates",
    "brokers": r"(?:no )?(?:brokers?|finders?|brokerage)(?: .*)?",
    "duties": r"(?:(?:position|title|duties|responsibilities|services|scope of (?:services|work)|employment|engagement|appointment|statement of work|job duties|duties and responsibilities|positions? and duties|duties of .*|nature of services|performance of services)(?: (?:and|of) (?:duties|responsibilities|services|employment|position|acceptance).*)?)",
    "salary": r"(?:annual )?(?:base )?salary(?: .*)?|base compensation",
    "bonus": r"(?:annual |incentive |signing |performance |retention )?bonus(?:es)?(?: .*)?|incentive compensation",
    "benefits": r"(?:employee |other |fringe |welfare |additional )?(?:benefits|benefit plans?|fringe benefits|perquisites|benefit programs)(?: .*)?",
    "vacation": r"(?:vacations?|paid time off|holidays|sick leave|leave)(?: .*)?",
    "severance": r"severance(?: (?:pay|payments?|benefits?|compensation).*)?",
    "death_disability": r"(?:termination (?:upon|by reason of|due to|on) )?(?:death|disability|death or disability|disability or death|permanent disability|retirement)(?: (?:of|or|benefits?).*)?",
    "vesting": r"(?:accelerated )?vesting(?: .*)?|acceleration of vesting",
    "forfeiture": r"(?:forfeitures?|claw ?backs?|recoupment|compensation recovery)(?: .*)?",
    "section_409a": r"(?:compliance with )?(?:internal revenue )?(?:code )?(?:section )?409a(?: .*)?|deferred compensation",
    "equity_exercise": r"(?:(?:method|manner) of exercise(?: .*)?|exercise|exercise (?:price|period)(?: .*)?|(?:option|exercise|conversion) price|exercise of (?:the )?(?:options?|warrants?|stock options?|awards?|conversion)(?: .*)?|conversion(?: .*)?)",
    "transfer_restrictions": r"(?:restrictions? on |limitations? on )(?:transfers?|transferability|resales?)(?: .*)?|transfers?(?: of (?:the )?(?:shares?|securities|stock|options?|awards?|interests?|warrants?|notes?|units?)(?: .*)?)?|transferability(?: .*)?|non ?transferability(?: .*)?|nontransferability(?: .*)?|transfer restrictions(?: .*)?|legends?|restrictive legends?|restricted securities|lock ?up(?: .*)?|market stand ?off.*",
    "stockholder_rights": r"(?:no )?(?:rights as (?:a )?(?:stock|share)holders?|(?:voting|dividend|stockholder|shareholder) rights|no rights as (?:a )?(?:stock|share)holders?|dividends?|voting)(?: .*)?",
    "adjustments": r"(?:adjustments?|anti ?dilution)(?: .*)?",
    "no_employment_right": r"(?:no (?:right|guarantee|contract) (?:to|of|for) (?:continued )?(?:employment|service)|at will(?: employment)?|employment at will|no employment (?:rights|contract)|no right to continued .*)(?: .*)?",
    "registration_rights": r"(?:registration rights|registration(?: (?:procedures|statement).*)?|piggyback registration.*|demand registration.*|expenses of registration)",
    "plan_administration": r"(?:administration(?: of (?:the )?plan)?|eligibility(?: and participation)?|participation|purpose of (?:the )?plan|plan administration|powers of the (?:committee|administrator))",
    "release": r"(?:general |mutual )?releases?(?: (?:of (?:all )?(?:claims|liability)|by .*))?|covenant not to sue",
    "cooperation": r"(?:mutual )?cooperation(?: .*)?|(?:reasonable )?assistance",
    "recitals": r"recitals?|background|whereas|witnesseth|preamble|preliminary statements?|introduction",
    "delivery": r"(?:deliver(?:y|ies)|shipments?|shipping|title and risk of loss|risk of loss|delivery (?:terms|schedule|of (?:products?|goods|equipment)))(?: .*)?|passage of title",
    "acceptance_testing": r"(?:acceptance (?:testing|tests?|criteria|procedures?|of (?:products?|deliverables|services|goods))|inspection and acceptance|testing|rejection|orders|purchase orders|forecasts?|order procedures?|specifications)",
    "rent": r"(?:base |additional |minimum |annual |monthly )*rent(?:al|als)?(?: .*)?|operating (?:expenses|costs)",
    "security_deposit": r"security deposits?|deposits?",
    "premises": r"(?:use of |leased |the )*premises(?: .*)?|quiet enjoyment|parking|utilities(?: .*)?|signs|signage|permitted uses?|holding over|holdover|surrender(?: of .*)?|landlord s? ?access|common areas?",
    "repairs_alterations": r"(?:maintenance and repairs?.*|maintenance of (?:the )?(?:premises|property|properties|building).*|repairs?(?: .*)?|alterations(?: .*)?|tenant improvements|repairs and maintenance)",
    "casualty_condemnation": r"(?:casualty|condemnation|eminent domain|damage (?:or|and) destruction|destruction(?: (?!of confidential|of information|of records|of documents).*)?|fire or other casualty|takings?)(?: .*)?",
    "agent_provisions": r"(?:(?:successor|resignation of|removal of|appointment of|reliance by|duties of|rights of|exculpation of|indemnification of|replacement of|non ?reliance on)(?: \w+)* (?:agents?|trustees?|lenders?|servicer|custodian)(?: .*)?|(?:the )?(?:administrative |collateral |paying |escrow |warrant |rights |depositary )*(?:agent|trustee)(?: .*)?|rights as a lender(?: .*)?|exculpatory provisions|defaulting lenders?|appointment and authority)",
    "increased_costs": r"(?:increased costs|yield protection|capital (?:adequacy|requirements)|illegality|inability to determine .*rates?|breakage|funding losses|compensation for losses)(?: .*)?",
    "grant_funding": r"(?:grant (?:funding|payments?|terms|conditions|period|claims?|recovery)|(?:payment|recovery|withholding|use|amount) of (?:the )?(?:grant|grant funding|funding)|eligible (?:expenditure|costs)|(?:un ?spent) (?:grant|funds|funding)|match(?:ed)? funding)(?: (?!date|price|of).*)?",
    "staff_transfer": r"(?:tupe|transfer of (?:undertakings|employees|staff)|(?:staff|employee|staffing) transfers?|transferring employees|employees and pensions|staffing information)(?: .*)?",
    "freedom_of_information": r"(?:freedom of information|foia?|environmental information regulations|transparency|public records)(?: .*)?",
    "equality": r"(?:equality|equal (?:opportunit(?:y|ies)|employment opportunity)|(?:non ?|no |anti ?)discrimination|diversity|affirmative action|harassment)(?: .*)?",
    "service_levels": r"(?:service (?:levels?|credits?|standards?)|performance (?:standards?|indicators?|metrics|monitoring|management|deductions)|key performance indicators|kpis?|slas?|uptime|quality standards?|standards? of performance|improvement plans?|rectification plan)(?: .*)?",
    "order_of_precedence": r"(?:order of (?:precedence|priority)|precedence|priority of documents|conflicting (?:provisions|terms)|inconsistenc(?:y|ies)|conflicts? (?:with|between|among) (?:other )?(?:the )?(?:agreements?|documents?|terms|provisions|plan).*|controlling (?:agreement|document|provisions|terms))(?: .*)?",
    "exit_management": r"(?:exit (?:management|plan(?:ning)?|assistance|strategy|arrangements|administration)|exit|hand ?over|transition (?:services|assistance|plan)|transition|transitional (?:services|assistance))(?: .*)?",
    "business_continuity": r"(?:business continuity|disaster (?:recovery|plan)|contingency plan(?:ning)?)(?: .*)?",
    "change_control": r"(?:change (?:control|requests?|orders?|management|procedures?|in scope)|changes? in (?:laws?|scope|services|the services|legislation)|changes to (?:the )?(?:services|scope|specifications?|requirements)|variation procedure|contract change(?: .*)?)(?: .*)?",
    "minimum_purchase": r"(?:minimum (?:purchases?|orders?|volumes?|commitments?|quantit(?:y|ies)|sales|spend|royalt(?:y|ies)|guarantees?|annual .*|purchase .*)|purchase (?:commitments?|requirements)|(?:sales )?quotas?|take or pay|volume commitments?)(?: .*)?",
    "governance": r"(?:governance|(?:joint )?(?:steering|project|advisory|development|commerciali[sz]ation|coordination|operating) committees?|contract (?:management|managers?)|(?:project|contract|designated|party) representatives?|project managers?|key (?:personnel|staff)|account managers?|relationship managers?)(?: .*)?",
    "conflicts_of_interest": r"(?:no |potential |avoidance of )?conflicts? of interests?(?: .*)?",
    "health_safety": r"(?:health and safety|safety|occupational health|safeguarding|child protection|accidents?|safety (?:and .*|requirements|regulations))(?: .*)?",
}

_COMPILED: Final = {kind: re.compile(pattern) for kind, pattern in ALIASES.items()}
# Captions that say nothing about the content: neither a type nor "none of these".
_EMPTY: Final = re.compile(
    r"(?:(?!(?:vat|tax)$)[a-z]{1,3}|(?:the|this|all|each|any|other|certain|general|miscellaneous|additional|further|"
    r"section|article|exhibit|ex|schedule|annex|appendix|form|page|table|source|now|if|upon|except|"
    r"notwithstanding|during|with|for|unless|without|to|from|company|employee|employer|borrower|lender|"
    r"tenant|landlord|seller|buyer|purchaser|trustee|agent|party|parties|licensee|licensor|agreement|"
    r"covenants|obligations|provisions|rights|limitations?|restrictions|exceptions|procedures?|effect|"
    r"information|disclosures?|acknowledge?ments?|execution|name|date|dated|number|general provisions|"
    r"miscellaneous provisions|other provisions|terms and conditions|terms|purpose|use|security|"
    r"entire|governing|financial|legal|corporate|intellectual|independent|confirmation|binding|events|"
    r"subject|right|note|plan|stock|shares|change|changes|applicable|neither|effective|in general|failure|"
    r"performance|enforcement|access|certificate|exclusions|purchase|warrant|award|application|"
    r"(?:negative|affirmative|restrictive|other|certain|additional) covenants|execution version|execution copy|"
    r"table of contents|exhibits|quicklinks|other agreements|agreements|contracts|options?|participant|"
    r"filed by .*|reservation|replacement|page \d+)(?: [ivx0-9]{1,4})?)"
)


def normalise(caption: str) -> str:
    """Return a caption in lower case with single spaces and no punctuation."""
    return re.sub(
        r"[^a-z0-9]+", " ", caption.lower().replace("\u2019", "'").replace("'s", " s")
    ).strip()


def _single(part: str) -> str | None:
    for kind, pattern in _COMPILED.items():
        if pattern.fullmatch(part):
            return kind
    return None


# Headings with "and" that name one subject, not two.
_ONE_SUBJECT: Final = re.compile(
    r"representations? and warrant(?:y|ies).*|(?:costs|fees) and expenses.*|successors? and assigns.*|"
    r"books and records.*|power and authority.*|headings and .*|.* and similar .*"
)


_LATE_INTEREST: Final = re.compile(r"(?:interest on )?(?:late|overdue) (?:payments?|sums|amounts)")


@lru_cache(4096)
def types_of(caption: str) -> frozenset[str] | None:
    """Return the types a caption names.

    An empty set means it clearly names something outside the taxonomy.
    ``None`` means the caption does not settle it, so the clause is not used.
    """
    text = normalise(caption)
    text = re.sub(r"^(?:section|article)? ?[0-9ivx]{1,4} (?=[a-z]{3})", "", text)
    if not text or _EMPTY.fullmatch(text):
        return None
    if _LATE_INTEREST.fullmatch(text):
        return frozenset({"interest", "payment"})
    if not _ONE_SUBJECT.fullmatch(text):
        found = {_single(p) for p in re.split(r" and ", text)}
        if len(found) > 1 and None not in found:
            return frozenset(k for k in found if k)
    # A list of topics joined by ";" or "," is split first, then a pair joined by "and".
    for pieces in (
        [text] if not re.search("[;,/&]", caption) else [],
        [normalise(p) for p in re.split(r"\s*[;,/&]\s*(?:and\s+)?", caption)],
        list(re.split(r" (?:and|or) ", text)),
    ):
        named = {_single(p) for p in pieces if p}
        if named and None not in named:
            return frozenset(k for k in named if k)
    whole = _single(text)
    if whole:
        return frozenset({whole})
    known = any(_single(w) for w in (*text.split(), *re.split(r" (?:and|or|of) ", text)))
    return None if known else frozenset()


_VALUE = (
    r"(?!\s*(?:and|or|of the)\b)[^\n]{0,30}?"
    r"(?:\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty)\b)"
)
_FORM_LINES: Final = {
    kind: re.compile(rf"^[ \t]*(?:[-*\u2022|][ \t]*)?(?=[A-Z])(?i:{pattern})", re.MULTILINE)
    for kind, pattern in {
        "governing_law": r"(?:governing|applicable) law(?: and jurisdiction)?"
        r"[ \t]*(?:[:|\t-][ \t]*(?=[^\s\d])|(?=(?:the )?(?:laws? of|state of|england|scotland)\b))",
        "term": r"(?:(?:(?:minimum|initial|contract(?:ual)?|lease|licen[cs]e|agreement) )?"
        rf"(?:term|duration)\b|contract period)[ \t]*[:|\t-]?{_VALUE}[^\n]{{0,12}}?"
        r"(?:years?|months?|weeks?|days?)\b"
        r"|(?:expiry|end) date[ \t]*[:|\t-][^\n]{0,30}?\d",
        "termination": rf"(?:notice period|period of notice)[ \t]*[:|\t-]?{_VALUE}[^\n]{{0,12}}?"
        r"(?:months?|weeks?|days?)\b",
        "rent": r"(?:(?:annual|yearly|monthly|initial|principal) )?rent[ \t]*[:|\t-]?[ \t]*"
        r"(?:[\u00a3$\u20ac]|a peppercorn|one peppercorn)",
        "security_deposit": r"(?:security |rent )?deposit[ \t]*[:|\t-]?[ \t]*[\u00a3$\u20ac]",
    }.items()
}


def form_lines(text: str, start: int, end: int) -> dict[str, tuple[int, int]]:
    """Find lines of a form or table such as "Notice period: 3 months", with their types."""
    found = {}
    for kind, pattern in _FORM_LINES.items():
        if match := pattern.search(text, start, end):
            stop = text.find("\n", match.end(), end)
            line = text[match.start() : end if stop == -1 else stop]
            first = match.start() + len(line) - len(line.lstrip())
            found[kind] = (first, first + len(line.strip()))
    return found
