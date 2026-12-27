# SPDX-License-Identifier: MIT
"""Word lists. Everything is lower case."""

from __future__ import annotations


def word_set(s: str) -> frozenset[str]:
    """Read a list of words separated by white space."""
    return frozenset(s.split())


MODALS = word_set("shall must will may can cannot should")
DETERMINERS = word_set(
    "the a an any each every either neither no all both such this that these those its his "
    "her their our your my one another some certain"
)
PRONOUNS = word_set("it they he she we you i")
CONJ = word_set("and or but nor yet")
PREPOSITIONS = word_set(
    "of in on at by for from to with without within under upon during before after until "
    "through between among against into onto over per via about above below across along "
    "despite except following including regarding concerning respecting pursuant than as "
    "toward towards throughout notwithstanding"
)
SUBORDINATORS = word_set(
    "if when whenever where wherever unless until while whether because since although though "
    "once as"
)
RELATIVES = word_set("which who whom whose that")
NEG_DETERMINERS = word_set("no neither none nobody")

ADVERBS = word_set(
    "also then thereafter not now only otherwise further furthermore always never ever "
    "hereafter forthwith however therefore thereupon again either both solely thus likewise "
    "still already in-good-faith all each hereby herein nevertheless nonetheless immediately "
    "soon at-least fully together instead additionally sometimes itself themselves himself "
    "herself jointly severally well"
)
NOT_ADVERBS = word_set(
    "apply supply comply reply rely multiply imply ally rally tally assembly family only"
)

# People and bodies that can hold a duty or a right.
PERSON_NOUNS = word_set(
    "licensors surety sureties "
    "police governments states school schools college organisation organisations organization "
    "organizations trustee trustees regulator regulators custodian custodians declarant signatory "
    "signatories undersigned accommodation ministers minister inspectorate registrar "
    "official officials applicant applicants "
    "party parties company companies corporation bank banks client clients customer customers "
    "supplier vendor agent agents affiliate affiliates subsidiary subsidiaries person persons "
    "individual entity entities employee employees personnel staff director directors officer "
    "officers board chairman chair committee commissioner consultant consultants contractor "
    "subcontractor subcontractors licensee licensor sublicensee sublicensees franchisee "
    "franchisor distributor distributors reseller resellers dealer manufacturer manufacturers "
    "seller sellers buyer buyers purchaser landlord tenant lessor lessee borrower lender "
    "lenders guarantor trustee servicer investor investors shareholder shareholders "
    "stockholder stockholders holder holders member members partner partners representative "
    "representatives user users subscriber subscribers provider providers operator owner "
    "owners sponsor sponsors host publisher author artist athlete executive professional "
    "physician hospital university institution government authority authorities agency "
    "agencies court courts arbitrator arbitrators tribunal mediator auditor auditors "
    "inspector inspectors assessor assessors nominee nominees "
    "accountant accountants insurer insurers attorney attorneys counsel advisor advisors "
    "adviser advisers successor successors assignee assignees assignor assigns transferee "
    "transferor recipient discloser firm group team management manager managers president "
    "secretary treasurer chief venture jv debtor creditor obligor obligee indemnitee "
    "indemnitees indemnitor indemnitors claimant respondent mortgagee underwriter "
    "underwriters broker brokers carrier shipper consignee consignor developer developers "
    "builder architect engineer engineers customer's cooperator trust foundation association "
    "council department ministry everyone anyone nobody neither participant participants "
    "grantor grantors grantee grantees tenants landlords lessors lessees borrowers licensees "
    "licensors trustees organisation organisations organization organizations governments "
    "union unions applicants contractors "
    "state commonwealth commission administration bureau treasury embassy congress nation nations "
    "tribe tribes delegation councils institute institutions ombudsman society societies "
    "associations confederation coalition beneficiary beneficiaries plaintiff plaintiffs "
    "defendant defendants resident residents dependents guest guests airline airlines "
    "parents recipients railway railroad "
    "visitor visitors student students worker workers coordinator administrator controller "
    "processor talent endorser promoter promoters merchant merchants retailer retailers "
    "wholesaler wholesalers marketer transporter producer producers designer spouse"
)
PERSON_ELLIPSIS = word_set("other others former latter neither each both either none")

# Nouns that look like people by suffix or capital letter but are things.
THING_NOUNS = word_set(
    "agreement agreements contract contracts lease license licence sublicense amendment "
    "amendments modification notice notices communication communications payment payments fee "
    "fees price prices royalty royalties invoice invoices amount amounts sum sums cost costs "
    "expense expenses tax taxes interest term terms provision provisions section sections "
    "article articles clause clauses paragraph schedule schedules exhibit exhibits appendix "
    "annex attachment attachments statement statements report reports record records book "
    "books document documents documentation information data material materials product "
    "products service services software hardware equipment system systems network website "
    "site sites server servers property properties premises facility facilities building "
    "trademark trademarks mark marks copyright patent patents technology invention inventions "
    "work works deliverable deliverables order orders request requests offer offers claim "
    "claims dispute disputes controversy action actions proceeding proceedings arbitration "
    "mediation hearing award decision judgment law laws regulation regulations rule rules "
    "right rights obligation obligations liability liabilities duty duties responsibility "
    "responsibilities remedy remedies waiver consent approval approvals acceptance rejection "
    "termination expiration renewal extension period date day days month months year years "
    "quarter time deadline breach default failure delay event events condition conditions "
    "warranty warranties representation representations covenant covenants indemnity "
    "indemnification insurance policy policies coverage certificate certificates share shares "
    "stock security securities assets asset inventory goods merchandise shipment shipments "
    "delivery deliveries sample samples specification specifications standard standards plan "
    "plans program programs project projects budget forecast forecasts schedule purchase sale "
    "sales transfer assignment assignments performance use access audit inspection "
    "inspections test tests training support maintenance installation meeting meetings vote "
    "quorum resolution number letter paper computer matter matters factor error errors power "
    "remainder register offer container advertising promotion promotions advertisement "
    "advertisements content copy copies name names logo result results change changes portion "
    "part parts item items balance account accounts deposit deposits refund credit credits "
    "compensation commission commissions salary bonus benefits deduction withholding failure "
    "nothing anything everything there parent-guarantee guarantee guaranty fund funds loan "
    "loans note notes bond debt cap limit limitation limitations exclusion exclusions process "
    "procedure procedures negotiation negotiations discussion effect validity enforceability "
    "interpretation construction counterpart counterparts signature signatures headings "
    "heading captions language version english territory market ad ads media employment "
    "engagement relationship appointment transaction transactions closing effort efforts "
    "vessel cargo gas oil commodity crew vehicle uniform booth banner banners display "
    "displays signage matter copy sublicenses licenses jurisdiction venue attempt order"
)

# Verbs with which a thing states a legal effect. They tell nobody to act.
EFFECT_VERBS = word_set(
    "mean means survive terminate expire remain continue commence begin start end constitute "
    "inure bind prevail apply govern control affect limit relieve belong vest extend run "
    "cease become supersede replace impair diminish operate accrue lapse renew result arise "
    "occur equal refer relate create confer entitle give take serve modify restrict preclude "
    "prevent prohibit reduce increase have pass revert fall attach act last deem waive "
    "satisfy discharge evidence represent excuse alter supplement form imply amend make"
)
READING_NOUNS = word_set(
    "gender genders masculine feminine neuter singular plural reference references word words "
    "term terms expression expressions headings pronoun pronouns"
)
# Verbs a thing can only satisfy through somebody's effort.
COMPLIANCE_VERBS = word_set(
    "comply contain include specify describe conform meet state identify indicate bear appear "
    "set list reference detail reflect show provide carry display consist name name require "
    "feature match cite use follow cover permit exceed"
)
EFFECT_PARTICIPLES = word_set(
    "deemed governed construed interpreted defined considered bound superseded understood "
    "entitled affected impaired treated presumed limited regarded controlled intended "
    "relieved vested enforceable excused read implied enlarged diminished constructed binding "
    "enforced given incorporated prejudiced known referred"
)
STATIVE_VERBS = word_set(
    "mean suffer constitute become differ deem realize experience benefit exceed remain"
)

BE_FORMS = word_set("be been is are was were being")
IRREGULAR_PARTICIPLES = word_set(
    "prepaid repaid overpaid "
    "made paid given sent held kept sold set shown borne done taken brought bought built "
    "begun chosen drawn driven found forgiven granted known laid left lent let lost met put "
    "read run seen sought spent split submitted taught told thrown understood undertaken "
    "withheld withdrawn won written reset cut hit hurt spread shut broken frozen spoken "
    "stolen worn overdrawn dealt binding forgotten hidden gotten got led heard bid cast fed "
    "leased bound caught grown hung mistaken rewritten shipped torn upheld"
)
NOT_PARTICIPLES = word_set(
    "need speed feed proceed exceed embed seed indeed hundred red bed agreed-upon"
)

# "shall be X": adjectives that make a rule about a thing or a payment.
BE_RULE_WORDS = word_set(
    "in due payable consistent compliant accompanied free made available substantially on "
    "accurate complete reasonable sufficient conducted equal"
)

ACK_VERBS = word_set(
    "acknowledge acknowledges acknowledged recognize recognizes understand understands"
)
PROMISE_VERBS = word_set(
    "agree agrees covenant covenants undertake undertakes promise promises commit commits "
    "pledge pledges consents"
)
WARRANT_VERBS = word_set(
    "represent represents warrant warrants guarantee guarantees certify certifies"
)
GRANT_VERBS = word_set("grants grant")
GRANTED_THINGS = word_set(
    "right rights license licence licenses sublicense option permission authority privilege access"
)

ABBREVIATIONS = word_set(
    "inc ltd co corp llc l.l.c no nos mr mrs ms dr st v vs e.g i.e etc al art sec approx cf "
    "dept div est ext fig jr sr u.s u.k p.m a.m n.a s.a plc bros attn tel para cl pty b.v n.v "
    "ave blvd rd"
)
SENTENCE_STARTERS = word_set(
    "the this these those that if in upon each either neither no any all such for except "
    "subject notwithstanding during when where unless it they he she we you both within after "
    "before at to as nothing should"
)
ACTION_VERBS = word_set(
    "alter encumber hypothecate sublet underlet publicise erect pledge "
    "pay deliver provide notify use maintain keep obtain perform comply cooperate return "
    "dispatch despatch "
    "destroy disclose assign transfer sell purchase buy indemnify defend hold reimburse "
    "furnish submit prepare make take give supply ship terminate promote market develop "
    "design manufacture install repair replace train support assist ensure cause procure "
    "execute sign file record report review inspect audit approve reject accept remove modify "
    "copy reproduce distribute license sublicense solicit employ hire engage appoint conduct "
    "carry permit allow grant refrain protect safeguard issue send receive request require "
    "bear assume invoice negotiate consult inform advise implement establish create operate "
    "pursue remit refund credit deposit insure cease discontinue complete undertake meet "
    "participate attend contribute respond correct remedy cure restore enter advertise "
    "display collect withhold deduct offset set arrange coordinate manage monitor supervise "
    "verify test evaluate retain place order name add credit handle store host register "
    "enforce prosecute adopt post publish produce commence not do offer elect act adjust "
    "challenge contest agree consent communicate spend charge withdraw substitute suspend "
    "select choose determine prohibit acquire cancel extend renew afford exercise retrieve "
    "enable access write help destroy recover seek bring settle commit confirm acknowledge "
    "interfere compete disparage reveal divulge authorize direct instruct schedule upgrade "
    "update deploy integrate link recruit rent lease sublease occupy"
)

# These additional acts also name things outside labelled instructions.
LIST_VERBS = ACTION_VERBS | word_set(
    "appeal apply archive demand invoke refer refuse restart reverse waive"
)
BE_RIGHT = word_set(
    "eligible entitled permitted allowed authorized authorised free licensed empowered"
)
BE_DUTY = word_set(
    "required obligated obliged responsible liable bound accountable obligation committed"
)
BE_BAN = word_set("prohibited precluded restricted barred forbidden enjoined")
BE_RELIEF = word_set("relieved released discharged excused exempt")
HAVE_RIGHT = word_set(
    "right rights option ability authority discretion opportunity power permission control "
    "licence license approval privilege access remedies recourse time days period"
)
HAVE_DUTY = word_set(
    "obligation obligations responsibility responsibilities liability liabilities duty duties"
)
ONLY_PEOPLE = word_set(
    "agree consent pay notify indemnify cooperate reimburse negotiate deliver purchase sell "
    "hire employ endeavor consult"
)
NOT_DIRECT = word_set(
    "employ hire use appoint assign identify admit cause direct select retain distribute "
    "designate elect"
)
GERUNDS = word_set("giving paying notifying providing sending informing reimbursing")
FAILURES = word_set(
    "fails fail failed failure breach breaches breached default defaults defaulted overdue "
    "late delay delays delayed unpaid outstanding nonpayment non-payment non-compliance past- "
    "due noncompliance violation violates"
)
EFFECTS = word_set(
    "bear bears accrue accrues terminate terminates constitute constitutes reduced increased "
    "forfeited suspended lapse lapses incur incurs result accelerate accelerated void become "
    "becomes subject cease ceases revert reverts"
)

MONTHS = word_set("""
    january february march april may june july august september october november december
""")

# With "of" and a name after them, these name a public body.
PUBLIC_BODIES = word_set("""
    state city county government
    town township borough village commonwealth province republic university
    department ministry secretary bank board office
""")
