# SPDX-License-Identifier: MIT
# ruff: noqa: E501  # one invented sentence a line
"""Passing words that say nothing about the whole contract, and sentences that do.

Every sentence is invented. The kinds of contract are those where passing words did harm:
work rules, mining, loans, settlements, tickets and insurance.
"""

import pytest

from lexnext import extract

CONTRACT = """SERVICES AGREEMENT
This Agreement is made on 4 May 2026 between Alder Ltd and Birch Ltd.
1. The parties shall work together on the Project.
2. {}
3. Notices shall be in writing."""


def _kinds(sentence: str) -> set[str]:
    found = extract(CONTRACT.format(sentence), locale="en", extractors=["keyfacts.rules"])
    return {x.kind for x in found} - {"contract.title"}


@pytest.mark.parametrize(
    "sentence",
    [
        "The Company shall have an annual audit performed by its accountants.",
        "The internal audit staff shall have access to any records that they need.",
        "The Company shall perform an internal audit of its compliance with this policy.",
        "During the first year, the internal auditors shall review each shop's financial records.",
        "The Agent may keep copies of the records to satisfy existing internal audit requirements.",
        "Bidders may inspect the site at their own expense before they submit bids.",
        "The Buyer shall allow time to inspect the property and prepare bids.",
        "The regulations state that officials may have access to records in connection with an audit.",
        '"Member Rights" means the right to vote and the right to inspect the Company\'s books and records.',
        "The examinations shall be made by a physician and their records shall be available for inspection.",
        "A grower may request a review of the decision at the offices of the Director.",
        "If the assignee does not allow the Buyer access to the records, the Buyer need not pay.",
        "The Agency shall appoint a contact for security and audit related issues.",
        "The City may erect, install, inspect, repair and replace water pipes on the property.",
        "The Bank Guarantee shall be valid until the 28th day after the date of completion.",
        "Employees hired on a temporary basis shall have a term not exceeding six months.",
        "The recall rights of a laid-off employee shall expire after 24 months.",
        "The warranty shall end on 1 June 2030.",
        "Cover under this policy ends on the date you reach 70.",
        "The Loan Closing Date shall be 30 June 2031.",
        "The exploration period shall be three years.",
        "The disciplinary note shall be removed after a period of 18 months.",
        "The offer shall remain open until 5 May 2027.",
        "Parental leave shall end no later than the child's first birthday.",
        "The previous collective agreement expired on 31 March 2025.",
        "The grace period shall end on 1 March 2030.",
        "The Employee's temporary assignment will end on 5 May 2028.",
        "The Trust shall continue until 1 May 2040.",
        "The Development Plan shall be valid for five years.",
        "Wage rates in this Schedule shall be effective until 31 March 2028.",
        "The security shall be extended if the works are delayed.",
        "The time for completion shall be extended by a further period of 20 days.",
        "The holding period may be extended for successive periods of one month under this Agreement.",
        "Your library card will renew automatically each year.",
        "The seniority of an employee on this Agreement continues for an additional term of six months.",
        "The advance payment security shall be renewed every six months until repaid.",
        "The Council shall make the environmental report available for inspection.",
        "Employees shall be allowed to inspect their time sheets and accounts of hours worked.",
        "The Union President may access the workplace to review the working conditions at the plant.",
        "The hall may be viewed by hirers at any time; a plan of the site is available for inspection.",
        "The claimant agrees to attend a medical examination at the offices of the doctor.",
        "The court may review the accounts of the settlement administrator.",
        "The Authority may examine the bids at its offices.",
        "The Minister may review the mining plan and the locations of the facilities.",
        "Tools must be available for inspection before each shift.",
        "The customer shall inspect the goods at the warehouse on delivery.",
        "You can ask us for a copy of the personal data and records we hold about you.",
        "The Bank may review the exchange rate and adjust the accounts.",
        "The job evaluation committee shall review each position and its records shall be kept.",
        "The Bank may deduct the insurance premium from the loan account.",
        "The employer shall provide health, dental and life insurance.",
        "Eligible employees will have long term disability insurance.",
        "If you have other insurance, you must tell us about it when you claim.",
        "Insurance cover ends when the policy is cancelled.",
        "The insurer's liability is limited to the sum insured.",
        "The Defendants' insurers will pay the settlement amount under the insurance policy.",
        "The travel allowance shall cover meals, lodging and insurance.",
        "The deposit insurance scheme shall cover the account.",
        "Proof of insurance must be shown by visitors who drive on the site.",
        "This Agreement contains the exclusive terms of employment and the only agreement of the parties.",
        "The Committee is the only body with the sole right to amend the exclusive benefits.",
        "The Class Representatives and Class Counsel shall be the exclusive agents of the Class.",
        "The Recipient shall procure all goods solely through competitive bidding.",
        "Goods shall only be purchased through national competitive bidding.",
        "The room is for the exclusive use of the staff and their representatives.",
        "Lunch shall be exclusive of the normal working day of the drivers.",
        "The State has sovereign and exclusive rights over its natural resources.",
        "The benefits in this Article are the sole and exclusive benefits that an employee has a right to.",
        "The Bank may at any time end the right of the Borrower to withdraw funds under the loan arrangement.",
        "Either party may end the mediation at any time.",
        "The Employee may cancel the engagement of a private doctor at any time.",
        "The Company may cancel an order placed under this Agreement at any time.",
        "The Agency may end any contract with a supplier at any time for convenience.",
        "A tenant may end the licence of a parking space at any time.",
        "An employee may at any time cancel the authorization for dues under this Agreement.",
        "The Employer may cancel overtime under this Agreement at any time on 24 hours' notice.",
        "The Employer shall not transfer any employee under this Agreement without his or her consent.",
        "Seniority rights are not transferable between units under this Agreement.",
        "Tickets are not transferable without our consent.",
        "Vacation days under this Agreement may not be transferred to another year without approval.",
        "The Class Member has not assigned or transferred any of its rights or claims to any person.",
        "No employee shall be required to transfer his or her duties under this Agreement without agreement.",
        "The Bank may transfer funds to its account under this Agreement without the consent of the Borrower.",
        "The Company was set up under and operates in accordance with the laws of Ghana.",
        "Holidays shall be those which apply under the laws of Ontario.",
        '"Tax" means a tax that shall apply under the laws of Kenya.',
        "The Borrower is a state enterprise established in accordance with the laws of Peru.",
        "The Union agrees that there shall be no strikes and it will not bring any action to stop work.",
        "The Employer releases the employee from duty with pay for the claims process.",
        "The Carrier shall release the goods and any claims documents to the Buyer.",
        "Data stored in the locker shall remain the property of the employee.",
        "Minerals extracted shall be the property of the Holder.",
        "Uniforms and works manuals shall remain the property of the Employer.",
        "Agents shall not solicit tips from customers.",
        "Employees shall not hold other employment that may compete with their hours of work.",
        "In the event of a merger of departments, the Employer shall notify the Union.",
        "The merger of the two bargaining units shall need the consent of the members.",
    ],
)
def test_passing_words_set_nothing_off(sentence: str) -> None:
    assert _kinds(sentence) == set()


@pytest.mark.parametrize(
    ("kind", "sentence"),
    [
        (
            "contract.insurance",
            "The Adviser warrants that it maintains, and shall continue to maintain for 6 years, professional indemnity insurance with sound insurers at reasonable rates and terms with a limit of indemnity and basis of cover of not less than $1,000,000.",
        ),
        (
            "contract.audit",
            "The Bank may inspect the Borrower's books and records at any reasonable time.",
        ),
        (
            "contract.audit",
            "The Buyer has the right to audit the Seller's accounts once a year on 10 days' notice.",
        ),
        (
            "contract.audit",
            "The Contractor shall keep its records open to inspection by the Agency.",
        ),
        ("contract.audit", "The Licensor may enter the premises to inspect the plant."),
        (
            "contract.audit",
            "The Recipient shall allow the Department, its agents and Department Internal Audit the right to inspect the records.",
        ),
        (
            "contract.audit",
            "The Recipient shall allow the Funder's audit department to inspect the records.",
        ),
        (
            "contract.audit",
            "The Funder's internal audit staff may inspect the books and records of the Recipient.",
        ),
        (
            "contract.audit",
            "The Supplier shall give the Buyer and its internal auditors access to its books and records.",
        ),
        (
            "contract.audit",
            "The Buyer may inspect the Supplier's records to carry out its audit functions.",
        ),
        (
            "contract.audit",
            "The Supplier shall retain its records and make them available for inspection by the Buyer until all audit findings are resolved.",
        ),
        (
            "contract.insurance",
            "The Contractor shall maintain public liability insurance of not less than $1,000,000.",
        ),
        (
            "contract.insurance",
            "The Tenant must keep the building insured and shall provide a copy of the insurance policy.",
        ),
        (
            "contract.insurance",
            "You must take out insurance for the vehicle before you collect it.",
        ),
        (
            "contract.exclusivity",
            "The Supplier grants the Distributor the exclusive right to sell the Products in Kenya.",
        ),
        (
            "contract.exclusivity",
            "The Buyer shall purchase all its requirements of cement solely from the Seller.",
        ),
        (
            "contract.exclusivity",
            "The Holder shall have the exclusive right to explore for minerals in the Area.",
        ),
        (
            "contract.termination",
            "Either Party may terminate this Agreement at any time on 30 days' notice.",
        ),
        (
            "contract.termination",
            "The Employer may terminate the Employee's employment at any time without cause.",
        ),
        (
            "contract.assignment",
            "Neither party may assign this Agreement without the consent of the other.",
        ),
        (
            "contract.assignment",
            "The Bank may transfer any of its rights under this Agreement to another lender.",
        ),
        ("contract.law", "This Agreement shall be governed by the laws of Kenya."),
        ("contract.law", "Any dispute shall be settled in accordance with the laws of Peru."),
        ("contract.end", "This Agreement shall remain in force until 31 March 2029."),
        (
            "contract.end",
            "The term of this collective agreement is from 1 April 2026 to 31 March 2029.",
        ),
        ("contract.end", "This Agreement shall have a term of five years."),
        ("contract.end", "The Mining Lease shall be for a term of 25 years."),
        (
            "contract.renewal",
            "This Agreement shall renew automatically for further periods of one year.",
        ),
        (
            "contract.renewal",
            "The Lease may be extended for a further period of five years at the option of the Tenant.",
        ),
        (
            "contract.warranty_period",
            "The Seller warrants the goods free from defects for 12 months.",
        ),
        (
            "contract.warranty_period",
            "The manufacturer guarantees the equipment for a period of two years against defects.",
        ),
        (
            "contract.no_challenge",
            "The Claimant agrees not to bring any claim against the Company.",
        ),
        (
            "contract.ip_ownership",
            "All inventions made under this Agreement shall be owned by the Buyer.",
        ),
        (
            "contract.non_solicit",
            "The Consultant shall not solicit the Company's employees for 12 months after the end.",
        ),
        (
            "contract.non_compete",
            "The Consultant shall not compete with the Company for one year after the end of this Agreement.",
        ),
    ],
)
def test_what_the_contract_says_is_still_found(kind: str, sentence: str) -> None:
    assert kind in _kinds(sentence)


def test_an_agent_of_an_insurer_must_hold_insurance_too() -> None:
    text = (
        "AGENCY AGREEMENT\n"
        "This Agreement is made on 4 May 2026 between Alder Mutual Insurance and Birch Agency.\n"
        "1. The Agent shall call on each policyholder. A policyholder may ask for a visit.\n"
        "2. The Agent keeps a list of policyholders and sends it to each new policyholder.\n"
        "3. The Agent will maintain valid errors and omissions insurance, with minimum limits of "
        "$1,000,000 per incident.\n"
    )
    found = extract(text, locale="en", kinds={"contract.insurance"})
    assert ["errors and omissions" in x.text for x in found] == [True]
