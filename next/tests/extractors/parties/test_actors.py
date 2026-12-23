# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - quotes and dashes as contracts print them
"""Documents that name a party only by what it has to do. All names are invented."""

from lexnext.extractors.parties import extract_parties


def _labels(text: str) -> list[set[str]]:
    return [
        {a.text.lower() for a in p.aliases} | ({p.name} if p.name else set())
        for p in extract_parties(text).parties
    ]


def test_statutory_conditions_give_both_sides():
    text = (
        "SCHEDULE 4\nThe conditions\n1. The crofter shall pay the rent to the landlord.\n"
        "2. The crofter shall not sublet without the consent of the landlord.\n"
        "3. The crofter shall repair the fences.\n4. Access by the landlord is allowed at noon.\n"
        "5. Notice to the landlord is in writing.\n6. The rent shall be fixed each year.\n"
    )
    sides = _labels(text)
    assert len(sides) == 2
    assert {"crofter"} <= sides[0]
    assert {"landlord"} <= sides[1]


def test_government_clause():
    text = (
        "Price Adjustment (MAY 2031)\n(a) The Contractor warrants that the prices are fair.\n"
        "(b) The Contracting Officer will adjust the price. The Government is not liable for more.\n"
        "(c) The Contractor shall keep records and the Contractor shall show them on request.\n"
    )
    sides = _labels(text)
    assert len(sides) == 2
    assert {"contractor"} in sides
    assert {"contracting officer", "government"} in sides


def test_bond_with_blanks():
    text = (
        "Bond for Boats\n________, as principal, and ________, as surety, are held and firmly bound. "
        "The principal has imported a boat. The principal will pay the duty. The surety will pay "
        "if the principal does not. The surety is liable in full.\n"
    )
    assert _labels(text) == [{"principal"}, {"surety"}]


def test_letter_that_labels_its_reader():
    text = (
        "Dear Sir/Madam\nWe are sending you (the “Licensor”) this letter on behalf of "
        "Alder Rail (AR2) Limited (“AR2 Ltd”) about the survey.\n"
        "AR2 Ltd shall repair any damage. The Licensor shall give access. The Licensor agrees.\n"
    )
    sides = _labels(text)
    assert len(sides) == 2
    assert any("licensor" in s for s in sides)


def test_pledge_in_the_first_person():
    text = (
        "SERVICE AGREEMENT\nI hereby agree to serve the [AGENCY] for three years. I understand that "
        "I must repay the [AGENCY] if I leave. I agree to give notice.\n"
        "Signature of employee: ____\n"
    )
    sides = _labels(text)
    assert any("employee" in s for s in sides)
    assert any("[agency]" in s for s in sides)


def test_names_under_a_heading():
    text = (
        "SCHEDULE 1\nPARTIES TO THE COLLECTIVE AGREEMENT\n1. The Employer:\n- Alder Ropes Limited.\n"
        "2. Representing Employees:\n- The Dock and General Makers Union.\n- The Rope Makers Union.\n"
        "SCHEDULE 2\nGUARANTEE PAYMENTS\n1. This agreement covers all staff of the Rope trade.\n"
    )
    parties = extract_parties(text).parties
    assert [p.name for p in parties] == [
        "Alder Ropes Limited",
        "Dock and General Makers Union",
        "Rope Makers Union",
    ]
    assert parties[0].role == "Employer"


def test_bodies_with_and_in_their_names():
    text = (
        "This Memorandum of Understanding is made between the Health and Safety Executive (HSE), the "
        "Harbour and Lighthouse Agency (HLA) and the Boat Accident Investigation Branch (BAIB). "
        "The HSE will lead.\n"
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "Health and Safety Executive",
        "Harbour and Lighthouse Agency",
        "Boat Accident Investigation Branch",
    ]


def test_parties_known_by_initials():
    text = (
        "Memorandum of Understanding between DXQL and NHBQ\nNHBQ has given DXQL data. DXQL and NHBQ "
        "wish to go on. NHBQ will send the data to DXQL each month.\n"
    )
    assert [p.name for p in extract_parties(text).parties] == ["DXQL", "NHBQ"]


def test_undertaking_has_a_giver_and_a_taker():
    text = (
        "Undertaking given by FDQ to the Office of Tests and Examinations Regulation (Oftest) under "
        "Condition 8.\nFDQ undertakes to check its centres. FDQ will report to Oftest.\n"
    )
    assert [p.name for p in extract_parties(text).parties] == [
        "FDQ",
        "Office of Tests and Examinations Regulation",
    ]


def test_share_plan_does_not_turn_staff_into_parties():
    text = (
        "ALDER FOODS, INC. 2031 STOCK INCENTIVE PLAN\n1. Purpose. Alder Foods, Inc. rewards staff.\n"
        "2. An employee may join. The employee shall choose. The employee will sign.\n"
        "3. The agent shall hold the shares. The agent may sell. The agent will report.\n"
    )
    assert [p.name for p in extract_parties(text).parties] == ["ALDER FOODS, INC."]


def test_heading_that_goes_on_after_a_name_leaves_no_space_in_it():
    text = (
        "EXCHANGE OF NOTES BETWEEN THE GOVERNMENT OF THE REPUBLIC OF ALDERIA AND THE GOVERNMENT OF "
        "THE REPUBLIC OF BOREA \nCONCERNING THE CLEARANCE OF ARREARS\n\nThe Government agrees.\n"
    )
    parties = extract_parties(text).parties
    assert [p.name for p in parties][-1] == "GOVERNMENT OF THE REPUBLIC OF BOREA"
    assert all(text[p.start : p.end] == text[p.start : p.end].strip() for p in parties)


def test_blank_names_stay_apart():
    text = (
        "MODEL AGREEMENT\nTHIS AGREEMENT is made BETWEEN:\n\n(1) [INSERT NAME], whose offices are at "
        "[insert address] (the Institution); and\n\n(2) [INSERT NAME] [LIMITED], a company of [address] "
        '("[the Mutual]")\n\nBACKGROUND\n\nThe Institution shall pay the Mutual.\n'
    )
    assert [(p.name, p.role) for p in extract_parties(text).parties] == [
        (None, "Institution"),
        (None, "Mutual"),
    ]


def test_blank_and_named_party_in_a_list():
    text = (
        'BETWEEN:\n(1) [AUTHORITY] whose premises are [address] (the "Authority");\n'
        '(2) THE SECRETARY OF STATE FOR EDUCATION whose office is at 1 Quay Street ("DFE"); and\n'
        '(3) [ACADEMY] (company number []) of [address] ("Academy").\nWHEREAS\nThe Authority pays.\n'
    )
    parties = extract_parties(text).parties
    assert [p.name for p in parties] == [None, "THE SECRETARY OF STATE FOR EDUCATION", None]
    assert [p.aliases[0].text for p in parties] == ["Authority", "DFE", "Academy"]


def test_label_after_a_dash():
    text = (
        "DATA AGREEMENT\nBETWEEN\n(1) Alder Care Contracting\n Situated at Quay House, Leeds - "
        "“the Data Controller”; and\n(2) Birch Research International Ltd\n Registered Number 1234567 of "
        "Leeds - “the Data Processor”\nRECITALS\nThe Data Processor shall keep the data safe.\n"
    )
    assert [(p.name, p.role) for p in extract_parties(text).parties] == [
        ("Alder Care Contracting", "Data Controller"),
        ("Birch Research International Ltd", "Data Processor"),
    ]


def test_every_seller_in_a_list_of_people():
    text = (
        "STOCK PURCHASE AGREEMENT\nThis agreement is made by and among Ann Reed, Bo D'Lee, Cy Marsh and "
        "Dee Fox,\nindividuals (each a “Seller”, and collectively, the “Sellers”), and Eve Hill, an "
        "individual (the “Purchaser”).\n\nPRELIMINARY STATEMENTS\n\nA. Sellers own the shares of "
        "Alder Ventures, Ltd., a Nevada corporation (the “Company”).\n"
    )
    assert [(p.name, p.role) for p in extract_parties(text).parties] == [
        ("Ann Reed", "Seller"),
        ("Bo D'Lee", "Seller"),
        ("Cy Marsh", "Seller"),
        ("Dee Fox", "Seller"),
        ("Eve Hill", "Purchaser"),
    ]


def test_common_words_inside_company_names():
    text = (
        "This Agreement is made by and between Northgate Re Holdings Ltd., a Bermuda company (the "
        "“Company”), and Cedar All\nStar GP LLC, a Delaware limited liability company (the “Selling\n"
        "Stockholder”).\n\nWHEREAS the Company pays.\n"
    )
    assert [(p.name, p.role) for p in extract_parties(text).parties] == [
        ("Northgate Re Holdings Ltd.", "Company"),
        ("Cedar All Star GP LLC", "Selling Stockholder"),
    ]


def test_authority_named_in_a_definitions_table():
    text = (
        "CONTRACT\nThe Contractor shall deliver. The Contractor must report. The Contractor will bill.\n"
        "The Authority shall pay. The Authority may audit. The Authority must act.\n"
        "“Authority”\nMeans The Secretary of State for Defence acting through its laboratory\n"
    )
    names = {p.name: p.role for p in extract_parties(text).parties}
    assert names == {None: "Contractor", "Secretary of State for Defence": "Authority"}


def _names(text: str) -> list[tuple[str | None, str | None]]:
    return [(p.name, p.role) for p in extract_parties(text).parties]


def test_label_of_the_signatory_below_goes_to_who_signs():
    text = (
        "STOCK PURCHASE AGREEMENT\nThis agreement is made by and between Alder Oil, Inc., a Delaware "
        'corporation ("Buyer"), and the signatory below ("Seller").\n\nSeller shall sell the shares.\n\n'
        "IN WITNESS WHEREOF\n\nALDER OIL, INC.\nBy: /s/ Ann Reed\nName: Ann Reed\nTitle: President\n\n"
        "BIRCH CAPITAL LLC\nBy: /s/ Bo Lee\nName: Bo Lee\nTitle: Manager\n"
    )
    assert _names(text) == [("Alder Oil, Inc.", "Buyer"), ("BIRCH CAPITAL LLC", "Seller")]


def test_undersigned_keeps_its_own_label():
    text = (
        'This Agreement is between Alder Oil, Inc. (the "Company") and the undersigned (the '
        '"Subscriber"). The Subscriber shall pay.\n'
    )
    assert _names(text) == [("Alder Oil, Inc.", "Company"), (None, "Subscriber")]


def test_merge_field_is_a_blank_name():
    text = (
        "UNIT AGREEMENT\nThis agreement is made on <<Grant Date>> between Alder Oil, Inc. (the "
        '"Company") and <<Name>> (the "Employee"). Section 409A and the Pay Committee apply.\n'
    )
    assert _names(text) == [("Alder Oil, Inc.", "Company"), (None, "Employee")]


def test_we_and_you_in_the_definitions():
    text = (
        "GRANT TERMS\n“We”, “Us” and “Our” means the Minister for Parks.\n“You” means the body named "
        "in the offer.\nThe Lake Commission has published a note. The Lake Commission wrote it.\n"
        "We will pay the Grant. You must keep records. You must not sell. You will report.\n"
    )
    first, second = extract_parties(text).parties
    assert first.name == "Minister for Parks"
    assert first.aliases[0].text == "We"
    assert second.aliases[0].text == "you"


def test_we_as_and_you_as():
    text = (
        "We, as Freeholder, write to you, as Developer, about the survey. We grant you a licence. "
        "You shall repair the wall. You must give notice. You shall insure.\n"
    )
    assert _names(text) == [(None, "Freeholder"), (None, "Developer")]


def test_title_page_of_blank_names():
    text = (
        "UNDERTAKING\n (1) [INSERT NAME OF OWNER]\n (2) [INSERT NAME OF LEASEHOLDER]\n\n TO\n"
        " (3) [INSERT NAME OF COUNCIL]\n\nThe Owner shall pay the Council.\n"
    )
    assert _names(text) == [(None, "Owner"), (None, "Leaseholder"), (None, "Council")]


def test_initials_and_nicknames_stay_in_a_name():
    for name in ("Ann E Reed", "J. Cy Marsh", "Bo (Robert) Lee", "Neil Page"):
        text = (
            "EMPLOYMENT AGREEMENT\nThis agreement is made by and between Alder Oil, Inc., a Delaware "
            f"corporation (the “Company”), and {name} (the “Executive”).\nThe Company shall pay.\n"
        )
        person = extract_parties(text).parties[1]
        assert (person.name, person.kind) == (name, "individual")
