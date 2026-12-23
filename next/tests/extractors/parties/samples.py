# SPDX-License-Identifier: MIT
# ruff: noqa: E501 - contract text keeps its own line lengths
"""Contracts written for these tests. Names and people are invented."""

US = """MASTER SUPPLY AGREEMENT

This Master Supply Agreement (this "Agreement") is made as of May 4, 2021 (the "Effective Date") by and between
Harbor Tooling, Inc., a Delaware corporation with its principal place of business at 410 Mill Road, Suite 12,
Dayton, OH 45402 ("Supplier" or "Harbor"), and Bright Kettle LLC, a Texas limited liability company located at
77 Pine Street, Austin, TX 78701 ("Buyer") (each a "Party" and together the "Parties").

WHEREAS, Buyer sells kitchen goods; and

NOW, THEREFORE, the Parties agree as follows:

1. Supply. Supplier shall sell the Goods to Buyer. The Supplier Warranty applies. Harbor may subcontract, provided that it remains liable.
2. Notice. Either Party may end this Agreement if the other Party breaches it. If Buyer fails to pay, the other Party may suspend delivery.
3. Indemnity. Supplier shall indemnify Buyer and its affiliates.

IN WITNESS WHEREOF, the Parties have executed this Agreement.

HARBOR TOOLING, INC. BRIGHT KETTLE LLC

By: /s/ Dana Whitlow By: /s/ Omar Reyes Name: Dana Whitlow Name: Omar Reyes Title: President Title: Managing Director
"""

UK = """THIS AGREEMENT is dated 3 March 2022

PARTIES

(1) NORTHGATE RAIL LIMITED incorporated and registered in England and Wales with company number 01234567 whose registered office is at 8 Quay Street, Leeds, LS1 4DY (the "Customer"); and

(2) ISLA MACRAE of 14 Shore Road, Oban, PA34 4AB (the "Consultant").

AGREED TERMS

1. The Consultant shall provide the Services to the Customer.

Signed by TOM ASHBY for and on behalf of NORTHGATE RAIL LIMITED
"""

LETTER = """June 1, 2020

Ladies and Gentlemen:

Copper Vale Bancorp, Inc., a Maryland corporation (the "Company"), and Copper Vale Savings Bank, a federal savings bank (the "Bank"), hereby confirm their agreement with Larch, Moon & Co. (the "Agent") as follows:

Section 1. The Company engages the Agent.
"""

FORM = """Cooperation Agreement

Party A: Lotus Data Technology Co., Ltd.
Legal Representative: Wei Chen
Party B: Riverstone Leasing Co., Ltd.
Legal Representative: Li Na

1. Party A shall provide the platform to Party B.
"""

STACKED = """SPONSORSHIP AGREEMENT

This Agreement is entered into by and between Falcon Motors, Inc. ("Sponsor") and Lakeside Speedway, Ltd., a Florida limited partnership ("Speedway").

1. Sponsor shall pay Speedway a sponsorship fee.

IN WITNESS WHEREOF, the parties have signed.

LAKESIDE SPEEDWAY, LTD.

By: LAKESIDE HOLDINGS, INC., its General Partner

By: /s/ Ruth Okafor
Name: Ruth Okafor
Title: President

FALCON MOTORS, INC.

By: /s/ Peter Lindqvist
Name: Peter Lindqvist
Title: Chief Financial Officer
"""

BLANK = """This License Agreement is between Quill Software, Inc., a Nevada corporation ("Licensor"), and ____________ ("Licensee").

1. Licensor grants Licensee a license.
"""

JOINT = """This Agreement is made by and among Alder Foods, Inc. ("Alder"), Birch Foods, Inc. ("Birch" and together with Alder, the "Sellers") and Cedar Capital LLC ("Purchaser").

1. The Sellers shall sell the Shares to Purchaser. Birch shall deliver the certificates.
"""

ALL = (US, UK, LETTER, FORM, STACKED, BLANK, JOINT)

TITLE_PAGE = """SETTLEMENT AGREEMENT

BETWEEN

THE UNITED STATES OF AMERICA

AND

HARBOR CAR HIRE SYSTEMS, INC.

Background

1. This matter began with a complaint against Harbor Car Hire Systems, Inc. ("Harbor"). Harbor runs shuttle buses.
"""

SISTER_COMPANIES = """This Agreement is entered into by and between Quill Biotech LLC, with a place of business at 12 Mill Road,
Dayton, OH 45402 ("Quill"), Quill Biotech Limited, with a place of business at 9 Harbour Row, Leith ("Quill UK"),
and Tern Clinics, Inc., a Delaware corporation ("Tern"). Each of Quill and Quill UK is referred to as a "Sponsor".

IN WITNESS WHEREOF, the parties have signed.

QUILL BIOTECH LLC

By: /s/ Mara Lindqvist Name: Mara Lindqvist Title: President

QUILL BIOTECH LIMITED

By: /s/ Owen Achterberg Name: Owen Achterberg Title: Director

TERN CLINICS, INC.

By: /s/ Priya Castellanos
"""

SIGNED_ABOVE = """This Agreement is between Quill Foods Inc. ("Quill") and Tern Bakery Ltd. ("Tern").

IN WITNESS WHEREOF, the parties have signed.

Signed in agreement:   /s/ Mara Lindqvist   Mara Lindqvist   President   Tern Bakery Ltd.   Date: June 1, 2020

Signed in agreement:   /s/ Owen Achterberg   Owen Achterberg   Director   Quill Foods Inc.   Date: June 2, 2020
"""

OFFER_LETTER = """March 3, 2024

Ms. Mara Lindqvist
4 Orchard Lane
Dayton, OH 45402

Dear Mara:

We are pleased to offer you a post with Quill Foods Inc. (the "Company"). You will start on April 1, 2024 and
report to the Chief Financial Officer. The Company will pay you $9,000 a month.

/s/ Owen Achterberg
"""

NOTE = """PROMISSORY NOTE

FOR VALUE RECEIVED, Tern Bakery Ltd., a Nevada corporation (the "Borrower"), promises to pay to the order of
Quill Lending LLC (the "Lender") the sum of $50,000. The Borrower may repay the Lender early.
"""

AWARD = """STOCK OPTION AWARD

Participant: Priya Castellanos
Shares: 500

This award is granted by Quill Foods Inc. (the "Company") under its 2020 share plan.
"""

MEMO = """TO: Priya Castellanos FROM: Owen Achterberg, Chairman DATE: May 1, 2024

Quill Foods Inc. (the "Company") has approved your bonus for the year.
"""

OLD_WEB_QUOTES = """This Agreement is between Quill Foods Inc. (\x93Quill\x94) and Tern Bakery Ltd. (\x93Tern\x94). Quill pays Tern.
"""

SERIES_TRUST = """ADMINISTRATION AGREEMENT between HARBOR AUTO LEASE TRUST 2031-A, as Issuer, and QUILL SERVICING LLC, as
Administrator, dated as of January 2, 2031.
"""

PLAN = """Quill Foods Inc. Executive Bonus Plan

1. Purpose. This plan rewards senior staff.
"""

SIGNATURE_PAGE_LENDERS = """FIRST AMENDMENT TO CREDIT AGREEMENT

This First Amendment is made by and among Quill Foods Inc., a Delaware corporation (the "Borrower"), the lenders party
hereto (collectively, the "Lenders") and Tern National Bank, as administrative agent (the "Administrative Agent").

WHEREAS, the parties wish to amend the Credit Agreement;

IN WITNESS WHEREOF, the parties have signed.

QUILL FOODS INC.

By: /s/ Mara Lindqvist
Name: Mara Lindqvist
Title: President

TERN NATIONAL BANK, as Administrative Agent

By: /s/ Owen Achterberg
Name: Owen Achterberg

HARBOR SAVINGS BANK, as a Lender

By: /s/ Priya Castellanos
Name: Priya Castellanos

ORCHARD CREDIT UNION, LLC
MILL ROAD FUND II, L.P.

By: Orchard Partners LLC, its general partner

By: /s/ Ines Okafor
Name: Ines Okafor

EXHIBIT A

FORM OF NOTICE

SPECIMEN BANK, N.A.

By: ____________
"""

WRAPPED_LINES = """LOAN AGREEMENT

This Loan Agreement is entered into by and between Quill Foods Inc., a Delaware corporation, and Tern

National Bank ("Bank").

RECITALS
"""
