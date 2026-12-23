#!/usr/bin/env python3
# ruff: noqa: E501
"""Build ``data/cfr.tsv.gz``, ``data/cfr_dates.tsv`` and ``data/cfr_named.tsv``.

Source: eCFR versioner API (https://www.ecfr.gov/api/versioner/v1/), a work of
the US government (public domain, 17 U.S.C. 105).

``cfr.tsv.gz`` rows are ``title<TAB>key<TAB>heading``. The key is ``p240`` for a
part and ``240.10b-5`` for a section. Reserved parts and sections are left out.
Tables have no header, are sorted bytewise, and are gzip'd with mtime 0, so one
set of downloads always gives the same bytes.

Usage::

    python -I build_cfr.py --cache DIR [--data DIR] [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

API = "https://www.ecfr.gov/api/versioner/v1"
AGENT = "cfr-table-builder/1.0"
SIZE_LIMIT = 2_500_000
TAG = re.compile(r"</?[a-z][^<>]*>")
PART = re.compile(r"\d+[A-Za-z]*(?:-\d+[A-Za-z]*)?")
SECTION = re.compile(r"\d+[A-Za-z]*(?:-\d+[A-Za-z]*)?\.[\w().-]+")
RESERVED = re.compile(r"\[\s*reserved\s*\]", re.IGNORECASE)
DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-"})

# names ; more names | title | prefix | unit | text that must be in the eCFR heading
# (or in a heading above it). A prefix is a part (229), one section (240.10b-5), a run
# of parts or sections (230.500..230.508), the start of a section number (240.14a-),
# or empty for a whole title. "<unit> <n>" of a part P is section P.n.
NAMED = """
Regulation S-K | 17 | 229 | Item | Regulation S-K
Regulation S-X | 17 | 210 | Rule | Form and Content of and Requirements for Financial Statements
Regulation S-T | 17 | 232 | Rule | Regulation S-T
Regulation FD; Regulation Fair Disclosure | 17 | 243 | Rule | Regulation FD
Regulation G | 17 | 244 | Rule | Regulation G
Regulation BTR; Regulation Blackout Trading Restriction | 17 | 245 | Rule | Regulation Blackout Trading Restriction
Regulation R | 17 | 247 | Rule | Regulation R
Regulation Crowdfunding; Regulation CF | 17 | 227 | Rule | Regulation Crowdfunding
Regulation A; Regulation A+ | 17 | 230.251..230.263 | Rule | Regulation A
Regulation D | 17 | 230.500..230.508 | Rule | Regulation D
Regulation E | 17 | 230.601..230.610a | Rule | Regulation E
Regulation S | 17 | 230.901..230.905 | Rule | Regulation S—Rules Governing Offers
Regulation CE | 17 | 230.1001 | Rule | Regulation CE
Regulation M-A | 17 | 229.1000..229.1016 | Item | Regulation M-A
Regulation AB | 17 | 229.1100..229.1125 | Item | Regulation AB
Regulation M | 17 | 242.100..242.105 | Rule | Regulation M
Regulation SHO | 17 | 242.200..242.204 | Rule | Regulation SHO
Regulation ATS | 17 | 242.300..242.304 | Rule | Regulation ATS
Regulation AC | 17 | 242.500..242.505 | Rule | Regulation AC
Regulation NMS | 17 | 242.600..242.614 | Rule | Regulation NMS
Regulation SE | 17 | 242.800..242.835 | Rule | Regulation SE
Regulation SBSR | 17 | 242.900..242.909 | Rule | Regulation SBSR
Regulation SCI | 17 | 242.1000..242.1007 | Rule | Systems Compliance and Integrity
Regulation S-P | 17 | 248.1..248.30 | § | Regulation S-P
Regulation S-AM | 17 | 248.101..248.128 | § | Regulation S-AM
Regulation S-ID | 17 | 248.201..248.202 | § | Regulation S-ID
Regulation 12B | 17 | 240.12b- | Rule | Regulation 12B
Regulation 13D; Regulation 13D-G | 17 | 240.13d- | Rule | Regulation 13D
Regulation 14A | 17 | 240.14a- | Rule | Regulation 14A
Regulation 14C | 17 | 240.14c- | Rule | Regulation 14C
Regulation 14D | 17 | 240.14d- | Rule | Regulation 14D
Regulation 14E | 17 | 240.14e- | Rule | Regulation 14E
Regulation 14N | 17 | 240.14n- | Rule | Regulation 14N
Regulation Best Interest; Regulation BI | 17 | 240.15l-1 | | Regulation best interest
Securities Act; Securities Act of 1933; 1933 Act | 17 | 230 | Rule | Securities Act of 1933
Exchange Act; Securities Exchange Act; Securities Exchange Act of 1934; 1934 Act | 17 | 240 | Rule | Securities Exchange Act of 1934
Investment Company Act; Investment Company Act of 1940; 1940 Act | 17 | 270 | Rule | Investment Company Act of 1940
Advisers Act; Investment Advisers Act; Investment Advisers Act of 1940 | 17 | 275 | Rule | Investment Advisers Act of 1940
Trust Indenture Act; Trust Indenture Act of 1939 | 17 | 260 | Rule | Trust Indenture Act of 1939
SEC Rules of Practice; Commission's Rules of Practice | 17 | 201.100..201.900 | Rule | Rules of Practice
Securities Whistleblower Rules; SEC Whistleblower Rules | 17 | 240.21F- | Rule | Securities Whistleblower
Rule 134 | 17 | 230.134 | | Communications not deemed a prospectus
Rule 144 | 17 | 230.144 | | Persons deemed not to be engaged in a distribution
Rule 144A | 17 | 230.144A | | Private resales of securities to institutions
Rule 145 | 17 | 230.145 | | Reclassification of securities
Rule 147 | 17 | 230.147 | | Intrastate offers and sales
Rule 147A | 17 | 230.147A | | Intrastate sales exemption
Rule 405 | 17 | 230.405 | | Definitions of terms
Rule 415 | 17 | 230.415 | | Delayed or continuous offering
Rule 424 | 17 | 230.424 | | Filing of prospectuses
Rule 430A | 17 | 230.430A | | Prospectus in a registration statement
Rule 433 | 17 | 230.433 | | free writing prospectuses
Rule 462 | 17 | 230.462 | | Immediate effectiveness
Rule 501 | 17 | 230.501 | | Definitions and terms used in Regulation D
Rule 504 | 17 | 230.504 | | Exemption for limited offerings
Rule 506 | 17 | 230.506 | | Exemption for limited offers and sales
Rule 701 | 17 | 230.701 | | compensatory benefit plans
Rule 903 | 17 | 230.903 | | Offers or sales of securities by the issuer
Rule 904 | 17 | 230.904 | | Offshore resales
Rule 3a51-1 | 17 | 240.3a51-1 | | penny stock
Rule 10A-3 | 17 | 240.10A-3 | | audit committees
Rule 10D-1 | 17 | 240.10D-1 | | erroneously awarded compensation
Rule 10b-5 | 17 | 240.10b-5 | | manipulative and deceptive devices
Rule 10b5-1 | 17 | 240.10b5-1 | | material nonpublic information
Rule 10b5-2 | 17 | 240.10b5-2 | | misappropriation insider trading
Rule 10b-17 | 17 | 240.10b-17 | | record dates
Rule 10b-18 | 17 | 240.10b-18 | | Purchases of certain equity securities by the issuer
Rule 12b-2 | 17 | 240.12b-2 | | Definitions
Rule 12b-20 | 17 | 240.12b-20 | | Additional information
Rule 12b-25 | 17 | 240.12b-25 | | inability to timely file
Rule 12g3-2 | 17 | 240.12g3-2 | | American depositary receipts
Rule 13a-14 | 17 | 240.13a-14 | | Certification of disclosure
Rule 13a-15 | 17 | 240.13a-15 | | Controls and procedures
Rule 13d-1 | 17 | 240.13d-1 | | Schedules 13D and 13G
Rule 13d-3 | 17 | 240.13d-3 | | beneficial owner
Rule 13d-5 | 17 | 240.13d-5 | | beneficial ownership
Rule 13e-3 | 17 | 240.13e-3 | | Going private transactions
Rule 13e-4 | 17 | 240.13e-4 | | Tender offers by issuers
Rule 13f-1 | 17 | 240.13f-1 | | institutional investment managers
Rule 14a-8 | 17 | 240.14a-8 | | Shareholder proposals
Rule 14a-9 | 17 | 240.14a-9 | | False or misleading statements
Schedule 14A | 17 | 240.14a-101 | | Schedule 14A
Rule 14d-9 | 17 | 240.14d-9 | | Recommendation or solicitation by the subject company
Rule 14d-10 | 17 | 240.14d-10 | | Equal treatment of security holders
Rule 14e-1 | 17 | 240.14e-1 | | Unlawful tender offer practices
Rule 14e-2 | 17 | 240.14e-2 | | Position of subject company
Rule 14e-3 | 17 | 240.14e-3 | | in the context of tender offers
Rule 14f-1 | 17 | 240.14f-1 | | Change in majority of directors
Rule 15c2-11 | 17 | 240.15c2-11 | | submission of quotations
Rule 15c2-12 | 17 | 240.15c2-12 | | Municipal securities disclosure
Rule 15c3-1; Net Capital Rule | 17 | 240.15c3-1 | | Net capital requirements
Rule 15c3-3; Customer Protection Rule | 17 | 240.15c3-3 | | Customer protection
Rule 15c3-5; Market Access Rule | 17 | 240.15c3-5 | | market access
Rule 15d-15 | 17 | 240.15d-15 | | Controls and procedures
Rule 16a-1 | 17 | 240.16a-1 | | Definition of terms
Rule 16b-3 | 17 | 240.16b-3 | | officers or directors
Rule 17a-4 | 17 | 240.17a-4 | | Records to be preserved
Rule 17a-5 | 17 | 240.17a-5 | | Reports to be made by certain brokers
Rule 17g-5 | 17 | 240.17g-5 | | Conflicts of interest
Rule 17g-10 | 17 | 240.17g-10 | | third-party due diligence
Rule 19b-4 | 17 | 240.19b-4 | | proposed rule changes by self-regulatory organizations
Rule 21F-17 | 17 | 240.21F-17 | | Staff communications
Rule 2a-7 | 17 | 270.2a-7 | | Money market funds
Rule 3a-7 | 17 | 270.3a-7 | | asset-backed securities
Rule 12b-1 | 17 | 270.12b-1 | | Distribution of shares
Rule 22c-1 | 17 | 270.22c-1 | | Pricing of redeemable securities
Rule 22e-4 | 17 | 270.22e-4 | | Liquidity risk management
Rule 38a-1 | 17 | 270.38a-1 | | Compliance procedures
Rule 204A-1 | 17 | 275.204A-1 | | codes of ethics
Rule 206(4)-1 | 17 | 275.206(4)-1 | | Investment adviser marketing
Rule 206(4)-2 | 17 | 275.206(4)-2 | | Custody of funds
Rule 206(4)-7 | 17 | 275.206(4)-7 | | Compliance procedures
Rule 206(4)-8 | 17 | 275.206(4)-8 | | Pooled investment vehicles
Treasury Regulations; Treasury Regulation; Treas. Reg.; Treas. Regs.; Income Tax Regulations | 26 | | § | Internal Revenue
Circular 230; Treasury Department Circular 230 | 31 | 10 | § | Practice Before the Internal Revenue Service
Federal Acquisition Regulation; Federal Acquisition Regulations; FAR | 48 | 1..53 | § | Federal Acquisition Regulation
Defense Federal Acquisition Regulation Supplement; DFARS | 48 | 201..253 | § | Defense Acquisition Regulations System
HHS Acquisition Regulation; HHSAR | 48 | 301..370 | § | Health and Human Services
General Services Administration Acquisition Regulation; GSAR | 48 | 501..570 | § | General Services Administration
Department of State Acquisition Regulation; DOSAR | 48 | 601..653 | § | Department of State
Department of Energy Acquisition Regulation; DEAR | 48 | 901..970 | § | Department of Energy
NASA FAR Supplement; NFS | 48 | 1801..1852 | § | National Aeronautics and Space Administration
Homeland Security Acquisition Regulation; HSAR | 48 | 3001..3053 | § | Homeland Security Acquisition Regulation
Cost Accounting Standards; CAS | 48 | 9904 | § | Cost Accounting Standards
Uniform Guidance | 2 | 200 | § | Uniform Administrative Requirements
International Traffic in Arms Regulations; ITAR | 22 | 120..130 | § | International Traffic in Arms Regulations
Export Administration Regulations; EAR | 15 | 730..774 | § | Export Administration Regulations
Foreign Trade Regulations | 15 | 30 | § | Foreign Trade Regulations
CFIUS Regulations | 31 | 800 | § | Certain Investments in the United States by Foreign Persons
Outbound Investment Rule; Outbound Investment Security Program | 31 | 850 | § | U.S. Investments in Certain National Security Technologies
HIPAA Privacy Rule | 45 | 164.500..164.534 | § | Privacy of Individually Identifiable Health Information
HIPAA Security Rule | 45 | 164.302..164.318 | § | Security Standards for the Protection of Electronic
HIPAA Breach Notification Rule; Breach Notification Rule | 45 | 164.400..164.414 | § | Breach of Unsecured Protected Health Information
HIPAA Enforcement Rule | 45 | 160.300..160.552 | § | General Administrative Requirements
HIPAA Rules; HIPAA Regulations | 45 | 160..164 | § | Administrative
Common Rule | 45 | 46.101..46.124 | § | Basic HHS Policy for Protection of Human Research Subjects
Information Blocking Rule | 45 | 171 | § | Information Blocking
Part 2 Regulations | 42 | 2 | § | Substance Use Disorder Patient Records
Telemarketing Sales Rule; TSR | 16 | 310 | § | Telemarketing Sales Rule
Children's Online Privacy Protection Rule; COPPA Rule | 16 | 312 | § | Children's Online Privacy Protection Rule
FTC Privacy Rule | 16 | 313 | § | Privacy of Consumer Financial Information
Safeguards Rule; FTC Safeguards Rule; Standards for Safeguarding Customer Information | 16 | 314 | § | Standards for Safeguarding Customer Information
Contact Lens Rule | 16 | 315 | § | Contact Lens Rule
CAN-SPAM Rule | 16 | 316 | § | CAN-SPAM Rule
Health Breach Notification Rule | 16 | 318 | § | Health Breach Notification Rule
Made in USA Labeling Rule | 16 | 323 | § | Made in USA Labeling
Energy Labeling Rule | 16 | 305 | § | Energy Labeling Rule
Fuel Rating Rule | 16 | 306 | § | Automotive Fuel Ratings
Care Labeling Rule | 16 | 423 | § | Care Labeling
Negative Option Rule | 16 | 425 | § | Negative Option
Cooling-Off Rule | 16 | 429 | § | Cooling-off Period
Holder Rule; FTC Holder Rule; Holder in Due Course Rule | 16 | 433 | § | Preservation of Consumers' Claims and Defenses
Mail, Internet, or Telephone Order Merchandise Rule | 16 | 435 | § | Mail, Internet, or Telephone Order Merchandise
Franchise Rule; FTC Franchise Rule | 16 | 436 | § | Franchising
Business Opportunity Rule | 16 | 437 | § | Business Opportunity Rule
Credit Practices Rule | 16 | 444 | § | Credit Practices
Funeral Rule | 16 | 453 | § | Funeral Industry Practices
Used Car Rule | 16 | 455 | § | Used Motor Vehicle
Eyeglass Rule | 16 | 456 | § | Eyeglass Rule
Endorsement Guides | 16 | 255 | § | Endorsements and Testimonials
Green Guides | 16 | 260 | § | Environmental Marketing Claims
Jewelry Guides | 16 | 23 | § | Jewelry
Red Flags Rule | 16 | 681 | § | Identity Theft Rules
Disposal Rule; FTC Disposal Rule | 16 | 682 | § | Disposal of Consumer Report Information
HSR Rules; Hart-Scott-Rodino Rules; Premerger Notification Rules | 16 | 801..803 | § | Rules
FMLA Regulations | 29 | 825 | § | Family and Medical Leave Act
Volcker Rule | 12 | 248 | § | Proprietary Trading
Volcker Rule | 17 | 255 | § | Proprietary Trading
Volcker Rule | 17 | 75 | § | Proprietary Trading
Volcker Rule | 12 | 44 | § | Proprietary Trading
Volcker Rule | 12 | 351 | § | Proprietary Trading
Customer Due Diligence Rule; CDD Rule | 31 | 1010.230 | | Beneficial ownership requirements for legal entity customers
Federal Motor Carrier Safety Regulations; FMCSRs; FMCSR | 49 | 390..399 | § | Federal Motor Carrier Safety Regulations
Hours of Service Regulations | 49 | 395 | § | Hours of Service
Federal Motor Vehicle Safety Standards; FMVSS | 49 | 571 | § | Federal Motor Vehicle Safety Standards
NISPOM; National Industrial Security Program Operating Manual | 32 | 117 | § | National Industrial Security Program Operating Manual
CMMC Program; Cybersecurity Maturity Model Certification Program | 32 | 170 | § | Cybersecurity Maturity Model Certification
Quality Management System Regulation; QMSR | 21 | 820 | § | Quality Management System Regulation
Current Good Manufacturing Practice for Finished Pharmaceuticals | 21 | 211 | § | Current Good Manufacturing Practice for Finished Pharmaceuticals
"""

type Row = tuple[str, str, str]


def fetch(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` unless it is there already; retry politely."""
    if target.exists():
        return
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": AGENT, "Accept": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                body = response.read()
            json.loads(body)  # a cut-off body must not enter the cache
            partial = target.with_suffix(".part")
            partial.write_bytes(body)
            partial.replace(target)
            return
        except (OSError, ValueError) as error:
            if attempt == 4:
                raise
            print(f"retry {url}: {error}", file=sys.stderr)
            time.sleep(5 * 2**attempt)


def clean(text: str | None) -> str:
    """Drop markup and collapse white space, so that a heading is safe in a TSV cell."""
    return " ".join(html.unescape(TAG.sub("", text or "")).split())


def walk(node: dict[str, Any], title: str, above: str = "") -> Iterator[tuple[str, str, str, str]]:
    """Yield title, key, heading and enclosing headings for each current part and section."""
    kind = node.get("type")
    heading = clean(node.get("label_description"))
    if kind in ("part", "section"):
        name = clean(node.get("identifier")).translate(DASHES)
        shape = PART if kind == "part" else SECTION
        if (
            shape.fullmatch(name)
            and not node.get("reserved")
            and not RESERVED.search(heading)
            and heading != "XXX"
        ):
            yield title, f"p{name}" if kind == "part" else name, heading, above
    inside = f"{above} / {heading}"
    for child in node.get("children") or ():
        if child.get("type") == "subject_group" and not child.get("children"):
            # A group with no sections of its own is the heading of what comes next.
            inside = f"{above} / {heading} / {clean(child.get('label_description'))}"
        yield from walk(child, title, inside)


def pack(rows: list[Row], headings: bool) -> bytes:
    """Serialize sorted rows; without ``headings`` only parts keep theirs."""
    lines = (
        "\t".join((title, key, heading if headings or key.startswith("p") else "")) + "\n"
        for title, key, heading in rows
    )
    return gzip.compress("".join(lines).encode(), 9, mtime=0)


def named_rows() -> Iterator[tuple[str, str, str, str, str]]:
    """Yield name, title, prefix, unit and expected heading text for each name in ``NAMED``."""
    for line in NAMED.strip().splitlines():
        names, title, prefix, unit, expect = (cell.strip() for cell in line.split("|"))
        for name in names.split(";"):
            yield name.strip(), title, prefix, unit, expect


def derived_rows(rows: dict[tuple[str, str], str]) -> Iterator[tuple[str, str, str, str]]:
    """Take names straight from part headings: Fed and CFPB regulation letters, and OFAC programmes."""
    for (title, key), heading in rows.items():
        if not key.startswith("p"):
            continue
        part = key[1:]
        if title == "12" and (letter := re.search(r"\((Regulation [A-Z]{1,2})\)$", heading)):
            yield letter[1], title, part, "§"
        number = int(re.sub(r"\D.*", "", part))
        if title == "31" and 510 <= number <= 599 and heading.endswith("Regulations"):
            yield heading, title, part, "§"


def check_named(
    prefix: str,
    title: str,
    expect: str,
    rows: dict[tuple[str, str], str],
    above: dict[tuple[str, str], str],
) -> str:
    """Return why a named row disagrees with the eCFR data, or an empty string."""
    if not prefix:
        texts = [text for (t, _), text in above.items() if t == title]
    elif prefix.endswith("-"):
        texts = [
            f"{text} / {rows[t, k]}"
            for (t, k), text in above.items()
            if t == title and k.startswith(prefix)
        ]
    else:
        texts = []
        for end in prefix.split(".."):
            key = (title, end if "." in end else "p" + end)
            if key not in rows:
                return f"{title} CFR {end} does not exist"
            texts.append(f"{above[key]} / {rows[key]}")
    if not texts:
        return f"nothing in {title} CFR starts with {prefix!r}"
    if not all(expect.lower() in text.lower() for text in (texts if ".." in prefix else texts[:1])):
        return f"{expect!r} is not in {texts[0]!r}"
    return ""


def main() -> int:
    """Download what is missing, write the tables, and check the named rows."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="directory for the JSON downloads"
    )
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent.parent / "data"
    )
    parser.add_argument("--date", help="use this date for every title, not its newest")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    fetch(f"{API}/titles.json", args.cache / "titles.json")
    rows: dict[tuple[str, str], str] = {}
    above: dict[tuple[str, str], str] = {}
    dates: list[tuple[str, str]] = []
    clashes = 0
    for entry in json.loads((args.cache / "titles.json").read_bytes())["titles"]:
        if entry["reserved"]:
            continue
        title = str(entry["number"])
        date = args.date or entry["up_to_date_as_of"]
        path = args.cache / f"title-{title}-{date}.json"
        fetch(f"{API}/structure/{date}/title-{title}.json", path)
        dates.append((title, date))
        for name, key, heading, context in walk(json.loads(path.read_bytes()), title):
            if rows.setdefault((name, key), heading) != heading:
                clashes += 1
                print(f"two headings for {name} CFR {key}; kept the first", file=sys.stderr)
            above.setdefault((name, key), context)
    table = sorted((title, key, heading) for (title, key), heading in rows.items())
    blob = pack(table, headings=True)
    print(f"with section headings: {len(blob)} bytes")
    if len(blob) > SIZE_LIMIT:
        blob = pack(table, headings=False)
    (args.data / "cfr.tsv.gz").write_bytes(blob)
    (args.data / "cfr_dates.tsv").write_text(
        "".join(f"{t}\t{d}\n" for t, d in sorted(dates)), encoding="utf-8"
    )
    parts = sum(key.startswith("p") for _, key, _ in table)
    print(
        f"{len(dates)} titles, {parts} parts, {len(table) - parts} sections, {clashes} clashes, {len(blob)} bytes"
    )

    named = set(derived_rows(rows))
    failures = 0
    for name, title, prefix, unit, expect in named_rows():
        if problem := check_named(prefix, title, expect, rows, above):
            failures += 1
            print(f"left out {name}: {problem}", file=sys.stderr)
        else:
            named.add((name, title, prefix, unit))
    lines = sorted("\t".join(row) + "\n" for row in named)
    (args.data / "cfr_named.tsv").write_text("".join(lines), encoding="utf-8")
    print(f"{len(lines)} named regulations, {failures} left out")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
