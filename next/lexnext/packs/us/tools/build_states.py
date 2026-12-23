#!/usr/bin/env python3
# ruff: noqa: E501
"""Build the state law tables from the lists in this file.

Writes three UTF-8 TSV files without a header, sorted, one record per line:

``state_codes.tsv``
    ``jurisdiction, code_id, canonical_name, cite_form, section_regex,
    url_template``. One row per code: statutes (one row per subject code in
    California, Louisiana, Maryland, New York and Texas), administrative codes
    and constitutions.
``state_code_forms.tsv``
    ``form, jurisdiction, code_id``. Every written form of a code, act names
    included. A form can belong to several codes (``I.C.`` is Idaho and
    Indiana). If a form is also a name in ``state_acts.tsv``, the section must
    first go through the transform given there.
``state_acts.tsv``
    ``name, jurisdiction, code_id, first_section, last_section,
    section_transform``. An empty ``last_section`` means "and following": the
    last section was not checked. An empty ``section_transform`` means that the
    act is that one section.

Placeholders
    ``{section}`` is the section as cited. ``{title}`` is the title, chapter,
    volume or article cited beside it. ``{1}``, ``{2}``, ``{3}`` are the parts
    of the section split at ``-`` when it has one, else at ``.`` (for Kentucky
    regulations at ``:``). ``{1:03}`` pads the leading digits with zeros to
    three (``90A`` gives ``090A``). In a transform ``{n}`` is the act's own
    section number and ``{n+1000}`` adds to its leading number (``541a`` gives
    ``1541a``).
    Where a code has a ``{title}``, tables write ``title/section``: ``8/101``
    is 8 Del. C. § 101 and ``740/14/15`` is 740 ILCS 14/15.

Sources, retrieved 2026-12-23
    * Indigo Book 2.0, table T3 (CC0 1.0),
      https://indigobook.github.io/versions/indigobook-2.0.html: names,
      Bluebook-compatible forms, subject abbreviations.
    * reporters-db ``laws.json`` (BSD-2-Clause, Free Law Project),
      https://github.com/freelawproject/reporters-db: forms.
    * Official legislature and agency sites named in the URL templates
      (government edicts): every template was opened for at least one section;
      a code without a verified official page has an empty template.
    * Local short forms (RCW, DGCL, ...) are common usage, written by hand.

Usage: ``build_states.py [--data DIR]``. Needs no network.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# --- section numbers ------------------------------------------------------
# Every pattern is a bounded sequence of unambiguous pieces, so matching is
# linear. They are meant for ``fullmatch`` or between non-word characters.
_S = r"(?:\.\d{1,4})?"
DASH3 = rf"\d{{1,3}}[A-Z]{{0,2}}(?:\.\d)?-\d{{1,3}}[A-Za-z]{{0,2}}(?:\.\d{{1,2}})?-\d{{1,5}}{_S}[A-Za-z]{{0,2}}"
DASH23 = rf"\d{{1,3}}[A-Za-z]{{0,2}}(?:\.\d)?(?:-\d{{1,5}}[A-Za-z]{{0,2}}{_S}){{1,3}}"
DOT3 = r"\d{1,3}[A-Z]?\.\d{1,3}[A-Z]?\.\d{3,4}[A-Z]?"
PLAIN = r"\d{1,5}[A-Za-z]{0,3}(?:[-.]\d{1,4}[A-Za-z]{0,2}){0,3}"
CAL = r"\d{1,6}(?:\.\d{1,4}){0,2}[a-z]{0,2}"
NYS = r"\d{1,4}(?:[-.][0-9A-Za-z]{1,4}){0,4}"
TEX = r"\d{1,4}[A-Z]{0,2}\.\d{2,6}(?:-[a-z]{1,2})?"
ADMIN = r"[0-9A-Z]{1,6}(?:[-.:]{1,2}[0-9A-Za-z]{1,6}){0,6}"
CONST = r"(?:\d{1,3}|[IVXLC]{1,7})(?:[.-]?[0-9A-Za-z]{1,3})?"
ARTICLE = r"\d{1,4}(?:\.\d{1,3})?[A-Z]?"

#: Postal code -> (name, Bluebook abbreviation).
STATES: dict[str, tuple[str, str]] = {
    "ak": ("Alaska", "Alaska"),
    "al": ("Alabama", "Ala."),
    "ar": ("Arkansas", "Ark."),
    "as": ("American Samoa", "Am. Samoa"),
    "az": ("Arizona", "Ariz."),
    "ca": ("California", "Cal."),
    "co": ("Colorado", "Colo."),
    "ct": ("Connecticut", "Conn."),
    "dc": ("District of Columbia", "D.C."),
    "de": ("Delaware", "Del."),
    "fl": ("Florida", "Fla."),
    "ga": ("Georgia", "Ga."),
    "gu": ("Guam", "Guam"),
    "hi": ("Hawaii", "Haw."),
    "ia": ("Iowa", "Iowa"),
    "id": ("Idaho", "Idaho"),
    "il": ("Illinois", "Ill."),
    "in": ("Indiana", "Ind."),
    "ks": ("Kansas", "Kan."),
    "ky": ("Kentucky", "Ky."),
    "la": ("Louisiana", "La."),
    "ma": ("Massachusetts", "Mass."),
    "md": ("Maryland", "Md."),
    "me": ("Maine", "Me."),
    "mi": ("Michigan", "Mich."),
    "mn": ("Minnesota", "Minn."),
    "mo": ("Missouri", "Mo."),
    "mp": ("Northern Mariana Islands", "N. Mar. I."),
    "ms": ("Mississippi", "Miss."),
    "mt": ("Montana", "Mont."),
    "nc": ("North Carolina", "N.C."),
    "nd": ("North Dakota", "N.D."),
    "ne": ("Nebraska", "Neb."),
    "nh": ("New Hampshire", "N.H."),
    "nj": ("New Jersey", "N.J."),
    "nm": ("New Mexico", "N.M."),
    "nv": ("Nevada", "Nev."),
    "ny": ("New York", "N.Y."),
    "oh": ("Ohio", "Ohio"),
    "ok": ("Oklahoma", "Okla."),
    "or": ("Oregon", "Or."),
    "pa": ("Pennsylvania", "Pa."),
    "pr": ("Puerto Rico", "P.R."),
    "ri": ("Rhode Island", "R.I."),
    "sc": ("South Carolina", "S.C."),
    "sd": ("South Dakota", "S.D."),
    "tn": ("Tennessee", "Tenn."),
    "tx": ("Texas", "Tex."),
    "ut": ("Utah", "Utah"),
    "va": ("Virginia", "Va."),
    "vi": ("Virgin Islands", "V.I."),
    "vt": ("Vermont", "Vt."),
    "wa": ("Washington", "Wash."),
    "wi": ("Wisconsin", "Wis."),
    "wv": ("West Virginia", "W. Va."),
    "wy": ("Wyoming", "Wyo."),
}

#: (code_id, name, cite form, section regex, URL template, forms split at ";").
#: The name and the part of the cite form before its placeholders are added to
#: the forms automatically.
CODES: list[tuple[str, str, str, str, str, str]] = [
    # -- statutes, one code per state --------------------------------------
    (
        "us-ak-stat",
        "Alaska Statutes",
        "Alaska Stat. § {section}",
        DOT3,
        "https://www.akleg.gov/basis/statutes.asp?media=print&secStart={section}&secEnd={section}",
        "Alaska Stat. Ann.;AS;A.S.;Alaska Statutes Annotated;West's Alaska Statutes Annotated",
    ),
    (
        "us-al-code",
        "Code of Alabama",
        "Ala. Code § {section}",
        DASH3,
        "",
        "Alabama Code;Ala. Code 1975;Code of Alabama 1975;Code of Alabama, 1975;Michie's Alabama Code",
    ),
    (
        "us-ar-code",
        "Arkansas Code",
        "Ark. Code Ann. § {section}",
        DASH3,
        "",
        "Ark. Code;Arkansas Code Annotated;Arkansas Code of 1987 Annotated;A.C.A.;ACA;"
        "West's Arkansas Code Annotated",
    ),
    (
        "us-as-code",
        "American Samoa Code",
        "Am. Samoa Code Ann. § {section}",
        r"\d{1,2}\.\d{3,4}",
        "",
        "American Samoa Code Annotated;A.S.C.A.;ASCA",
    ),
    (
        "us-az-rs",
        "Arizona Revised Statutes",
        "Ariz. Rev. Stat. § {section}",
        r"\d{1,2}-\d{1,5}(?:[A-Z]\d{3})?(?:\.\d{2})?",
        "https://www.azleg.gov/ars/{1}/{2:05}.htm",
        "Ariz. Rev. Stat. Ann.;Arizona Revised Statutes Annotated;A.R.S.;ARS;Ariz. Revised Statutes",
    ),
    (
        "us-co-rs",
        "Colorado Revised Statutes",
        "Colo. Rev. Stat. § {section}",
        DASH3,
        "",
        "Colo. Rev. Stat. Ann.;C.R.S.;CRS;C.R.S.A.;West's Colorado Revised Statutes Annotated;"
        "Colorado Revised Statutes Annotated",
    ),
    (
        "us-ct-gs",
        "General Statutes of Connecticut",
        "Conn. Gen. Stat. § {section}",
        DASH23,
        "",
        "Conn. Gen. Stat. Ann.;Connecticut General Statutes;Connecticut General Statutes Annotated;C.G.S.;CGS;"
        "C.G.S.A.;Conn. Gen. Stats.",
    ),
    (
        "us-dc-code",
        "District of Columbia Official Code",
        "D.C. Code § {section}",
        r"\d{1,2}[A-Z]?(?:-\d{1,5}[a-z]?|:\d{1,2}[A-Z]?-\d{3}[a-z]?)(?:\.\d{1,3}[a-z]?)?",
        "https://code.dccouncil.gov/us/dc/council/code/sections/{section}",
        "D.C. Code Ann.;DC Code;D.C. Official Code;District of Columbia Code;District of Columbia Code Annotated;"
        "West's District of Columbia Code Annotated",
    ),
    (
        "us-de-code",
        "Delaware Code",
        "Del. Code Ann. tit. {title}, § {section}",
        r"\d{1,5}[A-Z]{0,2}(?:-\d{1,4}[A-Z]?)?",
        "",
        "Del. Code;Del. Code tit.;Del. C.;Del.C.;Delaware Code Annotated;West's Delaware Code Annotated",
    ),
    (
        "us-fl-stat",
        "Florida Statutes",
        "Fla. Stat. § {section}",
        r"\d{1,4}\.\d{1,5}[a-z]?",
        "https://www.flsenate.gov/Laws/Statutes/2026/{section}",
        "Fla. Stat. Ann.;Fla. Stats.;F.S.;FS;F.S.A.;Florida Statutes Annotated;West's Florida Statutes Annotated;"
        "LexisNexis Florida Statutes Annotated;Fla. Statutes",
    ),
    (
        "us-ga-code",
        "Official Code of Georgia",
        "Ga. Code Ann. § {section}",
        DASH3,
        "",
        "Ga. Code;O.C.G.A.;OCGA;Official Code of Georgia Annotated;Georgia Code;Georgia Code Annotated;"
        "West's Code of Georgia Annotated",
    ),
    (
        "us-gu-gca",
        "Guam Code",
        "{title} Guam Code Ann. § {section}",
        PLAIN,
        "",
        "Guam Code Annotated;G.C.A.;GCA",
    ),
    (
        "us-hi-rs",
        "Hawaii Revised Statutes",
        "Haw. Rev. Stat. § {section}",
        r"\d{1,3}[A-Z]{0,2}(?:-\d{1,4}|:\d{1,2}[A-Z]?-\d{3})(?:\.\d{1,3})?[A-Z]?",
        "",
        "Haw. Rev. Stat. Ann.;HRS;H.R.S.;Hawai'i Revised Statutes;Hawaii Revised Statutes Annotated;"
        "Michie's Hawaii Revised Statutes Annotated;West's Hawai'i Revised Statutes",
    ),
    (
        "us-ia-code",
        "Code of Iowa",
        "Iowa Code § {section}",
        r"\d{1,3}[A-Z]{0,2}\.\d{1,5}[A-Z]{0,2}",
        "https://www.legis.iowa.gov/docs/code/{section}.pdf",
        "Iowa Code Ann.;Iowa Code Annotated;West's Iowa Code Annotated;I.C.A.",
    ),
    (
        "us-id-code",
        "Idaho Code",
        "Idaho Code § {section}",
        DASH23,
        "",
        "Idaho Code Ann.;Idaho Code Annotated;West's Idaho Code Annotated;I.C.",
    ),
    (
        "us-il-ilcs",
        "Illinois Compiled Statutes",
        "{title} Ill. Comp. Stat. {section}",
        r"\d{1,4}(?:\.\d)?/\d{1,4}[A-Za-z]{0,2}(?:[-.]\d{1,4}[A-Za-z]?){0,3}",
        "",
        "Ill. Comp. Stat. Ann.;ILCS;I.L.C.S.;Ill. Compiled Statutes;Illinois Compiled Statutes Annotated;"
        "West's Smith-Hurd Illinois Compiled Statutes Annotated",
    ),
    (
        "us-in-code",
        "Indiana Code",
        "Ind. Code § {section}",
        r"\d{1,2}-\d{1,2}(?:\.\d{1,2})?-\d{1,3}(?:\.\d{1,2})?-\d{1,3}(?:\.\d{1,2})?",
        "",
        "Ind. Code Ann.;I.C.;IC;Indiana Code Annotated;West's Annotated Indiana Code;"
        "Burns Indiana Statutes Annotated",
    ),
    (
        "us-ks-sa",
        "Kansas Statutes",
        "Kan. Stat. Ann. § {section}",
        r"\d{1,2}[a-z]?-(?:\d{1,2}[a-z]?-)?\d{1,3}(?:,\d{3})?[a-z]{0,2}",
        "",
        "Kan. Stat.;K.S.A.;KSA;Kansas Statutes Annotated;West's Kansas Statutes Annotated;K.S.A. Supp.",
    ),
    (
        "us-ky-krs",
        "Kentucky Revised Statutes",
        "Ky. Rev. Stat. Ann. § {section}",
        r"\d{1,3}[A-Z]?\.\d{1,2}[A-Z]?-?\d{1,4}",
        "",
        "Ky. Rev. Stat.;KRS;K.R.S.;Kentucky Revised Statutes Annotated;Baldwin's Kentucky Revised Statutes Annotated;"
        "Michie's Kentucky Revised Statutes Annotated",
    ),
    (
        "us-ma-gl",
        "General Laws of Massachusetts",
        "Mass. Gen. Laws ch. {title}, § {section}",
        r"\d{1,3}[A-Z]{0,2}(?:-\d{3}[A-Z]?|\.\d{2})?(?:\s?[¼½¾])?",
        "https://malegislature.gov/Laws/GeneralLaws/Chapter{title}/Section{section}",
        "Mass. Gen. Laws Ann.;Mass. Gen. Laws Ann. ch.;Mass. Ann. Laws;Mass. Ann. Laws ch.;Mass. Gen. L.;"
        "Mass. Gen. L. ch.;Mass. G.L. c.;M.G.L.;MGL;M.G.L. c.;M.G.L. ch.;M.G.L.A.;G.L. c.;G. L. c.;G.L.;"
        "Massachusetts General Laws;Massachusetts General Laws Annotated;Annotated Laws of Massachusetts;"
        "Massachusetts General Laws Chapter",
    ),
    (
        "us-me-stat",
        "Maine Revised Statutes",
        "Me. Rev. Stat. Ann. tit. {title}, § {section}",
        r"\d{1,5}(?:-[A-Z]{1,3}|-\d{1,4})?",
        "https://www.mainelegislature.org/legis/statutes/{title}/title{title}sec{section}.html",
        "Me. Rev. Stat.;Me. Rev. Stat. tit.;Me. Stat.;Me. Stat. tit.;M.R.S.;M.R.S.A.;MRSA;"
        "Maine Revised Statutes Annotated;West's Maine Statutes",
    ),
    (
        "us-mi-mcl",
        "Michigan Compiled Laws",
        "Mich. Comp. Laws § {section}",
        r"\d{1,3}\.\d{1,5}[a-z]{0,3}",
        "https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-{1}-{2}",
        "Mich. Comp. Laws Ann.;Mich. Comp. Laws Serv.;MCL;M.C.L.;MCLA;M.C.L.A.;MCLS;M.C.L.S.;"
        "Michigan Compiled Laws Annotated;Michigan Compiled Laws Service",
    ),
    (
        "us-mn-stat",
        "Minnesota Statutes",
        "Minn. Stat. § {section}",
        r"\d{1,3}[A-Z]{0,2}\.(?:\d{1,2}[A-Z]?-)?\d{2,4}",
        "https://www.revisor.mn.gov/statutes/cite/{section}",
        "Minn. Stat. Ann.;Minn. Stats.;M.S.A.;Minnesota Statutes Annotated",
    ),
    (
        "us-mo-rs",
        "Missouri Revised Statutes",
        "Mo. Rev. Stat. § {section}",
        r"\d{1,3}\.(?:\d{1,2}[A-Z]?-)?\d{3,4}(?:\.\d)?",
        "https://revisor.mo.gov/main/OneSection.aspx?section={section}",
        "Mo. Ann. Stat.;RSMo;R.S.Mo.;RSMo.;R.S. Mo.;V.A.M.S.;Revised Statutes of Missouri;"
        "Vernon's Annotated Missouri Statutes;Missouri Annotated Statutes",
    ),
    (
        "us-mp-cmc",
        "Commonwealth Code (Northern Mariana Islands)",
        "{title} N. Mar. I. Code § {section}",
        r"\d{3,5}[a-z]?",
        "https://cnmilaw.org/pdf/cmc_section/T{title}/{section}.pdf",
        "CMC;C.M.C.;N. Mar. I. Commw. Code;Northern Mariana Islands Commonwealth Code",
    ),
    (
        "us-ms-code",
        "Mississippi Code of 1972",
        "Miss. Code Ann. § {section}",
        DASH3,
        "",
        "Miss. Code;Mississippi Code;Mississippi Code Annotated;Mississippi Code 1972 Annotated;"
        "Mississippi Code of 1972 Annotated;West's Annotated Mississippi Code",
    ),
    (
        "us-mt-code",
        "Montana Code",
        "Mont. Code Ann. § {section}",
        DASH3,
        "",
        "Mont. Code;Montana Code Annotated;MCA;M.C.A.",
    ),
    (
        "us-nc-gs",
        "General Statutes of North Carolina",
        "N.C. Gen. Stat. § {section}",
        r"\d{1,3}[A-Z]?-\d{1,5}[A-Z]?(?:[-.]\d{1,4}[A-Z]?){0,2}",
        "https://www.ncleg.gov/EnactedLegislation/Statutes/HTML/BySection/Chapter_{1}/GS_{section}.html",
        "N.C. Gen. Stat. Ann.;N.C.G.S.;NCGS;N.C.G.S.A.;N.C. Gen. Stats.;North Carolina General Statutes;"
        "West's North Carolina General Statutes Annotated;G.S.",
    ),
    (
        "us-nd-cc",
        "North Dakota Century Code",
        "N.D. Cent. Code § {section}",
        r"\d{1,2}(?:\.\d)?-\d{2}(?:\.\d{1,2})?-\d{2,3}(?:\.\d{1,2})?",
        "https://ndlegis.gov/cencode/t{1:02}c{2:02}.html",
        "N.D. Cent. Code Ann.;N.D.C.C.;NDCC;North Dakota Century Code Annotated;"
        "West's North Dakota Century Code Annotated",
    ),
    (
        "us-ne-stat",
        "Revised Statutes of Nebraska",
        "Neb. Rev. Stat. § {section}",
        r"\d{1,2}-\d{1,5}(?:,\d{3})?(?:\.\d{2})?",
        "https://nebraskalegislature.gov/laws/statutes.php?statute={section}",
        "Neb. Rev. Stat. Ann.;Nebraska Revised Statutes;Nebraska Revised Statutes Annotated;R.R.S. Neb.;Neb. Rev. St.",
    ),
    (
        "us-ne-ucc",
        "Nebraska Uniform Commercial Code",
        "Neb. U.C.C. § {section}",
        r"\d{1,2}[A-Z]?-\d{3}[A-Z]?",
        "https://nebraskalegislature.gov/laws/ucc.php?code={section}",
        "Neb. UCC;Neb. Rev. Stat. U.C.C.",
    ),
    (
        "us-nh-rsa",
        "New Hampshire Revised Statutes",
        "N.H. Rev. Stat. Ann. § {section}",
        r"\d{1,3}(?:-[A-Z]{1,2})?:(?:\d{1,2}[A-Z]?-)?\d{1,4}(?:\.\d{1,2})?(?:-[a-z]{1,2})?",
        "",
        "N.H. Rev. Stat.;RSA;R.S.A.;New Hampshire Revised Statutes Annotated;N.H. RSA",
    ),
    (
        "us-nj-stat",
        "New Jersey Statutes",
        "N.J. Stat. Ann. § {section}",
        r"\d{1,2}[A-Z]?:\d{1,3}[A-Z]{0,2}-\d{1,4}(?:\.\d{1,3})?[a-z]{0,2}",
        "",
        "N.J. Rev. Stat.;N.J. Stat.;N.J.S.A.;NJSA;N.J.S.;N.J.R.S.;New Jersey Statutes Annotated;"
        "New Jersey Revised Statutes",
    ),
    (
        "us-nm-stat",
        "New Mexico Statutes",
        "N.M. Stat. Ann. § {section}",
        DASH3,
        "",
        "N.M. Stat.;NMSA;N.M.S.A.;NMSA 1978;N.M.S.A. 1978;New Mexico Statutes Annotated;"
        "New Mexico Statutes Annotated 1978;West's New Mexico Statutes Annotated",
    ),
    (
        "us-nv-rs",
        "Nevada Revised Statutes",
        "Nev. Rev. Stat. § {section}",
        r"\d{1,3}[A-Z]?\.\d{1,7}",
        "https://www.leg.state.nv.us/nrs/nrs-{1:03}.html",
        "Nev. Rev. Stat. Ann.;NRS;N.R.S.;Nevada Revised Statutes Annotated;"
        "West's Nevada Revised Statutes Annotated",
    ),
    (
        "us-oh-rc",
        "Ohio Revised Code",
        "Ohio Rev. Code Ann. § {section}",
        r"\d{3,4}\.\d{1,5}",
        "https://codes.ohio.gov/ohio-revised-code/section-{section}",
        "Ohio Rev. Code;R.C.;ORC;O.R.C.;Ohio R.C.;Ohio Revised Code Annotated;Page's Ohio Revised Code Annotated;"
        "Baldwin's Ohio Revised Code Annotated",
    ),
    (
        "us-ok-stat",
        "Oklahoma Statutes",
        "Okla. Stat. tit. {title}, § {section}",
        r"\d{1,5}[A-Z]{0,2}(?:[-.]\d{1,4}[A-Z]{0,2}){0,3}",
        "",
        "Okla. Stat. Ann.;Okla. Stat. Ann. tit.;O.S.;Oklahoma Statutes Annotated;West's Oklahoma Statutes Annotated",
    ),
    (
        "us-or-ors",
        "Oregon Revised Statutes",
        "Or. Rev. Stat. § {section}",
        r"\d{1,3}[A-Z]?\.\d{3,4}",
        "https://www.oregonlegislature.gov/bills_laws/ors/ors{1:03}.html",
        "Or. Rev. Stat. Ann.;ORS;O.R.S.;Oregon Revised Statutes Annotated;West's Oregon Revised Statutes Annotated",
    ),
    (
        "us-pa-cs",
        "Pennsylvania Consolidated Statutes",
        "{title} Pa. Cons. Stat. § {section}",
        r"\d{1,5}[A-Z]?(?:\d{3})?(?:\.\d{1,3})?",
        "",
        "Pa.C.S.;Pa. C.S.;Pa.C.S.A.;Pa. C.S.A.;Pa. Cons. Stat. Ann.;Pennsylvania Consolidated Statutes Annotated",
    ),
    (
        "us-pa-ps",
        "Pennsylvania Statutes",
        "{title} Pa. Stat. § {section}",
        r"\d{1,5}(?:-\d{1,4})?(?:\.\d{1,3})?[a-z]?",
        "",
        "P.S.;Pa. Stat. Ann.;Pa. Stat. and Cons. Stat. Ann.;Pa. Stat. and Cons. Stat.;"
        "Purdon's Pennsylvania Statutes;Purdon's Pennsylvania Statutes and Consolidated Statutes Annotated",
    ),
    (
        "us-pr-lpra",
        "Laws of Puerto Rico",
        "P.R. Laws Ann. tit. {title}, § {section}",
        r"\d{1,5}[a-z]{0,2}(?:-\d{1,3})?",
        "",
        "P.R. Laws;L.P.R.A.;LPRA;Laws of Puerto Rico Annotated;P.R. Leyes An.;P.R. Leyes An. tit.;"
        "Leyes de Puerto Rico Anotadas",
    ),
    (
        "us-ri-gl",
        "General Laws of Rhode Island",
        "R.I. Gen. Laws § {section}",
        r"\d{1,2}[A-Z]?-\d{1,3}(?:\.\d{1,2})?-\d{1,4}(?:\.\d{1,3})?",
        "https://webserver.rilegislature.gov/Statutes/TITLE{1}/{1}-{2}/{section}.htm",
        "R.I. Gen. Laws Ann.;R.I.G.L.;RIGL;Rhode Island General Laws;General Laws of Rhode Island Annotated;"
        "West's General Laws of Rhode Island Annotated",
    ),
    (
        "us-sc-code",
        "Code of Laws of South Carolina",
        "S.C. Code Ann. § {section}",
        DASH3,
        "https://www.scstatehouse.gov/code/t{1:02}c{2:03}.php",
        "S.C. Code;South Carolina Code;South Carolina Code Annotated;South Carolina Code of Laws;"
        "Code of Laws of South Carolina 1976 Annotated",
    ),
    (
        "us-sd-cl",
        "South Dakota Codified Laws",
        "S.D. Codified Laws § {section}",
        DASH23,
        "https://sdlegislature.gov/api/Statutes/{section}.html",
        "SDCL;S.D.C.L.;S.D. Codified Laws Ann.;West's South Dakota Codified Laws",
    ),
    (
        "us-tn-code",
        "Tennessee Code",
        "Tenn. Code Ann. § {section}",
        DASH3,
        "",
        "Tenn. Code;T.C.A.;TCA;Tennessee Code Annotated;West's Tennessee Code Annotated",
    ),
    (
        "us-ut-code",
        "Utah Code",
        "Utah Code § {section}",
        DASH3,
        "https://le.utah.gov/xcode/Title{1}/Chapter{2}/{1}-{2}-S{3}.html",
        "Utah Code Ann.;U.C.A.;UCA;Utah Code Annotated;West's Utah Code Annotated",
    ),
    (
        "us-va-code",
        "Code of Virginia",
        "Va. Code Ann. § {section}",
        r"\d{1,2}\.?\d?[A-Z]?-\d{1,5}(?:\.\d{1,3}){0,3}(?::\d{1,3})?",
        "https://law.lis.virginia.gov/vacode/{section}/",
        "Va. Code;Virginia Code;Virginia Code Annotated;Code of Virginia 1950;West's Annotated Code of Virginia",
    ),
    (
        "us-vi-code",
        "Virgin Islands Code",
        "V.I. Code Ann. tit. {title}, § {section}",
        PLAIN,
        "",
        "V.I. Code;V.I.C.;VIC;Virgin Islands Code Annotated",
    ),
    (
        "us-vt-stat",
        "Vermont Statutes",
        "Vt. Stat. Ann. tit. {title}, § {section}",
        r"\d{1,5}[A-Za-z]{0,2}(?:-\d{3})?",
        "",
        "V.S.A.;VSA;Vt. Stat.;Vermont Statutes Annotated;West's Vermont Statutes Annotated",
    ),
    (
        "us-wa-rcw",
        "Revised Code of Washington",
        "Wash. Rev. Code § {section}",
        r"\d{1,2}[A-Z]?\.(?:\d{1,3}[A-Z]?\.\d{3,4}|\d{1,2}[A-Z]?-\d{3,4}[A-Z]?)",
        "https://app.leg.wa.gov/RCW/default.aspx?cite={section}",
        "Wash. Rev. Code Ann.;RCW;R.C.W.;RCWA;Washington Revised Code;Revised Code of Washington Annotated",
    ),
    (
        "us-wi-stat",
        "Wisconsin Statutes",
        "Wis. Stat. § {section}",
        r"\d{1,3}\.\d{1,4}[a-z]{0,2}",
        "",
        "Wis. Stat. Ann.;Wis. Stats.;Wisconsin Statutes Annotated;West's Wisconsin Statutes Annotated;W.S.A.",
    ),
    (
        "us-wv-code",
        "West Virginia Code",
        "W. Va. Code § {section}",
        DASH3,
        "https://code.wvlegislature.gov/{section}/",
        "W. Va. Code Ann.;Michie's West Virginia Code Annotated;West's Annotated Code of West Virginia;WV Code",
    ),
    (
        "us-wy-stat",
        "Wyoming Statutes",
        "Wyo. Stat. Ann. § {section}",
        r"\d{1,2}(?:\.\d)?-\d{1,2}(?:\.[A-Z])?-\d{3,4}",
        "",
        "Wyo. Stat.;W.S.;Wyoming Statutes Annotated;West's Wyoming Statutes Annotated",
    ),
    (
        "us-ucc",
        "Uniform Commercial Code",
        "U.C.C. § {section}",
        r"\d{1,2}[A-Z]?-\d{3}[A-Z]?",
        "",
        "UCC;U.C.C.;U. C. C.",
    ),
    # -- Louisiana ---------------------------------------------------------
    (
        "us-la-rs",
        "Louisiana Revised Statutes",
        "La. Stat. Ann. § {section}",
        r"\d{1,2}:(?:\d{1,2}[A-Z]?-\d{3}|\d{1,5}(?:\.\d{1,3}){0,3})",
        "",
        "La. Rev. Stat.;La. Rev. Stat. Ann.;La. R.S.;LSA-R.S.;La. Stat.;West's Louisiana Statutes Annotated;"
        "West's Louisiana Revised Statutes;Louisiana Statutes Annotated",
    ),
    (
        "us-la-chc",
        "Louisiana Children's Code",
        "La. Child. Code Ann. art. {section}",
        ARTICLE,
        "",
        "La. Child. Code;La. Ch. C.;La. Ch.C.;La. Children's Code;LSA-Ch.C.;West's Louisiana Children's Code Annotated",
    ),
    (
        "us-la-cc",
        "Louisiana Civil Code",
        "La. Civ. Code Ann. art. {section}",
        ARTICLE,
        "",
        "La. Civ. Code;La. C.C.;LSA-C.C.;La. Civil Code;West's Louisiana Civil Code Annotated",
    ),
    (
        "us-la-ccp",
        "Louisiana Code of Civil Procedure",
        "La. Code Civ. Proc. Ann. art. {section}",
        ARTICLE,
        "",
        "La. Code Civ. Proc.;La. C.C.P.;LSA-C.C.P.;La. Code Civ. P.;West's Louisiana Code of Civil Procedure Annotated",
    ),
    (
        "us-la-ccrp",
        "Louisiana Code of Criminal Procedure",
        "La. Code Crim. Proc. Ann. art. {section}",
        ARTICLE,
        "",
        "La. Code Crim. Proc.;La. C.Cr.P.;LSA-C.Cr.P.;La. Code Crim. P.;"
        "West's Louisiana Code of Criminal Procedure Annotated",
    ),
    (
        "us-la-ce",
        "Louisiana Code of Evidence",
        "La. Code Evid. Ann. art. {section}",
        ARTICLE,
        "",
        "La. Code Evid.;La. C.E.;LSA-C.E.;West's Louisiana Code of Evidence Annotated",
    ),
    # -- Texas outside the subject codes -----------------------------------
    (
        "us-tx-cr",
        "Texas Code of Criminal Procedure",
        "Tex. Code Crim. Proc. Ann. art. {section}",
        r"\d{1,3}[A-Z]?\.\d{1,4}[a-z]?(?:-\d{1,2})?",
        "https://statutes.capitol.texas.gov/Docs/CR/htm/CR.{1}.htm#{section}",
        "Tex. Code Crim. Proc.;Tex. Crim. Proc. Code;Tex. Crim. Proc. Code Ann.;Tex. Code of Crim. Proc.;"
        "Vernon's Texas Code of Criminal Procedure Annotated",
    ),
    (
        "us-tx-rcs",
        "Texas Revised Civil Statutes",
        "Tex. Rev. Civ. Stat. Ann. art. {section}",
        r"\d{1,4}[a-z]{0,2}(?:-\d{1,3}[a-z]?)?",
        "",
        "Tex. Rev. Civ. Stat.;V.T.C.S.;VTCS;Vernon's Texas Revised Civil Statutes Annotated;Vernon's Ann. Civ. St.",
    ),
    (
        "us-tx-bca",
        "Texas Business Corporation Act (expired 2010)",
        "Tex. Bus. Corp. Act Ann. art. {section}",
        r"\d{1,2}\.\d{2}(?:-\d{1,2})?",
        "",
        "Tex. Bus. Corp. Act;TBCA;Texas Business Corporation Act;"
        "Vernon's Texas Business Corporation Act Annotated",
    ),
    (
        "us-tx-prob",
        "Texas Probate Code (repealed 2014)",
        "Tex. Prob. Code Ann. § {section}",
        r"\d{1,4}[A-Z]{0,2}",
        "",
        "Tex. Prob. Code;Texas Probate Code;Vernon's Texas Probate Code Annotated",
    ),
    (
        "us-tx-insart",
        "Texas Insurance Code (old articles)",
        "Tex. Ins. Code Ann. art. {section}",
        r"\d{1,2}[A-Z]?\.\d{1,3}(?:-\d{1,2}[A-Z]?)?",
        "",
        "Tex. Ins. Code art.;Vernon's Texas Insurance Code Annotated",
    ),
    # -- other places in the laws.json list --------------------------------
    (
        "us-nn-code",
        "Navajo Nation Code",
        "Navajo Nation Code Ann. tit. {title}, § {section}",
        PLAIN,
        "",
        "Navajo Nation Code Annotated;N.N.C.;NNC;Navajo Nation Code",
    ),
    (
        "us-cz-code",
        "Panama Canal Code",
        "C.Z. Code tit. {title}, § {section}",
        PLAIN,
        "",
        "Canal Zone Code",
    ),
    # -- administrative codes ----------------------------------------------
    (
        "us-ak-admin",
        "Alaska Administrative Code",
        "Alaska Admin. Code tit. {title}, § {section}",
        r"\d{2,3}\.\d{3}",
        "https://www.akleg.gov/basis/aac.asp?media=print&secStart={title}.{section}&secEnd={title}.{section}",
        "AAC;A.A.C.",
    ),
    ("us-al-admin", "Alabama Administrative Code", "Ala. Admin. Code r. {section}", ADMIN, "", ""),
    (
        "us-ar-admin",
        "Code of Arkansas Rules",
        "{title} Ark. Code R. § {section}",
        ADMIN,
        "",
        "CARR;Ark. Admin. Code;Arkansas Administrative Code",
    ),
    (
        "us-as-admin",
        "American Samoa Administrative Code",
        "Am. Samoa Admin. Code § {section}",
        ADMIN,
        "",
        "A.S.A.C.;ASAC",
    ),
    (
        "us-az-admin",
        "Arizona Administrative Code",
        "Ariz. Admin. Code § {section}",
        r"R\d{1,2}-\d{1,2}(?:\.\d)?-[A-Z]?\d{1,5}(?:\.\d{2})?",
        "",
        "A.A.C.",
    ),
    (
        "us-ca-ccr",
        "California Code of Regulations",
        "Cal. Code Regs. tit. {title}, § {section}",
        r"\d{1,6}(?:[-.]\d{1,5}){0,4}[a-z]{0,2}",
        "",
        "C.C.R.;CCR;Cal. Code of Regs.;Cal. Admin. Code;California Administrative Code",
    ),
    (
        "us-co-admin",
        "Colorado Code of Regulations",
        "{title} Colo. Code Regs. § {section}",
        ADMIN,
        "",
        "CCR;C.C.R.;Code of Colorado Regulations",
    ),
    (
        "us-ct-admin",
        "Regulations of Connecticut State Agencies",
        "Conn. Agencies Regs. § {section}",
        ADMIN,
        "",
        "RCSA;R.C.S.A.;Regs., Conn. State Agencies",
    ),
    (
        "us-dc-admin",
        "District of Columbia Municipal Regulations",
        "D.C. Mun. Regs. tit. {title}, § {section}",
        ADMIN,
        "",
        "DCMR;D.C.M.R.;D.C. Code Mun. Regs.;D.C. Code Mun. Regs. tit.;Code of D.C. Municipal Regulations",
    ),
    (
        "us-de-admin",
        "Delaware Administrative Code",
        "{title} Del. Admin. Code § {section}",
        ADMIN,
        "",
        "Del. Code Regs.;DE Admin. Code;Code of Delaware Regulations",
    ),
    (
        "us-fl-admin",
        "Florida Administrative Code",
        "Fla. Admin. Code Ann. r. {section}",
        r"\d{1,2}[A-Z]{0,3}\d{0,3}-\d{1,3}\.\d{3,6}",
        "https://flrules.org/gateway/ruleno.asp?id={section}",
        "Fla. Admin. Code;Fla. Admin. Code R.;F.A.C.;FAC;Florida Administrative Code Annotated",
    ),
    (
        "us-ga-admin",
        "Rules and Regulations of the State of Georgia",
        "Ga. Comp. R. & Regs. {section}",
        ADMIN,
        "",
        "Ga. Comp. R. & Regs. r.;Official Compilation Rules and Regulations of the State of Georgia",
    ),
    (
        "us-gu-admin",
        "Administrative Rules and Regulations of the Government of Guam",
        "{title} Guam Admin. R. & Regs. § {section}",
        ADMIN,
        "",
        "G.A.R.;GAR;Guam Administrative Rules and Regulations",
    ),
    (
        "us-hi-admin",
        "Hawaii Administrative Rules",
        "Haw. Code R. § {section}",
        ADMIN,
        "",
        "Haw. Admin. Rules;HAR;H.A.R.;Hawai'i Administrative Rules;Code of Hawaii Rules",
    ),
    (
        "us-ia-admin",
        "Iowa Administrative Code",
        "Iowa Admin. Code r. {title}-{section}",
        r"\d{1,3}[A-Z]?\.\d{1,3}",
        "https://www.legis.iowa.gov/docs/iac/rule/{title}.{section}.pdf",
        "IAC;I.A.C.",
    ),
    (
        "us-id-admin",
        "Idaho Administrative Code",
        "Idaho Admin. Code r. {section}",
        ADMIN,
        "",
        "IDAPA;I.D.A.P.A.",
    ),
    (
        "us-il-admin",
        "Illinois Administrative Code",
        "Ill. Admin. Code tit. {title}, § {section}",
        ADMIN,
        "",
        "Ill. Adm. Code;Ill. Code R.;Code of Illinois Rules",
    ),
    (
        "us-in-admin",
        "Indiana Administrative Code",
        "{title} Ind. Admin. Code {section}",
        ADMIN,
        "",
        "IAC;I.A.C.;West's Indiana Administrative Code",
    ),
    (
        "us-ks-admin",
        "Kansas Administrative Regulations",
        "Kan. Admin. Regs. § {section}",
        ADMIN,
        "",
        "K.A.R.;KAR",
    ),
    (
        "us-ky-admin",
        "Kentucky Administrative Regulations",
        "{title} Ky. Admin. Regs. {section}",
        r"\d{1,3}:\d{3}[EP]?",
        "https://apps.legislature.ky.gov/law/kar/titles/{title:03}/{1:03}/{2:03}/",
        "KAR;K.A.R.;Kentucky Administrative Regulations Service",
    ),
    (
        "us-la-admin",
        "Louisiana Administrative Code",
        "La. Admin. Code tit. {title}, § {section}",
        ADMIN,
        "",
        "LAC;L.A.C.",
    ),
    (
        "us-ma-admin",
        "Code of Massachusetts Regulations",
        "{title} Mass. Code Regs. {section}",
        ADMIN,
        "",
        "CMR;C.M.R.;Mass. Regs. Code tit.",
    ),
    (
        "us-md-admin",
        "Code of Maryland Regulations",
        "Md. Code Regs. {section}",
        r"\d{2}[A-Z]?\.\d{2}[A-Z]?\.\d{2}[A-Z]?\.\d{2}(?:-\d{1,2})?[A-Z]?",
        "",
        "COMAR;C.O.M.A.R.",
    ),
    (
        "us-me-admin",
        "Code of Maine Rules",
        "{title} Me. Code R. § {section}",
        ADMIN,
        "",
        "C.M.R.;CMR",
    ),
    (
        "us-mi-admin",
        "Michigan Administrative Code",
        "Mich. Admin. Code r. {section}",
        ADMIN,
        "",
        "Mich. Admin. Code R;MAC R;Mich. Admin. Code, R",
    ),
    (
        "us-mn-admin",
        "Minnesota Rules",
        "Minn. R. {section}",
        r"\d{4}\.\d{4}",
        "https://www.revisor.mn.gov/rules/{section}/",
        "Minn. Rules;Minn. Rule",
    ),
    (
        "us-mo-admin",
        "Missouri Code of State Regulations",
        "Mo. Code Regs. Ann. tit. {title}, § {section}",
        ADMIN,
        "",
        "Mo. Code Regs.;CSR;C.S.R.;Code of State Regulations",
    ),
    (
        "us-mp-admin",
        "Northern Mariana Islands Administrative Code",
        "{title} N. Mar. I. Admin. Code § {section}",
        ADMIN,
        "",
        "NMIAC",
    ),
    (
        "us-ms-admin",
        "Mississippi Administrative Code",
        "{title} Miss. Code R. § {section}",
        ADMIN,
        "",
        "Miss. Admin. Code;Code of Mississippi Rules",
    ),
    (
        "us-mt-admin",
        "Administrative Rules of Montana",
        "Mont. Admin. R. {section}",
        r"\d{1,2}\.\d{1,3}\.\d{1,5}[A-Z]?",
        "",
        "ARM;A.R.M.;Admin. R. Mont.",
    ),
    (
        "us-nc-admin",
        "North Carolina Administrative Code",
        "{title} N.C. Admin. Code {section}",
        r"(?:\d{1,3}[A-Z]? ?)?\.\d{4}",
        "",
        "NCAC;N.C.A.C.;N.C. Admin. Code tit.",
    ),
    (
        "us-nd-admin",
        "North Dakota Administrative Code",
        "N.D. Admin. Code {section}",
        r"\d{1,3}(?:\.\d)?(?:-\d{2}(?:\.\d{1,2})?){2,3}",
        "https://ndlegis.gov/information/acdata/pdf/{1}-{2}-{3}.pdf",
        "NDAC;N.D.A.C.",
    ),
    (
        "us-ne-admin",
        "Nebraska Administrative Code",
        "{title} Neb. Admin. Code § {section}",
        ADMIN,
        "",
        "NAC;N.A.C.;Neb. Admin. R. & Regs.",
    ),
    (
        "us-nh-admin",
        "New Hampshire Code of Administrative Rules",
        "N.H. Code Admin. R. Ann. {title} {section}",
        ADMIN,
        "",
        "N.H. Code Admin. R.;N.H. Admin. Rules;N.H. Admin. R.;N.H. Code R.;Code of New Hampshire Rules",
    ),
    (
        "us-nj-admin",
        "New Jersey Administrative Code",
        "N.J. Admin. Code § {section}",
        r"\d{1,2}[A-Z]{0,2}:\d{1,3}[A-Z]{0,2}-\d{1,3}[A-Z]?(?:\.\d{1,3}[A-Z]?)?",
        "",
        "N.J.A.C.;NJAC",
    ),
    (
        "us-nm-admin",
        "New Mexico Administrative Code",
        "N.M. Code R. § {section}",
        r"\d{1,2}(?:\.\d{1,4}){1,3}",
        "",
        "NMAC;N.M.A.C.;N.M. Admin. Code;Code of New Mexico Rules",
    ),
    (
        "us-nv-admin",
        "Nevada Administrative Code",
        "Nev. Admin. Code § {section}",
        r"\d{1,3}[A-Z]?\.\d{1,7}",
        "https://www.leg.state.nv.us/nac/nac-{1:03}.html",
        "NAC;N.A.C.",
    ),
    (
        "us-ny-nycrr",
        "New York Codes, Rules and Regulations",
        "N.Y. Comp. Codes R. & Regs. tit. {title}, § {section}",
        ADMIN,
        "",
        "NYCRR;N.Y.C.R.R.;New York Compilation of Codes, Rules and Regulations;"
        "Official Compilation of Codes, Rules and Regulations of the State of New York",
    ),
    (
        "us-oh-admin",
        "Ohio Administrative Code",
        "Ohio Admin. Code {section}",
        r"\d{3,4}(?::\d{1,2})?(?:-\d{1,3}){2,4}(?:\.\d{1,3})?",
        "https://codes.ohio.gov/ohio-administrative-code/rule-{section}",
        "Ohio Adm. Code;Ohio Adm.Code;OAC;O.A.C.;Ohio Admin. Code Ann.",
    ),
    (
        "us-ok-admin",
        "Oklahoma Administrative Code",
        "Okla. Admin. Code § {section}",
        ADMIN,
        "",
        "OAC;O.A.C.",
    ),
    (
        "us-or-admin",
        "Oregon Administrative Rules",
        "Or. Admin. R. {section}",
        r"\d{3}-\d{3}-\d{4}",
        "https://secure.sos.state.or.us/oard/view.action?ruleNumber={section}",
        "OAR;O.A.R.;Or. Admin. Rules",
    ),
    (
        "us-pa-admin",
        "Pennsylvania Code",
        "{title} Pa. Code § {section}",
        r"\d{1,4}[a-z]?\.\d{1,4}[a-z]{0,2}",
        "https://www.pacodeandbulletin.gov/Display/pacode?file=/secure/pacode/data/{title:03}/chapter{1}/s{section}.html",
        "Pa. Admin. Code;Pennsylvania Administrative Code",
    ),
    (
        "us-ri-admin",
        "Rhode Island Code of Regulations",
        "{title} R.I. Code R. § {section}",
        ADMIN,
        "",
        "RICR;R.I.C.R.;R.I. Admin. Code",
    ),
    (
        "us-sc-admin",
        "South Carolina Code of Regulations",
        "S.C. Code Ann. Regs. {section}",
        ADMIN,
        "",
        "S.C. Code Regs.;S.C. Code Reg.;Code of Laws of South Carolina 1976 Annotated: Code of Regulations",
    ),
    (
        "us-sd-admin",
        "Administrative Rules of South Dakota",
        "S.D. Admin. R. {section}",
        r"\d{2}(?::\d{2}(?:\.\d{2})?){2,3}(?:\.\d{2})?",
        "https://sdlegislature.gov/api/Rules/{section}.html",
        "ARSD;A.R.S.D.",
    ),
    (
        "us-tn-admin",
        "Rules and Regulations of the State of Tennessee",
        "Tenn. Comp. R. & Regs. {section}",
        ADMIN,
        "",
        "Tenn. Comp. R. & Regs. R.;Official Compilation Rules and Regulations of the State of Tennessee",
    ),
    (
        "us-tx-admin",
        "Texas Administrative Code",
        "{title} Tex. Admin. Code § {section}",
        r"\d{1,4}\.\d{1,5}[a-z]?",
        "",
        "TAC;T.A.C.",
    ),
    (
        "us-ut-admin",
        "Utah Administrative Code",
        "Utah Admin. Code r. {section}",
        ADMIN,
        "",
        "U.A.C.",
    ),
    (
        "us-va-admin",
        "Virginia Administrative Code",
        "{title} Va. Admin. Code § {section}",
        r"\d{1,3}(?:-\d{1,5}(?::\d{1,3})?){1,3}",
        "https://law.lis.virginia.gov/admincode/{title}VAC{section}/",
        "VAC",
    ),
    (
        "us-vi-admin",
        "Virgin Islands Rules and Regulations",
        "{title} V.I. Code R. § {section}",
        ADMIN,
        "",
        "V.I.R. & Regs.;Code of U.S. Virgin Islands Rules",
    ),
    (
        "us-vt-admin",
        "Code of Vermont Rules",
        "{title} Vt. Code R. § {section}",
        ADMIN,
        "",
        "CVR;Vt. Admin. Code",
    ),
    (
        "us-wa-admin",
        "Washington Administrative Code",
        "Wash. Admin. Code § {section}",
        r"\d{1,3}[A-Z]?-\d{1,3}[A-Z]?-\d{3,5}[A-Z]?",
        "https://app.leg.wa.gov/WAC/default.aspx?cite={section}",
        "WAC;W.A.C.",
    ),
    (
        "us-wi-admin",
        "Wisconsin Administrative Code",
        "Wis. Admin. Code {title} § {section}",
        ADMIN,
        "",
        "Wis. Adm. Code",
    ),
    (
        "us-wv-admin",
        "West Virginia Code of State Rules",
        "W. Va. Code R. § {section}",
        ADMIN,
        "",
        "W. Va. C.S.R.;W. Va. CSR",
    ),
    (
        "us-wy-admin",
        "Wyoming Administrative Rules",
        "{title} Wyo. Code R. § {section}",
        ADMIN,
        "",
        "Code of Wyoming Rules;Wyo. Admin. Code",
    ),
]

#: California: id, name, abbreviation (Indigo Book), other short forms used
#: without the state (California court style), split at ";".
CALIFORNIA = """
bpc|Business and Professions|Bus. & Prof.|Bus. & Prof. Code;B & P Code
civ|Civil|Civ.|Civ. Code
ccp|*Code of Civil Procedure|Civ. Proc.|Code Civ. Proc.
com|Commercial|Com.|Com. Code;U. Com. Code
corp|Corporations|Corp.|Corp. Code
edc|Education|Educ.|Ed. Code;Educ. Code
elec|Elections|Elec.|Elec. Code
evid|Evidence|Evid.|Evid. Code
fac|Food and Agricultural|Food & Agric.|Food & Agr. Code;Agric. Code
fam|Family|Fam.|Fam. Code
fgc|Fish and Game|Fish & Game|Fish & G. Code;Fish & Game Code
fin|Financial|Fin.|Fin. Code
gov|Government|Gov't|Gov. Code;Govt. Code
hnc|Harbors and Navigation|Harb. & Nav.|Harb. & Nav. Code
hsc|Health and Safety|Health & Safety|Health & Saf. Code
ins|Insurance|Ins.|Ins. Code
lab|Labor|Lab.|Lab. Code
mvc|Military and Veterans|Mil. & Vet.|Mil. & Vet. Code
pcc|Public Contract|Pub. Cont.|Pub. Contract Code;Pub. Cont. Code
pen|Penal|Penal|Pen. Code
prc|Public Resources|Pub. Res.|Pub. Resources Code;Pub. Res. Code
prob|Probate|Prob.|Prob. Code
puc|Public Utilities|Pub. Util.|Pub. Util. Code
rtc|Revenue and Taxation|Rev. & Tax.|Rev. & Tax. Code;Rev. & Tax Code
shc|Streets and Highways|Sts. & High.|Sts. & Hy. Code;Sts. & High. Code
uic|Unemployment Insurance|Unemp. Ins.|Unemp. Ins. Code
veh|Vehicle|Veh.|Veh. Code
wat|Water|Water|Wat. Code
wic|Welfare and Institutions|Welf. & Inst.|Welf. & Inst. Code
"""

#: Maryland: official article code, name, abbreviation.
MARYLAND = """
gag|Agriculture|Agric.
gab|Alcoholic Beverages and Cannabis|Al. Bev. & Cannabis
gbo|Business Occupations and Professions|Bus. Occ. & Prof.
gbr|Business Regulation|Bus. Reg.
gcl|Commercial Law|Com. Law
gca|Corporations and Associations|Corps. & Ass'ns
gcs|Correctional Services|Corr. Servs.
gcj|Courts and Judicial Proceedings|Cts. & Jud. Proc.
gcr|Criminal Law|Crim. Law
gcp|Criminal Procedure|Crim. Proc.
gec|Economic Development|Econ. Dev.
ged|Education|Educ.
gel|Election Law|Elec. Law
gen|Environment|Envir.
get|Estates and Trusts|Est. & Trusts
gfl|Family Law|Fam. Law
gfi|Financial Institutions|Fin. Inst.
ggp|General Provisions|Gen. Prov.
ghg|Health-General|Health-Gen.
gho|Health Occupations|Health Occ.
ghs|Housing and Community Development|Hous. & Cmty. Dev.
ghu|Human Services|Hum. Servs.
gin|Insurance|Ins.
gle|Labor and Employment|Lab. & Empl.
glu|Land Use|Land Use
glg|Local Government|Local Gov't
gnr|Natural Resources|Nat. Res.
gps|Public Safety|Pub. Safety
gpu|Public Utilities|Pub. Util.
grp|Real Property|Real Prop.
gsf|State Finance and Procurement|State Fin. & Proc.
gsg|State Government|State Gov't
gsp|State Personnel and Pensions|State Pers. & Pens.
gtg|Tax-General|Tax-Gen.
gtp|Tax-Property|Tax-Prop.
gtr|Transportation|Transp.
"""

#: New York: official code, name, abbreviation, acronyms. ``+`` marks laws whose
#: page was opened on nysenate.gov, ``~`` laws whose bare one-word name is kept.
NEW_YORK = """
abc|Alcoholic Beverage Control|Alco. Bev. Cont.|
abp|Abandoned Property|Aband. Prop.|
aca|Arts and Cultural Affairs|Arts & Cult. Aff.|
acg|Alternative County Government|Alt. County Gov't|
agm|Agriculture and Markets|Agric. & Mkts.|
bnk+~|Banking|Banking|
bsc+|Business Corporation|Bus. Corp.|BCL
bvo|Benevolent Orders|Ben. Ord.|
cal|Canal|Canal|
can|Cannabis||
cco|Cooperative Corporations|Coop. Corp.|
cnt|County|County|
com|Economic Development|Econ. Dev.|
cor~|Correction|Correct.|
cpl+|Criminal Procedure|Crim. Proc.|CPL;C.P.L.
cvr+|Civil Rights|Civ. Rights|
cvs|Civil Service|Civ. Serv.|
dcd+|Debtor and Creditor|Debt. & Cred.|DCL
dom+|Domestic Relations|Dom. Rel.|DRL
edn~|Education|Educ.|
edp|Eminent Domain Procedure|Em. Dom. Proc.|EDPL
eld|Elder|Elder|
eln~|Election|Elec.|
eml|Employers' Liability|Empl'rs Liab.|
eng|Energy|Energy|
env|Environmental Conservation|Envtl. Conserv.|ECL
ept+|Estates, Powers and Trusts|Est. Powers & Trusts|EPTL;E.P.T.L.
exc+~|Executive|Exec.|
fis+|Financial Services|Fin. Serv.|
gas|General Associations|Gen. Ass'ns|
gbs+|General Business|Gen. Bus.|GBL
gcn|General Construction|Gen. Constr.|
gct|General City|Gen. City|
gmu+|General Municipal|Gen. Mun.|GML
gob+|General Obligations|Gen. Oblig.|GOL
hay|Highway|High.|
ind|Indian|Indian|
isc+~|Insurance|Ins.|
jud~|Judiciary|Jud.|
lab+~|Labor|Lab.|
leg|Legislative|Legis.|
lfn|Local Finance|Local Fin.|
lie+~|Lien|Lien|
llc+|Limited Liability Company|Ltd. Liab. Co.|LLCL
mdw|Multiple Dwelling|Mult. Dwell.|
mhr|Municipal Home Rule|Mun. Home Rule|
mhy|Mental Hygiene|Mental Hyg.|MHL
mil|Military|Mil.|
mre|Multiple Residence|Mult. Resid.|
nav|Navigation|Nav.|
npc+|Not-for-Profit Corporation|Not-for-Profit Corp.|N-PCL;NPCL
par|Parks, Recreation and Historic Preservation|Parks Rec. & Hist. Preserv.|
pba|Public Authorities|Pub. Auth.|
pbb|Public Buildings|Pub. Bldgs.|
pbg|Public Housing|Pub. Hous.|
pbh+|Public Health|Pub. Health|PHL
pbl|Public Lands|Pub. Lands|
pbo|Public Officers|Pub. Off.|
pbs|Public Service|Pub. Serv.|
pen+~|Penal|Penal|
pep+|Personal Property|Pers. Prop.|
pml|Racing, Pari-Mutuel Wagering and Breeding|Rac. Pari-Mut. Wag. & Breed.|PML
ppd|State Printing and Public Documents|State Print. & Pub. Docs.|
ptr+|Partnership|P'ship|
pvh|Private Housing Finance|Priv. Hous. Fin.|PHFL
rat|Rapid Transit|Rapid Trans.|
rco|Religious Corporations|Relig. Corp.|RCL
rel|Rural Electric Cooperative|Rural Elec. Coop.|
rpa+|Real Property Actions and Proceedings|Real Prop. Acts.|RPAPL;R.P.A.P.L.
rpp+|Real Property|Real Prop.|RPL
rpt|Real Property Tax|Real Prop. Tax|RPTL
rrd|Railroad|R.R.|
rss|Retirement and Social Security|Retire. & Soc. Sec.|RSSL
scc|Second Class Cities|Second Class Cities|
sos|Social Services|Soc. Serv.|
stf+|State Finance|State Fin.|
stl|State|State|
stt|State Technology|State Tech.|
swc|Soil and Water Conservation Districts|Soil & Water Conserv. Dist.|
tax+~|Tax|Tax|
tcp|Transportation Corporations|Transp. Corp.|
tra|Transportation|Transp.|
twn|Town|Town|
vat+|Vehicle and Traffic|Veh. & Traf.|VTL;V.T.L.
vaw|Volunteer Ambulance Workers' Benefit|Vol. Ambul. Workers' Ben.|
vet|Veterans' Services||
vil|Village|Village|
vol|Volunteer Firefighters' Benefit|Vol. Fire. Ben.|
wkc+|Workers' Compensation|Workers' Comp.|WCL
"""

#: New York acts and rules that are not called "Law".
NEW_YORK_OTHER = """
cvp|New York Civil Practice Law and Rules|N.Y. C.P.L.R.|CPLR;C.P.L.R.;N.Y. CPLR;Civil Practice Law and Rules
ucc|New York Uniform Commercial Code|N.Y. U.C.C.|N.Y. UCC;N.Y. U.C.C. Law;NYUCC;NY UCC
sap|New York State Administrative Procedure Act|N.Y. A.P.A.|SAPA;N.Y. A.P.A. Law;N.Y. State Admin. Proc. Act
slg|New York Statute of Local Governments|N.Y. Stat. of Local Gov'ts|
scp|New York Surrogate's Court Procedure Act|N.Y. Surr. Ct. Proc. Act|SCPA;S.C.P.A.;Surrogate's Court Procedure Act
fct|New York Family Court Act|N.Y. Fam. Ct. Act|Family Court Act;Family Ct. Act
cta|New York Court of Claims Act|N.Y. Ct. Cl. Act|Court of Claims Act
nca|New York City Civil Court Act|N.Y. City Civ. Ct. Act|Civil Court Act
ncc|New York City Criminal Court Act|N.Y. City Crim. Ct. Act|
uct|New York Uniform City Court Act|N.Y. Uniform City Ct. Act|UCCA;Uniform City Court Act
udc|New York Uniform District Court Act|N.Y. Uniform Dist. Ct. Act|UDCA;Uniform District Court Act
ujc|New York Uniform Justice Court Act|N.Y. Uniform Just. Ct. Act|UJCA;Uniform Justice Court Act
occ|New York Code of Criminal Procedure (repealed)|N.Y. Code Crim. Proc.|
ucl|New York Unconsolidated Laws|N.Y. Unconsol. Law|N.Y. Unconsol. Laws;McKinney's Unconsolidated Laws
"""

#: Texas: official code, name, abbreviation, other forms.
TEXAS = """
ag|Agriculture|Agric.|
al|Alcoholic Beverage|Alco. Bev.|
bc|Business and Commerce|Bus. & Com.|TBCC
bo|Business Organizations|Bus. Orgs.|TBOC;Tex. Bus. Org. Code
cp|Civil Practice and Remedies|Civ. Prac. & Rem.|CPRC;TCPRC
ed|Education|Educ.|
el|Election|Elec.|
es|Estates|Est.|Tex. Estates Code
fa|Family|Fam.|
fi|Finance|Fin.|
gv|Government|Gov't|Tex. Govt. Code;Tex. Gov. Code
hr|Human Resources|Hum. Res.|
hs|Health and Safety|Health & Safety|
in|Insurance|Ins.|
la|Labor|Lab.|Tex. Labor Code
lg|Local Government|Loc. Gov't|Tex. Local Gov't Code
nr|Natural Resources|Nat. Res.|
oc|Occupations|Occ.|
pe|Penal|Penal|Tex. Pen. Code
pr|Property|Prop.|
pw|Parks and Wildlife|Parks & Wild.|
sd|Special District Local Laws|Spec. Dists.|
tn|Transportation|Transp.|
tx|Tax|Tax|
ut|Utilities|Util.|
wa|Water|Water|
"""

#: Verified constitution pages.
CONSTITUTION_URL = {
    "az": "https://www.azleg.gov/const/{title}/{section}.htm",
    "oh": "https://codes.ohio.gov/ohio-constitution/section-{title}.{section}",
    "tx": "https://statutes.capitol.texas.gov/Docs/CN/htm/CN.{title}.htm",
    "va": "https://law.lis.virginia.gov/constitution/article{title}/section{section}/",
}
#: Places without a constitution of their own.
NO_CONSTITUTION = {"dc", "gu", "vi"}

#: code_id | first | last | transform | names split at ";". The first and last
#: sections were read on an official page, or (California, Colorado, Georgia,
#: Illinois, New Jersey, Pennsylvania) in search results.
ACTS = """
us-ca-bpc|17200||{n}|California Unfair Competition Law;California UCL
us-ca-civ|1750|1784|{n}|California Consumers Legal Remedies Act;California Consumer Legal Remedies Act;Consumers Legal Remedies Act;CLRA
us-ca-civ|1790||{n}|Song-Beverly Consumer Warranty Act;Song-Beverly Act
us-ca-civ|1798.100|1798.199.100|{n}|California Consumer Privacy Act;California Consumer Privacy Act of 2018;CCPA;California Privacy Rights Act;California Privacy Rights Act of 2020;CPRA
us-ca-civ|3426||{n}|California Uniform Trade Secrets Act;CUTSA
us-ca-civ|56|56.37|{n}|California Confidentiality of Medical Information Act;Confidentiality of Medical Information Act;CMIA
us-ca-corp|17701.01|17713.13|{n}|California Revised Uniform Limited Liability Company Act
us-ca-corp|25000|25707|{n}|California Corporate Securities Law of 1968;Corporate Securities Law of 1968
us-ca-gov|12900|12996|{n}|California Fair Employment and Housing Act;Fair Employment and Housing Act;FEHA
us-co-rs|6-1-101||{n}|Colorado Consumer Protection Act
us-co-rs|6-1-1301|6-1-1314|{n}|Colorado Privacy Act
us-co-rs|7-74-101||{n}|Colorado Uniform Trade Secrets Act
us-ct-gs|33-600||{n}|Connecticut Business Corporation Act
us-ct-gs|35-50|35-58|{n}|Connecticut Uniform Trade Secrets Act
us-ct-gs|42-110a|42-110q|{n}|Connecticut Unfair Trade Practices Act;CUTPA
us-ct-gs|42-515||{n}|Connecticut Data Privacy Act;CTDPA
us-dc-code|28-3901|28-3913|{n}|District of Columbia Consumer Protection Procedures Act;D.C. Consumer Protection Procedures Act
us-de-code|10/5701|10/5725|10/{n}|Delaware Uniform Arbitration Act;DUAA
us-de-code|10/5801|10/5812|10/{n}|Delaware Rapid Arbitration Act;DRAA
us-de-code|12/3801|12/3888|12/{n}|Delaware Statutory Trust Act;DSTA
us-de-code|19/1101|19/1115|19/{n}|Delaware Wage Payment and Collection Act
us-de-code|6/12A-101|6/12A-117|6/{n}|Delaware Uniform Electronic Transactions Act;Delaware UETA
us-de-code|6/12D-101|6/12D-111|6/{n}|Delaware Personal Data Privacy Act
us-de-code|6/1301|6/1312|6/{n}|Delaware Uniform Fraudulent Transfer Act;DUFTA
us-de-code|6/15-101|6/15-1210|6/{n}|Delaware Revised Uniform Partnership Act;DRUPA
us-de-code|6/17-101|6/17-1208|6/{n}|Delaware Revised Uniform Limited Partnership Act;DRULPA;Delaware Limited Partnership Act
us-de-code|6/18-101|6/18-1208|6/{n}|Delaware Limited Liability Company Act;DLLCA;Delaware LLC Act
us-de-code|6/2001|6/2009|6/{n}|Delaware Uniform Trade Secrets Act;DUTSA
us-de-code|6/2511|6/2528|6/{n}|Delaware Consumer Fraud Act
us-de-code|6/2531|6/2536|6/{n}|Delaware Uniform Deceptive Trade Practices Act;Delaware Deceptive Trade Practices Act
us-de-code|6/2551|6/2557|6/{n}|Delaware Franchise Security Law
us-de-code|6/2701A|6/2703A|6/{n}|Delaware Asset-Backed Securities Facilitation Act;Asset-Backed Securities Facilitation Act
us-de-code|8/101|8/398|8/{n}|Delaware General Corporation Law;General Corporation Law of the State of Delaware;General Corporation Law of Delaware;Delaware Corporation Law;DGCL;D.G.C.L.
us-fl-stat|501.201|501.213|{n}|Florida Deceptive and Unfair Trade Practices Act;FDUTPA
us-fl-stat|501.701||{n}|Florida Digital Bill of Rights
us-fl-stat|605.0101|605.1108|{n}|Florida Revised Limited Liability Company Act
us-fl-stat|607.0101||{n}|Florida Business Corporation Act;FBCA
us-fl-stat|620.1101||{n}|Florida Revised Uniform Limited Partnership Act;Florida Revised Uniform Limited Partnership Act of 2005
us-fl-stat|620.81001||{n}|Florida Revised Uniform Partnership Act;Revised Uniform Partnership Act of 1995
us-fl-stat|682.01|682.25|{n}|Revised Florida Arbitration Code;Florida Arbitration Code
us-fl-stat|688.001|688.009|{n}|Florida Uniform Trade Secrets Act;FUTSA
us-fl-stat|726.101|726.201|{n}|Florida Uniform Fraudulent Transfer Act;FUFTA
us-ga-code|10-1-760|10-1-767|{n}|Georgia Trade Secrets Act;Georgia Trade Secrets Act of 1990
us-il-ilcs|740/14/1||740/14/{n}|Illinois Biometric Information Privacy Act;Biometric Information Privacy Act;BIPA
us-il-ilcs|765/1065/1|765/1065/9|765/1065/{n}|Illinois Trade Secrets Act
us-il-ilcs|805/180/1-1||805/180/{n}|Illinois Limited Liability Company Act
us-il-ilcs|805/5/1.01||805/5/{n}|Illinois Business Corporation Act;Illinois Business Corporation Act of 1983;Business Corporation Act of 1983
us-il-ilcs|815/505/1||815/505/{n}|Illinois Consumer Fraud and Deceptive Business Practices Act;Consumer Fraud and Deceptive Business Practices Act;Illinois Consumer Fraud Act;ICFA
us-il-ilcs|820/90/1||820/90/{n}|Illinois Freedom to Work Act
us-ks-sa|50-623||{n}|Kansas Consumer Protection Act;KCPA
us-ma-gl|149/24L|149/24L||Massachusetts Noncompetition Agreement Act;MNAA
us-ma-gl|156D/1.01||156D/{n}|Massachusetts Business Corporation Act
us-ma-gl|93/42|93/42G|93/{n}|Massachusetts Uniform Trade Secrets Act
us-ma-gl|93A/1|93A/11|93A/{n}|Massachusetts Consumer Protection Act;Chapter 93A
us-md-gcl|11-1201|11-1209|{n}|Maryland Uniform Trade Secrets Act;MUTSA
us-md-gcl|13-101|13-501|{n}|Maryland Consumer Protection Act
us-mi-mcl|445.1901||{n}|Michigan Uniform Trade Secrets Act
us-mi-mcl|445.901||{n}|Michigan Consumer Protection Act
us-mi-mcl|450.1101|450.2098|450.{n+1000}|Michigan Business Corporation Act
us-mi-mcl|450.4101|450.5200|450.{n+4000}|Michigan Limited Liability Company Act
us-mn-stat|302A.001||{n}|Minnesota Business Corporation Act
us-mn-stat|322C.0101||{n}|Minnesota Revised Uniform Limited Liability Company Act
us-mn-stat|325C.01|325C.08|{n}|Minnesota Uniform Trade Secrets Act
us-mn-stat|325M.10||{n}|Minnesota Consumer Data Privacy Act
us-mo-rs|407.010||{n}|Missouri Merchandising Practices Act;MMPA
us-mo-rs|417.450|417.467|{n}|Missouri Uniform Trade Secrets Act
us-nc-gs|55-1-01||{n}|North Carolina Business Corporation Act
us-nc-gs|57D-1-01||{n}|North Carolina Limited Liability Company Act
us-nc-gs|66-152|66-157|{n}|North Carolina Trade Secrets Protection Act
us-ne-stat|87-501|87-507|{n}|Nebraska Trade Secrets Act
us-nj-stat|56:10-1||{n}|New Jersey Franchise Practices Act
us-nj-stat|56:15-1|56:15-9|{n}|New Jersey Trade Secrets Act
us-nj-stat|56:8-1||{n}|New Jersey Consumer Fraud Act
us-nv-rs|598.0903||{n}|Nevada Deceptive Trade Practices Act
us-nv-rs|600A.010|600A.100|{n}|Nevada Uniform Trade Secrets Act
us-oh-rc|1333.61|1333.69|{n}|Ohio Uniform Trade Secrets Act
us-oh-rc|1345.01||{n}|Ohio Consumer Sales Practices Act
us-oh-rc|1706.01|1706.84|{n}|Ohio Revised Limited Liability Company Act
us-pa-ps|43/260.1||43/260.{n}|Pennsylvania Wage Payment and Collection Law;WPCL
us-pa-ps|73/201-1|73/201-9.3|73/201-{n}|Pennsylvania Unfair Trade Practices and Consumer Protection Law;UTPCPL
us-ri-gl|7-16-1||{n}|Rhode Island Limited Liability Company Act
us-tx-bc|15.01|15.52|{n}|Texas Free Enterprise and Antitrust Act of 1983;Texas Free Enterprise and Antitrust Act
us-tx-bc|17.41|17.63|{n}|Texas Deceptive Trade Practices-Consumer Protection Act;Deceptive Trade Practices-Consumer Protection Act;Texas Deceptive Trade Practices Act;DTPA
us-tx-bc|24.001|24.013|{n}|Texas Uniform Fraudulent Transfer Act;TUFTA
us-tx-bc|322.001|322.021|{n}|Texas Uniform Electronic Transactions Act;TUETA
us-tx-bc|541.001|541.205|{n}|Texas Data Privacy and Security Act;TDPSA
us-tx-cp|134A.001|134A.008|{n}|Texas Uniform Trade Secrets Act;TUTSA
us-tx-cp|171.001|171.098|{n}|Texas Arbitration Act;Texas General Arbitration Act
us-tx-cp|27.001|27.011|{n}|Texas Citizens Participation Act
us-ut-code|13-61-101||{n}|Utah Consumer Privacy Act
us-va-code|13.1-1000|13.1-1099.27|{n}|Virginia Limited Liability Company Act
us-va-code|13.1-601|13.1-792|{n}|Virginia Stock Corporation Act
us-va-code|59.1-196|59.1-207|{n}|Virginia Consumer Protection Act;VCPA
us-va-code|59.1-336|59.1-343|{n}|Virginia Uniform Trade Secrets Act;VUTSA
us-va-code|59.1-501.1|59.1-509.2|{n}|Virginia Uniform Computer Information Transactions Act;Virginia UCITA
us-va-code|59.1-575|59.1-585|{n}|Virginia Consumer Data Protection Act;VCDPA
us-wa-rcw|19.100.010|19.100.940|{n}|Washington Franchise Investment Protection Act
us-wa-rcw|19.108.010|19.108.930|{n}|Washington Uniform Trade Secrets Act
us-wa-rcw|19.373.005|19.373.900|{n}|Washington My Health My Data Act;My Health My Data Act
us-wa-rcw|19.86.010|19.86.920|{n}|Washington Consumer Protection Act
us-wa-rcw|23B.01.010||{n}|Washington Business Corporation Act
us-wa-rcw|25.15.006|25.15.905|{n}|Washington Limited Liability Company Act
"""


def table(text: str) -> list[list[str]]:
    """Split a ``|`` table written as a string."""
    return [line.split("|") for line in text.strip().splitlines()]


def lead(cite: str) -> str:
    """Return the words of a cite form that come before the number: ``Ala. Code``."""
    words = cite.replace("{title}", "").replace("{section}", "")
    return re.sub(r"\s*(?:§|, §|,|-)?\s*$", "", re.sub(r"\s+", " ", words)).strip(" ,-")


def spellings(form: str) -> set[str]:
    """Add the closed-up spelling and the ``&``/``and`` spellings of a form."""
    out = {form}
    if " & " in form:
        out.add(form.replace(" & ", " and "))
    elif " and " in form and "." not in form:
        out.add(form.replace(" and ", " & "))
    for one in list(out):
        if len(re.findall(r"[a-z.]\. (?=[A-Z&])", one)) and " and " not in one:
            closed = (
                re.sub(r"(?<=\.) (?=[A-Z&])", "", one).replace("& ", "&")
                if "&" in one
                else re.sub(r"(?<=\.) (?=[A-Z])", "", one)
            )
            out.add(closed)
    return out


def subject_codes() -> tuple[list[tuple[str, str, str, str, str, str]], dict[str, set[str]]]:
    """Expand the California, Maryland, New York and Texas lists."""
    codes: list[tuple[str, str, str, str, str, str]] = []
    forms: dict[str, set[str]] = {}
    for key, name, short, bare in table(CALIFORNIA):
        full = name[1:] if name.startswith("*") else f"{name} Code"
        code = f"us-ca-{key}"
        codes.append((code, f"California {full}", f"Cal. {short} Code § {{section}}", CAL, "", ""))
        forms[code] = {
            f"Cal. {full}",
            f"California {full}",
            f"West's Annotated California {full}",
            f"Deering's California {full}",
            f"Cal. {short} Code Ann.",
            f"{full} of California",
            f"{full} of the State of California",
        }
        for one in filter(None, bare.split(";")):
            forms[code] |= {one, f"Cal. {one}"}
    for key, name, short in table(MARYLAND):
        code = f"us-md-{key}"
        codes.append(
            (
                code,
                f"Maryland Code, {name}",
                f"Md. Code Ann., {short} § {{section}}",
                r"\d{1,2}[A-Z]?(?:\.\d)?-\d{3,4}(?:\.\d{1,3})?",
                f"https://mgaleg.maryland.gov/mgawebsite/Laws/StatuteText?article={key}&section={{section}}",
                "",
            )
        )
        forms[code] = {
            f"{a}{b}"
            for a in ("Md. Code Ann., ", "Md. Code, ", "Md. Ann. Code, ")
            for b in (short, name)
        }
        forms[code] |= {
            f"Maryland Code Annotated, {name}",
            f"Maryland {name} Article",
            f"{name} Article",
            f"{name} Article of the Annotated Code of Maryland",
            f"Annotated Code of Maryland, {name}",
        }
    for key, name, short, acronyms in table(NEW_YORK):
        code, law = f"us-ny-{key[:3]}", f"{name} Law"
        url = (
            f"https://www.nysenate.gov/legislation/laws/{key[:3].upper()}/{{section}}"
            if "+" in key
            else ""
        )
        codes.append(
            (code, f"New York {law}", f"N.Y. {short or name} Law § {{section}}", NYS, url, "")
        )
        forms[code] = {
            f"N.Y. {law}",
            f"NY {law}",
            f"New York State {law}",
            f"McKinney's {law}",
            f"{law} of the State of New York",
        }
        if " " in name or "~" in key:
            forms[code].add(law)
        for one in filter(None, acronyms.split(";")):
            forms[code] |= {one, f"N.Y. {one}"}
    for key, name, short, more in table(NEW_YORK_OTHER):
        code = f"us-ny-{key}"
        url = (
            f"https://www.nysenate.gov/legislation/laws/{key.upper()}/{{section}}"
            if key in ("cvp", "ucc")
            else ""
        )
        gap = " " if key == "cvp" else " § "
        codes.append(
            (
                code,
                name,
                f"{short}{gap}{{section}}",
                r"R?" + NYS if key == "cvp" else NYS,
                url,
                more,
            )
        )
        forms[code] = {name.replace("New York", "N.Y.", 1)}
    for key, name, short, more in table(TEXAS):
        code, page = f"us-tx-{key}", key.upper()
        codes.append(
            (
                code,
                f"Texas {name} Code",
                f"Tex. {short} Code Ann. § {{section}}",
                TEX,
                f"https://statutes.capitol.texas.gov/Docs/{page}/htm/{page}.{{1}}.htm#{{section}}",
                more,
            )
        )
        forms[code] = {
            f"Tex. {short} Code",
            f"Tex. {name} Code",
            f"Vernon's Texas {name} Code Annotated",
            f"V.T.C.A., {name} Code",
            f"Tex. {name} Code Ann.",
            f"{name} Code of Texas",
        }
    return codes, forms


def constitutions() -> tuple[list[tuple[str, str, str, str, str, str]], dict[str, set[str]]]:
    """One code for each constitution."""
    codes: list[tuple[str, str, str, str, str, str]] = []
    forms: dict[str, set[str]] = {}
    for state, (name, short) in STATES.items():
        if state in NO_CONSTITUTION:
            continue
        code = f"us-{state}-const"
        codes.append(
            (
                code,
                f"Constitution of {name}",
                f"{short} Const. art. {{title}}, § {{section}}",
                CONST,
                CONSTITUTION_URL.get(state, ""),
                "",
            )
        )
        forms[code] = {
            f"{short} Const.",
            f"{name} Constitution",
            f"{name} State Constitution",
            f"{name} Const.",
            f"Constitution of the State of {name}",
        }
    forms["us-la-const"] |= {
        "La. Const. Ann.",
        "La. Const. Ann. art.",
        "West's Louisiana Constitution Annotated",
    }
    forms["us-md-const"] |= {"Md. Code Ann., Const."}
    for state in ("ky", "ma", "pa", "va"):
        name = STATES[state][0]
        forms[f"us-{state}-const"] = {
            f.replace("the State of", "the Commonwealth of") for f in forms[f"us-{state}-const"]
        }
        forms[f"us-{state}-const"].add(f"Constitution of {name}")
    for state in ("pr", "mp", "as"):
        forms[f"us-{state}-const"] = {f for f in forms[f"us-{state}-const"] if "State" not in f}
    return codes, forms


def jurisdiction(code: str) -> str:
    """``us-tx-bc`` -> ``us-tx``; ``us-ucc`` -> ``us``."""
    return "us" if code == "us-ucc" else code[:5]


def build() -> tuple[list[tuple[str, ...]], list[tuple[str, ...]], list[tuple[str, ...]]]:
    """Return the rows of the codes, forms and acts tables."""
    subject, subject_forms = subject_codes()
    basic, basic_forms = constitutions()
    extra = subject_forms | basic_forms
    codes: list[tuple[str, ...]] = []
    forms: set[tuple[str, ...]] = set()
    for code, name, cite, regex, url, more in CODES + subject + basic:
        codes.append((jurisdiction(code), code, name, cite, regex, url))
        first = lead(cite)
        plain = re.sub(r" (?:tit|ch|art|r)\.$", "", first)
        written = (
            {re.sub(r" \([^)]*\)$", "", name), first, plain}
            | extra.get(code, set())
            | set(filter(None, more.split(";")))
        )
        for form in written:
            forms |= {(one, jurisdiction(code), code) for one in spellings(form)}
    acts: list[tuple[str, ...]] = []
    for code, start, end, transform, names in table(ACTS):
        for name in names.split(";"):
            acts.append((name, jurisdiction(code), code, start, end, transform))
            forms.add((name, jurisdiction(code), code))
    return sorted(codes), sorted(forms), sorted(acts)


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent.parent / "data"
    )
    options = parser.parse_args()
    for name, rows in zip(("state_codes", "state_code_forms", "state_acts"), build()):  # noqa: B905
        path = options.data / f"{name}.tsv"
        path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
        print(f"{path.name}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
