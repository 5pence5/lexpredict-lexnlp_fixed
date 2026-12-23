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
      a code without a verified official page has an empty template. Reasons for
      an empty one: the site refuses scripts (California, New Mexico, Wisconsin,
      New Hampshire, Hawaii, Texas and Arizona regulations), is run by a
      publisher (Arkansas, Georgia, Mississippi and Tennessee statutes), or the
      address needs a chapter, article or number that the citation does not have
      (Connecticut, Idaho, Indiana, Kansas, Kentucky, Louisiana, Vermont).
      The New York Senate pages opened when their templates were added, but now
      refuse scripts.
    * Official texts read for the sections of the acts, besides those sites:
      https://downloads.leginfo.legislature.ca.gov/ (California, whole codes),
      https://pub.njleg.state.nj.us/statutes/ (New Jersey, whole text),
      https://iga.in.gov/ic/2025/ (Indiana), https://www.oklegislature.gov/
      (Oklahoma), https://wyoleg.gov/ (Wyoming), Colorado title PDFs (2024
      edition), https://mca.legmt.gov/ (Montana),
      https://data.capitol.hawaii.gov/ (Hawaii, section numbers only),
      https://legis.la.gov/ (Louisiana), https://gc.nh.gov/ (New Hampshire),
      https://www.cga.ct.gov/ (Connecticut),
      https://www.legis.state.pa.us/ (Pennsylvania, consolidated statutes), and
      the Delaware, Idaho, Kansas, Kentucky and Vermont legislature sites.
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
        "https://alison.legislature.state.al.us/code-of-alabama?section={section}",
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
        r"\d{1,3}[A-Za-z]{0,2}(?:-\d{1,5}[A-Za-z]{0,3}(?:\.\d{1,4})?){1,3}",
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
        r"\d{1,2}[a-z]?-(?:\d{1,2}(?:[a-z]-?|-))?\d{1,5}(?:,\d{3})?[a-z]{0,2}",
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
        r"\d{1,2}[A-Z]?:\d{1,3}[A-Z]{0,2}-\d{1,4}(?:\.\d{1,3})?(?:[a-z]{0,2}|[a-z]\d{1,2}(?:\.\d{1,2})?)",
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
        r"\d{1,2}(?:\.\d{1,2})?[A-Z]?-\d{1,5}(?:\.\d{1,3}){0,3}(?::\d{1,3})?",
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
        r"\d{1,5}[A-Za-z]{0,2}(?:-\d{3}|\.\d{2})?",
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
    # -- replaced codes that opinions still cite, and city codes -----------
    (
        "us-il-rs",
        "Illinois Revised Statutes (replaced 1993)",
        "Ill. Rev. Stat. ch. {title}, ¶ {section}",
        PLAIN,
        "",
        "Ill. Rev. Stat.;Illinois Revised Statutes;Smith-Hurd Illinois Annotated Statutes;Ill. Ann. Stat.;Ill. Ann. Stat. ch.",
    ),
    (
        "us-mi-msa",
        "Michigan Statutes Annotated",
        "Mich. Stat. Ann. § {section}",
        r"\d{1,2}[A-Z]?[-.]\d{1,5}[a-z]?(?:\(\d{1,4}[A-Za-z]?\))?",
        "",
        "Michigan Statutes Annotated;M.S.A.",
    ),
    (
        "us-oh-gc",
        "Ohio General Code (replaced 1953)",
        "Ohio Gen. Code § {section}",
        r"\d{1,5}(?:-\d{1,3})?[a-z]?",
        "",
        "Ohio General Code;Ohio G.C.;Ohio Gen. Code Ann.;Page's Ohio General Code Annotated",
    ),
    (
        "us-ga-1933",
        "Code of Georgia of 1933 (replaced 1983)",
        "Ga. Code Ann. 1933 § {section}",
        r"\d{1,3}[A-Z]?-\d{1,4}(?:\.\d{1,2})?[a-z]?",
        "",
        "Ga. Code Ann.;Ga. Code;Ga. Code 1933;Georgia Code of 1933;Georgia Code Annotated;Code of Georgia of 1933",
    ),
    (
        "us-mt-rcm",
        "Revised Codes of Montana 1947 (replaced 1979)",
        "Mont. Rev. Codes Ann. § {section}",
        r"\d{1,3}[A-Z]?-\d{1,5}(?:\.\d{1,3})?",
        "",
        "R.C.M. 1947;R.C.M., 1947;R.C.M.;Revised Codes of Montana;Revised Codes of Montana, 1947;Mont. Rev. Codes",
    ),
    (
        "us-al-1940",
        "Code of Alabama 1940 (replaced 1977)",
        "Ala. Code 1940 tit. {title}, § {section}",
        r"\d{1,4}[a-z]?(?:-\d{1,2})?",
        "",
        "Code of Alabama 1940;Code of Alabama, 1940;Code of Ala. 1940;Ala. Code 1940",
    ),
    (
        "us-nm-1953",
        "New Mexico Statutes 1953 (replaced 1978)",
        "N.M.S.A. 1953 § {section}",
        DASH23,
        "",
        "NMSA 1953;New Mexico Statutes Annotated 1953;N.M. Stat. Ann. 1953",
    ),
    (
        "us-sc-1962",
        "Code of Laws of South Carolina 1962 (replaced 1977)",
        "S.C. Code 1962 § {section}",
        r"\d{1,2}-\d{1,5}(?:\.\d{1,3})?",
        "",
        "S.C. Code Ann. 1962;1962 Code of Laws of South Carolina;Code of Laws of South Carolina, 1962",
    ),
    (
        "us-wa-rrs",
        "Remington's Revised Statutes (Washington)",
        "Rem. Rev. Stat. § {section}",
        r"\d{1,5}(?:-\d{1,4})?[a-z]?",
        "",
        "Rem. Supp.;Remington's Revised Statutes;Remington's Revised Statutes of Washington;Rem. Rev. Stat. (Sup.)",
    ),
    (
        "us-co-1963",
        "Colorado Revised Statutes 1963 (replaced 1973)",
        "C.R.S. 1963 § {section}",
        DASH23,
        "",
        "Colorado Revised Statutes 1963;Colo. Rev. Stat. 1963;1963 C.R.S.;C.R.S. '63",
    ),
    (
        "us-pr-cc",
        "Puerto Rico Civil Code",
        "P.R. Civ. Code art. {section}",
        r"\d{1,4}(?:[-.]\d{1,3})?[A-Z]?",
        "",
        "P.R. Civ. Code;Puerto Rico Civil Code;Civil Code of Puerto Rico;Código Civil de Puerto Rico",
    ),
    (
        "us-gu-civ",
        "Guam Civil Code (replaced by the Guam Code)",
        "Guam Civ. Code § {section}",
        PLAIN,
        "",
        "Guam Civil Code;Civil Code of Guam",
    ),
    (
        "us-gu-ccp",
        "Guam Code of Civil Procedure (replaced by the Guam Code)",
        "Guam Civ. Proc. Code § {section}",
        PLAIN,
        "",
        "Guam Code of Civil Procedure;Code of Civil Procedure of Guam;Guam Code Civ. Proc.",
    ),
    (
        "us-gu-gov",
        "Guam Government Code (replaced by the Guam Code)",
        "Guam Gov't Code § {section}",
        PLAIN,
        "",
        "Guam Government Code;Government Code of Guam",
    ),
    (
        "us-ny-nycadc",
        "New York City Administrative Code",
        "N.Y.C. Admin. Code § {section}",
        NYS,
        "",
        "NYC Admin. Code;N.Y.C. Administrative Code;NYC Administrative Code;N.Y. City Admin. Code;Administrative Code of the City of New York",
    ),
    (
        "us-ny-nycch",
        "New York City Charter",
        "N.Y.C. Charter § {section}",
        NYS,
        "",
        "NYC Charter;N.Y. City Charter;Charter of the City of New York",
    ),
    (
        "us-ny-rcny",
        "Rules of the City of New York",
        "{title} R.C.N.Y. § {section}",
        NYS,
        "",
        "RCNY;Rules of City of N.Y.;Rules of City of New York;R.C.N.Y. tit.",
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
        "https://rules.sos.ga.gov/gac/{section}",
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
        "https://regs.maryland.gov/us/md/exec/comar/{section}",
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
        "https://apps.sos.wv.gov/adlaw/csr/rule.aspx?rule={1}-{2}",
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

#: Further written forms: code_id | forms split at ";". Older names are listed
#: only where the section numbers did not change.
MORE_FORMS = """
us-al-code|AL Code;Code of Ala. 1975;Alabama Code 1975;Alabama Code Annotated;Ala. Code Ann.
us-ar-admin|Ark. Code of Rules
us-ar-code|AR Code;Ark. Code of 1987 Ann.;Ark. Code Annotated
us-az-admin|AZ Admin. Code
us-az-rs|AZ Rev. Stat.
us-ca-com|Cal. Unif. Com. Code;Cal. U. Com. Code;California Uniform Commercial Code;Cal. UCC;Cal. U.C.C.
us-co-rs|CO Rev. Stat.;Colo. Revised Statutes
us-ct-gs|CT Gen. Stat.;General Statutes;General Statutes of the State of Connecticut
us-de-code|DE Code;Delaware Code tit.;Delaware Code Ann.;Delaware Code Ann. tit.;Delaware Code Title
us-fl-admin|Fla. Admin. Code r.;Fla. Admin. Code R;FL Admin. Code
us-fl-stat|FL Stat.;FL Statutes;Florida Stat.
us-ga-code|GA Code;Official Code of Ga. Ann.;Off. Code Ga. Ann.;Georgia Official Code Annotated
us-hi-rs|Hawaii Rev. Stat.;Hawai'i Rev. Stat.
us-ia-code|IA Code
us-id-code|ID Code;Idaho Code 1947;Idaho Code, 1947
us-ks-sa|KS Stat.;G.S. 1949;Kansas Stat. Ann.
us-ky-krs|KY Rev. Stat.;Kentucky Rev. Stat.
us-la-cc|LA Civil Code;Louisiana Civil Code of 1870;Civil Code of Louisiana
us-la-rs|R.S.;LSA-RS;LA R.S.;LA Rev. Stat.;Louisiana Rev. Stat.;Louisiana R.S.
us-ma-admin|Mass. Regs. Code
us-ma-const|Mass. Const. Decl. of Rights;Massachusetts Declaration of Rights;Mass. Const. art.
us-ma-gl|MA Gen. Laws;MA Gen. Laws ch.;Mass. G.L.;Mass. G. L. c.;Mass. General Laws;Mass. General Laws c.;Mass. General Laws ch.;Massachusetts General Laws c.;Massachusetts General Laws ch.;MGL c.;MGL ch.;MGLA;G.L.c.
us-md-admin|Code of Md. Regs.
us-mi-mcl|MI Comp. Laws;Mich. Compiled Laws;Compiled Laws of Michigan;Comp. Laws 1948;Comp. Laws 1970;C.L. 1948;C.L. 1970
us-mn-stat|M.S.;MN Stat.;MN Statutes;Minnesota Stat.
us-mo-rs|MO Rev. Stat.;Missouri Rev. Stat.;Mo. R.S.;V.A.M.S;VAMS
us-ms-code|MS Code;Miss. Code of 1972;Miss. Code 1972
us-mt-code|MT Code;Montana Code Ann.
us-nc-gs|NC Gen. Stat.;NC General Statutes;General Statutes;N.C. General Statutes;N.C. G.S.
us-nd-cc|ND Century Code;ND Cent. Code
us-ne-stat|NE Rev. Stat.;R.R.S. 1943;Reissue Revised Statutes of Nebraska;Reissue Revised Statutes of Nebraska, 1943
us-nh-const|N.H. Const. art.
us-nh-rsa|NH Rev. Stat.;NH RSA;NHRSA;N.H. RSA ch.;N.H. R.S.A.
us-nj-stat|NJ Stat.;NJ Stat. Ann.;NJ Rev. Stat.;NJ Statutes;R.S.
us-nm-stat|NM Stat.;NM Stat. Ann.;NMSA, 1978;N.M.S.A., 1978
us-nv-rs|NV Rev. Stat.;Nevada Rev. Stat.
us-ny-nycrr|NY Comp. Codes R. & Regs.;N.Y. Comp. Codes R. & Regs.;NY CRR
us-oh-rc|Ohio Rev.Code;Ohio Rev. Code. Ann.
us-ok-stat|Okla. Statutes;Okla. Stat. title;Oklahoma Stat. tit.
us-or-ors|Oregon Rev. Stat.
us-pa-cs|PA C.S.;Pa. CS;Pa. Consol. Stat.;Pa. Consol. Stat. Ann.;Pa. Cons. Stat. tit.
us-pa-ps|P. S.;Pa. P.S.;PA Stat.;Pa. Stat. Ann. tit.;Pa. Stat. tit.
us-pr-lpra|Leyes de P.R. Anotadas;P.R. Laws tit.
us-ri-gl|RI Gen. Laws;Rhode Island Gen. Laws;R.I. General Laws;G.L. 1956
us-sc-code|SC Code;SC Code Ann.;Code of Laws of South Carolina, 1976;Code of Laws of South Carolina 1976;S.C. Code of Laws
us-sd-cl|SD Codified Laws;SDCL 1967
us-tn-code|TN Code;TN Code Ann.;Tennessee Code Ann.
us-tx-admin|Tex. Admin. Code;TX Admin. Code
us-ut-code|UT Code;Utah Code Annotated 1953;U.C.A. 1953;Utah Code Ann. 1953
us-va-code|VA Code;VA Code Ann.;Code of Va.;Code of Virginia, 1950
us-vt-const|Vt. Const. art.
us-vt-stat|VT Stat.;VT Stat. Ann.;Vermont Stat. Ann. tit.;Vermont Statutes Annotated Title;Vt. Stat. tit.
us-wa-rcw|WA Rev. Code;Rev. Code Wash.;Rev. Code of Wash.;Rev. Code Wash. Ann.
us-wi-admin|Wis. Admin. Code ch.
us-wi-stat|WI Stat.;WI Statutes;Wis. Statutes
us-wv-code|WV Code Ann.;Code of West Virginia
us-wy-stat|WY Stat.;WY Stat. Ann.;W.S. 1977;Wyo. Stat. 1977;Wyo. Statutes
"""

#: Verified constitution pages.
CONSTITUTION_URL = {
    "az": "https://www.azleg.gov/const/{title}/{section}.htm",
    "fl": "https://www.flsenate.gov/Laws/Constitution#A{title}S{section:02}",
    "md": "https://mgaleg.maryland.gov/mgawebsite/Laws/StatuteText?article=c{title}&section={section}",
    "mn": "https://www.revisor.mn.gov/constitution/#article_{title}",
    "nc": "https://www.ncleg.gov/Laws/Constitution/Article{title}",
    "nd": "https://ndlegis.gov/constit/a{title:02}.pdf",
    "nv": "https://www.leg.state.nv.us/const/nvconst.html#Art{title}Sec{section}",
    "oh": "https://codes.ohio.gov/ohio-constitution/section-{title}.{section}",
    "pa": "https://www.legis.state.pa.us/WU01/LI/LI/CT/HTM/00/00.{title:03}.{section:03}.000..HTM",
    "sd": "https://sdlegislature.gov/api/Statutes/Constitution/{title}-{section}",
    "tx": "https://statutes.capitol.texas.gov/Docs/CN/htm/CN.{title}.htm",
    "va": "https://law.lis.virginia.gov/constitution/article{title}/section{section}/",
}
#: Constitutions that are not cited by article and section.
CONSTITUTION_CITE = {
    "ma": "Const. pt. {title}, art. {section}",
    "nh": "Const. pt. {title}, art. {section}",
    "vt": "Const. ch. {title}, § {section}",
}
#: Places without a constitution of their own.
NO_CONSTITUTION = {"dc", "gu", "vi"}

#: code_id | first | last | transform | names split at ";". Where a last section is
#: given, both sections were read in the official text (see the sources above),
#: except for a few older rows of Georgia and Illinois, whose sites refuse
#: scripts. An empty last section means that it was not checked; in Arkansas,
#: Georgia, Illinois, Mississippi, New Mexico, New York, Tennessee and Wisconsin
#: and for the unconsolidated acts of Pennsylvania the first section was not
#: opened either.
ACTS = """
us-ak-stat|09.43.300|09.43.595|{n}|Alaska Revised Uniform Arbitration Act
us-ak-stat|09.80.010|09.80.195|{n}|Alaska Uniform Electronic Transactions Act
us-ak-stat|10.06.005|10.06.995|{n}|Alaska Corporations Code
us-ak-stat|10.50.010|10.50.995|{n}|Alaska Revised Limited Liability Company Act
us-ak-stat|23.10.050|23.10.150|{n}|Alaska Wage and Hour Act
us-ak-stat|32.06.201|32.06.997|{n}|Alaska Uniform Partnership Act
us-ak-stat|32.11.010|32.11.990|{n}|Alaska Revised Limited Partnership Act
us-ak-stat|45.48.010|45.48.995|{n}|Alaska Personal Information Protection Act
us-ak-stat|45.50.471|45.50.561|{n}|Alaska Unfair Trade Practices and Consumer Protection Act
us-ak-stat|45.50.910|45.50.945|{n}|Alaska Uniform Trade Secrets Act
us-ak-stat|45.56.100|45.56.995|{n}|Alaska Securities Act
us-al-code|10A-1-1.01||{n}|Alabama Business and Nonprofit Entities Code;Alabama Business and Nonprofit Entity Code
us-al-code|10A-2A-1.01||{n}|Alabama Business Corporation Law
us-al-code|10A-5A-1.01||{n}|Alabama Limited Liability Company Law
us-al-code|10A-9A-1.01||{n}|Alabama Limited Partnership Law
us-al-code|19-3B-101||{n}|Alabama Uniform Trust Code
us-al-code|35-8A-101||{n}|Alabama Uniform Condominium Act
us-al-code|35-9A-101||{n}|Alabama Uniform Residential Landlord and Tenant Act
us-al-code|8-1-190|8-1-197|{n}|Alabama Restrictive Covenants Act
us-al-code|8-19-1|8-19-15|{n}|Alabama Deceptive Trade Practices Act;ADTPA
us-al-code|8-1A-1|8-1A-20|{n}|Alabama Uniform Electronic Transactions Act
us-al-code|8-27-1|8-27-6|{n}|Alabama Trade Secrets Act
us-al-code|8-38-1|8-38-12|{n}|Alabama Data Breach Notification Act of 2018;Alabama Data Breach Notification Act
us-al-code|8-6-1||{n}|Alabama Securities Act
us-al-code|8-9A-1|8-9A-12|{n}|Alabama Uniform Fraudulent Transfer Act
us-al-code|8-9B-1||{n}|Alabama Uniform Voidable Transactions Act
us-ar-code|16-108-201||{n}|Arkansas Uniform Arbitration Act
us-ar-code|16-123-101||{n}|Arkansas Civil Rights Act of 1993;Arkansas Civil Rights Act
us-ar-code|25-32-101||{n}|Arkansas Uniform Electronic Transactions Act
us-ar-code|4-110-101||{n}|Arkansas Personal Information Protection Act
us-ar-code|4-27-101||{n}|Arkansas Business Corporation Act of 1987;Arkansas Business Corporation Act
us-ar-code|4-38-101||{n}|Arkansas Uniform Limited Liability Company Act
us-ar-code|4-72-201||{n}|Arkansas Franchise Practices Act
us-ar-code|4-75-601||{n}|Arkansas Trade Secrets Act
us-ar-code|4-88-101||{n}|Arkansas Deceptive Trade Practices Act
us-az-rs|12-3001|12-3029|{n}|Arizona Revised Uniform Arbitration Act
us-az-rs|29-1001|29-1111|{n}|Arizona Revised Uniform Partnership Act
us-az-rs|29-301|29-373|{n}|Arizona Uniform Limited Partnership Act
us-az-rs|29-3101|29-3912|{n}|Arizona Limited Liability Company Act
us-az-rs|33-1201|33-1270|{n}|Arizona Condominium Act
us-az-rs|33-1301|33-1381|{n}|Arizona Residential Landlord and Tenant Act
us-az-rs|41-1401|41-1495.04|{n}|Arizona Civil Rights Act
us-az-rs|44-1001|44-1010|{n}|Arizona Uniform Fraudulent Transfer Act
us-az-rs|44-1401|44-1416|{n}|Arizona Uniform State Antitrust Act
us-az-rs|44-1521|44-1534|{n}|Arizona Consumer Fraud Act
us-az-rs|44-1801|44-2126|{n}|Arizona Securities Act
us-az-rs|44-401|44-407|{n}|Arizona Uniform Trade Secrets Act
us-az-rs|44-7001|44-7052|{n}|Arizona Electronic Transactions Act
us-ca-bpc|16700|16770|{n}|Cartwright Act;California Cartwright Act
us-ca-bpc|17000|17101|{n}|California Unfair Practices Act
us-ca-bpc|17200|17210|{n}|California Unfair Competition Law;California UCL
us-ca-bpc|17500|17606|{n}|California False Advertising Law
us-ca-bpc|17600|17606|{n}|California Automatic Renewal Law
us-ca-bpc|20000|20043|{n}|California Franchise Relations Act
us-ca-bpc|22575|22579|{n}|California Online Privacy Protection Act;California Online Privacy Protection Act of 2003;CalOPPA
us-ca-ccp|1280|1294.4|{n}|California Arbitration Act
us-ca-ccp|1297.11|1297.432|{n}|California International Arbitration and Conciliation Act
us-ca-civ|1633.1|1633.17|{n}|California Uniform Electronic Transactions Act
us-ca-civ|1747|1748.95|{n}|Song-Beverly Credit Card Act of 1971;Song-Beverly Credit Card Act
us-ca-civ|1750|1784|{n}|California Consumers Legal Remedies Act;California Consumer Legal Remedies Act;Consumers Legal Remedies Act;CLRA
us-ca-civ|1785.1||{n}|California Consumer Credit Reporting Agencies Act;Consumer Credit Reporting Agencies Act;CCRAA
us-ca-civ|1786|1786.60|{n}|California Investigative Consumer Reporting Agencies Act;Investigative Consumer Reporting Agencies Act;ICRAA
us-ca-civ|1788|1788.33|{n}|Rosenthal Fair Debt Collection Practices Act;California Rosenthal Fair Debt Collection Practices Act;RFDCPA
us-ca-civ|1790|1795.8|{n}|Song-Beverly Consumer Warranty Act;Song-Beverly Act
us-ca-civ|1798.100|1798.199.100|{n}|California Consumer Privacy Act;California Consumer Privacy Act of 2018;CCPA;California Privacy Rights Act;California Privacy Rights Act of 2020;CPRA
us-ca-civ|1798.83|1798.83||California Shine the Light Law;Shine the Light Law
us-ca-civ|1812.80|1812.98|{n}|California Health Studio Services Contract Law
us-ca-civ|3426|3426.11|{n}|California Uniform Trade Secrets Act;CUTSA
us-ca-civ|3439|3439.14|{n}|California Uniform Voidable Transactions Act;California Uniform Fraudulent Transfer Act
us-ca-civ|4000|6150|{n}|Davis-Stirling Common Interest Development Act;Davis-Stirling Act
us-ca-civ|51|51||Unruh Civil Rights Act;California Unruh Civil Rights Act
us-ca-civ|56|56.37|{n}|California Confidentiality of Medical Information Act;Confidentiality of Medical Information Act;CMIA
us-ca-civ|80|86|{n}|California Fair Dealership Law
us-ca-corp|100|2319|{n}|California General Corporation Law
us-ca-corp|15900|15912.07|{n}|California Uniform Limited Partnership Act of 2008
us-ca-corp|16100|16962|{n}|California Uniform Partnership Act of 1994
us-ca-corp|17701.01|17713.13|{n}|California Revised Uniform Limited Liability Company Act
us-ca-corp|2500|3503|{n}|Social Purpose Corporations Act;California Social Purpose Corporations Act
us-ca-corp|25000|25707|{n}|California Corporate Securities Law of 1968;Corporate Securities Law of 1968
us-ca-corp|31000|31516|{n}|California Franchise Investment Law
us-ca-corp|5000|10841|{n}|California Nonprofit Corporation Law
us-ca-fin|2000|2176|{n}|California Money Transmission Act
us-ca-fin|22000|22780.1|{n}|California Financing Law
us-ca-gov|12650|12656|{n}|California False Claims Act
us-ca-gov|12900|12996|{n}|California Fair Employment and Housing Act;Fair Employment and Housing Act;FEHA
us-ca-gov|12945.2|12945.2||California Family Rights Act;CFRA
us-ca-gov|54950|54963|{n}|Ralph M. Brown Act;Brown Act
us-ca-gov|7920.000||{n}|California Public Records Act
us-ca-gov|810|996.6|{n}|Government Claims Act;California Government Claims Act;California Tort Claims Act
us-ca-hsc|25249.5|25249.14|{n}|Safe Drinking Water and Toxic Enforcement Act of 1986;Proposition 65
us-ca-lab|1400|1408|{n}|California Worker Adjustment and Retraining Notification Act;California Worker Adjustment and Retraining Act;Cal-WARN Act;Cal-WARN;California WARN Act
us-ca-lab|245|249|{n}|Healthy Workplaces, Healthy Families Act of 2014;California Healthy Workplaces, Healthy Families Act of 2014
us-ca-lab|2698|2699.8|{n}|Labor Code Private Attorneys General Act of 2004;Labor Code Private Attorneys General Act;California Private Attorneys General Act;Private Attorneys General Act;PAGA
us-co-rs|11-51-101|11-51-707|{n}|Colorado Securities Act
us-co-rs|13-20-801|13-20-808|{n}|Colorado Construction Defect Action Reform Act;CDARA
us-co-rs|13-22-201|13-22-230|{n}|Colorado Revised Uniform Arbitration Act
us-co-rs|15-5-101|15-5-1404|{n}|Colorado Uniform Trust Code
us-co-rs|24-34-301||{n}|Colorado Anti-Discrimination Act
us-co-rs|24-71.3-101|24-71.3-121|{n}|Colorado Uniform Electronic Transactions Act
us-co-rs|38-33.3-101|38-33.3-402|{n}|Colorado Common Interest Ownership Act;CCIOA
us-co-rs|38-8-101|38-8-112|{n}|Colorado Uniform Fraudulent Transfer Act;CUFTA
us-co-rs|5-1-101||{n}|Colorado Uniform Consumer Credit Code
us-co-rs|6-1-101|6-1-116|{n}|Colorado Consumer Protection Act
us-co-rs|6-1-1301|6-1-1314|{n}|Colorado Privacy Act
us-co-rs|6-1-1701|6-1-1707|{n}|Colorado Artificial Intelligence Act
us-co-rs|6-4-101|6-4-122|{n}|Colorado State Antitrust Act of 2023;Colorado Antitrust Act
us-co-rs|7-101-101|7-117-105|{n}|Colorado Business Corporation Act
us-co-rs|7-121-101|7-137-301|{n}|Colorado Revised Nonprofit Corporation Act
us-co-rs|7-62-101|7-62-1201|{n}|Colorado Uniform Limited Partnership Act of 1981
us-co-rs|7-64-101||{n}|Colorado Uniform Partnership Act
us-co-rs|7-74-101|7-74-110|{n}|Colorado Uniform Trade Secrets Act
us-co-rs|7-80-101|7-80-1101|{n}|Colorado Limited Liability Company Act
us-co-rs|8-13.3-401|8-13.3-418|{n}|Colorado Healthy Families and Workplaces Act
us-co-rs|8-13.3-501|8-13.3-524|{n}|Colorado Paid Family and Medical Leave Insurance Act
us-co-rs|8-4-101|8-4-127|{n}|Colorado Wage Act;Colorado Wage Claim Act
us-co-rs|8-5-101|8-5-203|{n}|Colorado Equal Pay for Equal Work Act
us-ct-gs|33-1000|33-1290|{n}|Connecticut Revised Nonstock Corporation Act
us-ct-gs|33-600|33-998|{n}|Connecticut Business Corporation Act
us-ct-gs|34-243|34-290|{n}|Connecticut Uniform Limited Liability Company Act
us-ct-gs|34-300|34-434|{n}|Connecticut Uniform Partnership Act
us-ct-gs|34-500|34-547|{n}|Connecticut Statutory Trust Act
us-ct-gs|34-9|34-38u|{n}|Connecticut Uniform Limited Partnership Act
us-ct-gs|35-24|35-46a|{n}|Connecticut Antitrust Act
us-ct-gs|35-50|35-58|{n}|Connecticut Uniform Trade Secrets Act
us-ct-gs|36b-2|36b-34|{n}|Connecticut Uniform Securities Act
us-ct-gs|42-110a|42-110q|{n}|Connecticut Unfair Trade Practices Act;CUTPA
us-ct-gs|42-133e|42-133h|{n}|Connecticut Franchise Act
us-ct-gs|42-515||{n}|Connecticut Data Privacy Act;CTDPA
us-ct-gs|46a-51|46a-104|{n}|Connecticut Fair Employment Practices Act
us-ct-gs|47-200|47-295|{n}|Connecticut Common Interest Ownership Act
us-ct-gs|52-407aa|52-407eee|{n}|Connecticut Revised Uniform Arbitration Act
us-ct-gs|52-552a|52-552k|{n}|Connecticut Uniform Fraudulent Transfer Act
us-dc-code|16-4401|16-4432|{n}|District of Columbia Revised Uniform Arbitration Act
us-dc-code|2-1401.01|2-1404.04|{n}|District of Columbia Human Rights Act;D.C. Human Rights Act;DCHRA
us-dc-code|28-3851|28-3853|{n}|District of Columbia Consumer Security Breach Notification Act;D.C. Consumer Security Breach Notification Act
us-dc-code|28-3901|28-3913|{n}|District of Columbia Consumer Protection Procedures Act;D.C. Consumer Protection Procedures Act
us-dc-code|28-4501|28-4518|{n}|District of Columbia Antitrust Act
us-dc-code|28-4901|28-4918|{n}|District of Columbia Uniform Electronic Transactions Act
us-dc-code|29-301.01|29-314.02|{n}|District of Columbia Business Corporation Act
us-dc-code|29-401.01|29-414.04|{n}|District of Columbia Nonprofit Corporation Act
us-dc-code|29-801.01|29-810.01|{n}|District of Columbia Uniform Limited Liability Company Act
us-dc-code|32-1001|32-1015|{n}|District of Columbia Minimum Wage Act
us-dc-code|32-1301|32-1312|{n}|District of Columbia Wage Payment and Collection Law;D.C. Wage Payment and Collection Law
us-dc-code|32-1331.01|32-1331.15|{n}|District of Columbia Workplace Fraud Act
us-dc-code|32-501|32-517|{n}|District of Columbia Family and Medical Leave Act
us-dc-code|32-581.01|32-581.05|{n}|District of Columbia Ban on Non-Compete Agreements Amendment Act
us-dc-code|36-401|36-410|{n}|District of Columbia Uniform Trade Secrets Act;D.C. Uniform Trade Secrets Act
us-de-code|10/5701|10/5725|10/{n}|Delaware Uniform Arbitration Act;DUAA
us-de-code|10/5801|10/5812|10/{n}|Delaware Rapid Arbitration Act;DRAA
us-de-code|12/3570|12/3576|12/{n}|Delaware Qualified Dispositions in Trust Act
us-de-code|12/3801|12/3888|12/{n}|Delaware Statutory Trust Act;DSTA
us-de-code|19/1101|19/1115|19/{n}|Delaware Wage Payment and Collection Act
us-de-code|19/1701|19/1708|19/{n}|Delaware Whistleblowers' Protection Act
us-de-code|19/1901|19/1911|19/{n}|Delaware Worker Adjustment and Retraining Notification Act;Delaware WARN Act
us-de-code|19/3701|19/3727|19/{n}|Healthy Delaware Families Act
us-de-code|19/710|19/719A|19/{n}|Delaware Discrimination in Employment Act
us-de-code|19/901|19/914|19/{n}|Delaware Minimum Wage Act
us-de-code|25/5101||25/{n}|Delaware Residential Landlord-Tenant Code
us-de-code|25/81-101||25/{n}|Delaware Uniform Common Interest Ownership Act;DUCIOA
us-de-code|6/1201C|6/1206C|6/{n}|Delaware Online Privacy and Protection Act;DOPPA
us-de-code|6/12A-101|6/12A-117|6/{n}|Delaware Uniform Electronic Transactions Act;Delaware UETA
us-de-code|6/12B-101|6/12B-104|6/{n}|Delaware Computer Security Breaches Law
us-de-code|6/12D-101|6/12D-111|6/{n}|Delaware Personal Data Privacy Act
us-de-code|6/1301|6/1312|6/{n}|Delaware Uniform Fraudulent Transfer Act;DUFTA
us-de-code|6/15-101|6/15-1210|6/{n}|Delaware Revised Uniform Partnership Act;DRUPA
us-de-code|6/17-101|6/17-1208|6/{n}|Delaware Revised Uniform Limited Partnership Act;DRULPA;Delaware Limited Partnership Act
us-de-code|6/18-101|6/18-1208|6/{n}|Delaware Limited Liability Company Act;DLLCA;Delaware LLC Act
us-de-code|6/2001|6/2009|6/{n}|Delaware Uniform Trade Secrets Act;DUTSA
us-de-code|6/2101|6/2114|6/{n}|Delaware Antitrust Act
us-de-code|6/2511|6/2528|6/{n}|Delaware Consumer Fraud Act
us-de-code|6/2531|6/2536|6/{n}|Delaware Uniform Deceptive Trade Practices Act;Delaware Deceptive Trade Practices Act
us-de-code|6/2551|6/2557|6/{n}|Delaware Franchise Security Law
us-de-code|6/2701A|6/2703A|6/{n}|Delaware Asset-Backed Securities Facilitation Act;Asset-Backed Securities Facilitation Act
us-de-code|6/73-101||6/{n}|Delaware Securities Act
us-de-code|6/7701|6/7721|6/{n}|Delaware Voluntary Alternative Dispute Resolution Act
us-de-code|8/101|8/398|8/{n}|Delaware General Corporation Law;General Corporation Law of the State of Delaware;General Corporation Law of Delaware;Delaware Corporation Law;DGCL;D.G.C.L.
us-fl-stat|501.201|501.213|{n}|Florida Deceptive and Unfair Trade Practices Act;FDUTPA
us-fl-stat|501.701|501.722|{n}|Florida Digital Bill of Rights
us-fl-stat|605.0101|605.1108|{n}|Florida Revised Limited Liability Company Act
us-fl-stat|607.0101||{n}|Florida Business Corporation Act;FBCA
us-fl-stat|620.1101|620.2205|{n}|Florida Revised Uniform Limited Partnership Act;Florida Revised Uniform Limited Partnership Act of 2005
us-fl-stat|620.81001|620.9902|{n}|Florida Revised Uniform Partnership Act;Revised Uniform Partnership Act of 1995
us-fl-stat|682.01|682.25|{n}|Revised Florida Arbitration Code;Florida Arbitration Code
us-fl-stat|688.001|688.009|{n}|Florida Uniform Trade Secrets Act;FUTSA
us-fl-stat|726.101|726.201|{n}|Florida Uniform Fraudulent Transfer Act;FUFTA
us-ga-code|10-1-390||{n}|Georgia Fair Business Practices Act of 1975;Georgia Fair Business Practices Act
us-ga-code|10-1-760|10-1-767|{n}|Georgia Trade Secrets Act;Georgia Trade Secrets Act of 1990
us-ga-code|10-1-910||{n}|Georgia Personal Identity Protection Act
us-ga-code|10-12-1||{n}|Georgia Uniform Electronic Transactions Act
us-ga-code|10-5-1||{n}|Georgia Uniform Securities Act of 2008
us-ga-code|13-8-50||{n}|Georgia Restrictive Covenants Act
us-ga-code|14-11-100||{n}|Georgia Limited Liability Company Act
us-ga-code|14-2-101||{n}|Georgia Business Corporation Code
us-ga-code|14-3-101||{n}|Georgia Nonprofit Corporation Code
us-ga-code|14-9-100||{n}|Georgia Revised Uniform Limited Partnership Act
us-ga-code|18-2-70||{n}|Georgia Uniform Voidable Transactions Act
us-ga-code|44-3-70||{n}|Georgia Condominium Act
us-ga-code|9-9-1||{n}|Georgia Arbitration Code
us-hi-rs|378-61|378-70|{n}|Hawaii Whistleblowers' Protection Act
us-hi-rs|387-1|387-18|{n}|Hawaii Wage and Hour Law
us-hi-rs|394B-1|394B-13|{n}|Hawaii Dislocated Workers Act
us-hi-rs|414-1|414-484|{n}|Hawaii Business Corporation Act
us-hi-rs|414D-1|414D-324|{n}|Hawaii Nonprofit Corporations Act
us-hi-rs|425-101|425-206|{n}|Hawaii Uniform Partnership Act
us-hi-rs|425E-101|425E-1206|{n}|Hawaii Uniform Limited Partnership Act
us-hi-rs|428-101|428-1302|{n}|Hawaii Uniform Limited Liability Company Act
us-hi-rs|480-1|480-31|{n}|Hawaii Antitrust Act
us-hi-rs|481A-1|481A-5|{n}|Hawaii Uniform Deceptive Trade Practice Act
us-hi-rs|482B-1|482B-9|{n}|Hawaii Uniform Trade Secrets Act
us-hi-rs|482E-1|482E-12|{n}|Hawaii Franchise Investment Law
us-hi-rs|485A-101|485A-809|{n}|Hawaii Uniform Securities Act
us-hi-rs|487N-1|487N-7|{n}|Hawaii Security Breach of Personal Information Law
us-hi-rs|489E-1|489E-19|{n}|Hawaii Uniform Electronic Transactions Act
us-hi-rs|514B-1|514B-191|{n}|Hawaii Condominium Property Act
us-hi-rs|521-1|521-85|{n}|Hawaii Residential Landlord-Tenant Code
us-hi-rs|651C-1|651C-10|{n}|Hawaii Uniform Fraudulent Transfer Act
us-hi-rs|658A-1|658A-29|{n}|Hawaii Uniform Arbitration Act
us-ia-code|216.1|216.22|{n}|Iowa Civil Rights Act of 1965;Iowa Civil Rights Act
us-ia-code|486A.101|486A.1302|{n}|Iowa Uniform Partnership Act
us-ia-code|488.101|488.1207|{n}|Iowa Uniform Limited Partnership Act
us-ia-code|489.101|489.14804|{n}|Iowa Uniform Limited Liability Company Act;Iowa Revised Uniform Limited Liability Company Act
us-ia-code|490.101|490.1804|{n}|Iowa Business Corporation Act
us-ia-code|499B.1|499B.21|{n}|Iowa Horizontal Property Act
us-ia-code|502.101|502.810|{n}|Iowa Uniform Securities Act
us-ia-code|504.101|504.1705|{n}|Revised Iowa Nonprofit Corporation Act
us-ia-code|537.1101|537.8101|{n}|Iowa Consumer Credit Code
us-ia-code|537A.10|537A.10||Iowa Franchise Act
us-ia-code|550.1|550.8|{n}|Iowa Uniform Trade Secrets Act
us-ia-code|553.1|553.19|{n}|Iowa Competition Law
us-ia-code|554D.101|554D.125|{n}|Iowa Uniform Electronic Transactions Act
us-ia-code|562A.1|562A.37|{n}|Iowa Uniform Residential Landlord and Tenant Act;Iowa Uniform Residential Landlord and Tenant Law
us-ia-code|633A.1101|633A.6308|{n}|Iowa Trust Code
us-ia-code|679A.1|679A.20|{n}|Iowa Uniform Arbitration Act
us-ia-code|684.1|684.15|{n}|Iowa Uniform Voidable Transactions Act
us-ia-code|714.16|714.16||Iowa Consumer Fraud Act
us-ia-code|714H.1|714H.8|{n}|Iowa Private Right of Action for Consumer Frauds Act
us-ia-code|715C.1|715C.2|{n}|Iowa Personal Information Security Breach Protection Act
us-ia-code|715D.1|715D.9|{n}|Iowa Consumer Data Protection Act;ICDPA
us-ia-code|84C.1|84C.5|{n}|Iowa Worker Adjustment and Retraining Notification Act;Iowa WARN Act
us-ia-code|91A.1|91A.15|{n}|Iowa Wage Payment Collection Law;Iowa Wage Payment Collection Act
us-ia-code|91D.1|91D.1||Iowa Minimum Wage Law
us-id-code|28-41-101||{n}|Idaho Credit Code
us-id-code|30-14-101|30-14-703|{n}|Idaho Uniform Securities Act
us-id-code|30-23-101|30-23-906|{n}|Idaho Uniform Partnership Act
us-id-code|30-24-101|30-24-906|{n}|Idaho Uniform Limited Partnership Act
us-id-code|30-25-101|30-25-806|{n}|Idaho Uniform Limited Liability Company Act
us-id-code|30-29-101|30-29-1704|{n}|Idaho Business Corporation Act;Idaho General Business Corporation Act
us-id-code|30-30-101|30-30-1204|{n}|Idaho Nonprofit Corporation Act
us-il-ilcs|410/513/1||410/513/{n}|Illinois Genetic Information Privacy Act
us-il-ilcs|710/5/1||710/5/{n}|Illinois Uniform Arbitration Act
us-il-ilcs|735/105/5-1||735/105/{n}|Illinois Choice of Law and Forum Act
us-il-ilcs|740/10/1||740/10/{n}|Illinois Antitrust Act
us-il-ilcs|740/14/1||740/14/{n}|Illinois Biometric Information Privacy Act;Biometric Information Privacy Act;BIPA
us-il-ilcs|740/160/1||740/160/{n}|Illinois Uniform Fraudulent Transfer Act
us-il-ilcs|740/174/1||740/174/{n}|Illinois Whistleblower Act
us-il-ilcs|765/1065/1|765/1065/9|765/1065/{n}|Illinois Trade Secrets Act
us-il-ilcs|765/1075/1||765/1075/{n}|Illinois Right of Publicity Act
us-il-ilcs|765/605/1||765/605/{n}|Illinois Condominium Property Act
us-il-ilcs|775/5/1-101||775/5/{n}|Illinois Human Rights Act;IHRA
us-il-ilcs|805/180/1-1||805/180/{n}|Illinois Limited Liability Company Act
us-il-ilcs|805/206/100||805/206/{n}|Illinois Uniform Partnership Act
us-il-ilcs|805/5/1.01||805/5/{n}|Illinois Business Corporation Act;Illinois Business Corporation Act of 1983;Business Corporation Act of 1983
us-il-ilcs|815/333/1||815/333/{n}|Illinois Uniform Electronic Transactions Act
us-il-ilcs|815/5/1||815/5/{n}|Illinois Securities Law of 1953
us-il-ilcs|815/505/1||815/505/{n}|Illinois Consumer Fraud and Deceptive Business Practices Act;Consumer Fraud and Deceptive Business Practices Act;Illinois Consumer Fraud Act;ICFA
us-il-ilcs|815/510/1||815/510/{n}|Illinois Uniform Deceptive Trade Practices Act
us-il-ilcs|815/530/1||815/530/{n}|Illinois Personal Information Protection Act
us-il-ilcs|815/705/1||815/705/{n}|Illinois Franchise Disclosure Act of 1987;Illinois Franchise Disclosure Act
us-il-ilcs|820/105/1||820/105/{n}|Illinois Minimum Wage Law
us-il-ilcs|820/112/1||820/112/{n}|Illinois Equal Pay Act of 2003
us-il-ilcs|820/115/1||820/115/{n}|Illinois Wage Payment and Collection Act;IWPCA
us-il-ilcs|820/192/1||820/192/{n}|Illinois Paid Leave for All Workers Act;Paid Leave for All Workers Act
us-il-ilcs|820/65/1||820/65/{n}|Illinois Worker Adjustment and Retraining Notification Act;Illinois WARN Act
us-il-ilcs|820/90/1||820/90/{n}|Illinois Freedom to Work Act
us-in-code|22-2-2-1|22-2-2-13|{n}|Indiana Minimum Wage Law of 1965
us-in-code|22-2-5-1|22-2-5-3|{n}|Indiana Wage Payment Statute
us-in-code|22-2-9-0.1|22-2-9-8|{n}|Indiana Wage Claims Statute
us-in-code|22-9-1-1||{n}|Indiana Civil Rights Law
us-in-code|23-1-17-1|23-1-55-3|{n}|Indiana Business Corporation Law
us-in-code|23-16-1-1|23-16-12-7|{n}|Indiana Revised Uniform Limited Partnership Act
us-in-code|23-17-1-1|23-17-32-9|{n}|Indiana Nonprofit Corporation Act of 1991
us-in-code|23-18-1-1|23-18-13-2|{n}|Indiana Business Flexibility Act
us-in-code|23-19-1-0.2|23-19-7-10|{n}|Indiana Uniform Securities Act
us-in-code|23-2-2.5-1|23-2-2.5-51|{n}|Indiana Franchise Act;Indiana Franchise Disclosure Act
us-in-code|23-2-2.7-1|23-2-2.7-7|{n}|Indiana Deceptive Franchise Practices Act
us-in-code|23-4-1-1|23-4-1-59|{n}|Indiana Uniform Partnership Act
us-in-code|24-1-2-1|24-1-2-12|{n}|Indiana Antitrust Act
us-in-code|24-15-1-1|24-15-11-2|{n}|Indiana Consumer Data Protection Act;INCDPA
us-in-code|24-2-3-1|24-2-3-8|{n}|Indiana Uniform Trade Secrets Act
us-in-code|24-4.5-1-101||{n}|Indiana Uniform Consumer Credit Code
us-in-code|24-4.9-1-1|24-4.9-5-1|{n}|Indiana Disclosure of Security Breach Act
us-in-code|24-5-0.5-0.1|24-5-0.5-12|{n}|Indiana Deceptive Consumer Sales Act
us-in-code|26-2-8-101|26-2-8-302|{n}|Indiana Uniform Electronic Transactions Act
us-in-code|30-4-1-1||{n}|Indiana Trust Code
us-in-code|32-18-2-1|32-18-2-23|{n}|Indiana Uniform Voidable Transactions Act;Indiana Uniform Fraudulent Transfer Act
us-in-code|34-57-2-1|34-57-2-22|{n}|Indiana Uniform Arbitration Act
us-ks-sa|16-1601|16-1620|{n}|Kansas Uniform Electronic Transactions Act
us-ks-sa|17-12a101|17-12a703|{n}|Kansas Uniform Securities Act
us-ks-sa|17-6001||{n}|Kansas General Corporation Code
us-ks-sa|17-7662|17-76,155|{n}|Kansas Revised Limited Liability Company Act
us-ks-sa|33-201|33-212|{n}|Kansas Uniform Fraudulent Transfer Act
us-ks-sa|44-1001|44-1044|{n}|Kansas Act Against Discrimination
us-ks-sa|44-313||{n}|Kansas Wage Payment Act
us-ks-sa|5-423|5-453|{n}|Kansas Revised Uniform Arbitration Act
us-ks-sa|50-101||{n}|Kansas Restraint of Trade Act
us-ks-sa|50-623|50-643|{n}|Kansas Consumer Protection Act;KCPA
us-ks-sa|56-1a101|56-1a607|{n}|Kansas Revised Uniform Limited Partnership Act
us-ks-sa|56a-101||{n}|Kansas Uniform Partnership Act
us-ks-sa|58-2540||{n}|Kansas Residential Landlord and Tenant Act
us-ks-sa|60-3320|60-3330|{n}|Kansas Uniform Trade Secrets Act
us-ky-krs|271B.1-010||{n}|Kentucky Business Corporation Act
us-ky-krs|275.001|275.540|{n}|Kentucky Limited Liability Company Act
us-ky-krs|292.310|292.991|{n}|Securities Act of Kentucky
us-ky-krs|344.010|344.990|{n}|Kentucky Civil Rights Act
us-ky-krs|362.1-101||{n}|Kentucky Revised Uniform Partnership Act
us-ky-krs|362.2-102||{n}|Kentucky Uniform Limited Partnership Act
us-ky-krs|365.732|365.732||Kentucky Data Breach Notification Law
us-ky-krs|365.880|365.900|{n}|Kentucky Uniform Trade Secrets Act
us-ky-krs|367.110|367.300|{n}|Kentucky Consumer Protection Act
us-ky-krs|367.3611|367.3629|{n}|Kentucky Consumer Data Protection Act;KCDPA
us-ky-krs|369.101|369.120|{n}|Kentucky Uniform Electronic Transactions Act
us-ky-krs|378A.005|378A.140|{n}|Kentucky Uniform Voidable Transactions Act
us-ky-krs|386A.1-010||{n}|Kentucky Uniform Statutory Trust Act
us-ky-krs|417.045|417.240|{n}|Kentucky Uniform Arbitration Act
us-la-rs|12:1-101||{n}|Louisiana Business Corporation Act
us-la-rs|12:1301|12:1369|{n}|Louisiana Limited Liability Company Law
us-la-rs|12:201|12:269|{n}|Louisiana Nonprofit Corporation Law
us-la-rs|23:301|23:369|{n}|Louisiana Employment Discrimination Law
us-la-rs|51:1401||{n}|Louisiana Unfair Trade Practices and Consumer Protection Law;Louisiana Unfair Trade Practices and Consumer Protection Act;Louisiana Unfair Trade Practices Act;LUTPA
us-la-rs|51:1431|51:1439|{n}|Louisiana Uniform Trade Secrets Act
us-la-rs|51:3071||{n}|Louisiana Database Security Breach Notification Law
us-la-rs|51:701|51:724|{n}|Louisiana Securities Law
us-la-rs|9:1121.101||{n}|Louisiana Condominium Act
us-la-rs|9:1721||{n}|Louisiana Trust Code
us-la-rs|9:2601|9:2621|{n}|Louisiana Uniform Electronic Transactions Act
us-la-rs|9:3510||{n}|Louisiana Consumer Credit Law
us-la-rs|9:4201|9:4217|{n}|Louisiana Binding Arbitration Law
us-la-rs|9:4801||{n}|Louisiana Private Works Act
us-ma-gl|108A/1|108A/49|108A/{n}|Massachusetts Uniform Partnership Act
us-ma-gl|109/1|109/66|109/{n}|Massachusetts Uniform Limited Partnership Act
us-ma-gl|109A/1|109A/12|109A/{n}|Massachusetts Uniform Fraudulent Transfer Act;Massachusetts Uniform Voidable Transactions Act
us-ma-gl|110A/101|110A/417|110A/{n}|Massachusetts Uniform Securities Act
us-ma-gl|110G/1|110G/18|110G/{n}|Massachusetts Uniform Electronic Transactions Act
us-ma-gl|12/5A|12/5O|12/{n}|Massachusetts False Claims Act
us-ma-gl|149/148|149/150|149/{n}|Massachusetts Wage Act;Massachusetts Payment of Wages Act
us-ma-gl|149/24L|149/24L||Massachusetts Noncompetition Agreement Act;MNAA
us-ma-gl|151B/1|151B/10|151B/{n}|Massachusetts Fair Employment Practices Act
us-ma-gl|156C/1|156C/72|156C/{n}|Massachusetts Limited Liability Company Act
us-ma-gl|156D/1.01||156D/{n}|Massachusetts Business Corporation Act
us-ma-gl|175M/1|175M/12|175M/{n}|Massachusetts Paid Family and Medical Leave Act
us-ma-gl|183A/1|183A/24|183A/{n}|Massachusetts Condominium Act
us-ma-gl|251/1|251/19|251/{n}|Massachusetts Uniform Arbitration Act
us-ma-gl|93/1|93/14A|93/{n}|Massachusetts Antitrust Act
us-ma-gl|93/42|93/42G|93/{n}|Massachusetts Uniform Trade Secrets Act
us-ma-gl|93A/1|93A/11|93A/{n}|Massachusetts Consumer Protection Act;Chapter 93A
us-ma-gl|93H/1|93H/6|93H/{n}|Massachusetts Data Breach Notification Law
us-md-gbr|14-201||{n}|Maryland Franchise Registration and Disclosure Law
us-md-gca|1-101||{n}|Maryland General Corporation Law;MGCL
us-md-gca|10-101|10-1105|{n}|Maryland Revised Uniform Limited Partnership Act
us-md-gca|11-101|11-805|{n}|Maryland Securities Act
us-md-gca|12-101||{n}|Maryland Statutory Trust Act
us-md-gca|3-601|3-605|{n}|Maryland Business Combination Act
us-md-gca|3-701|3-710|{n}|Maryland Control Share Acquisition Act
us-md-gca|4A-101|4A-1303|{n}|Maryland Limited Liability Company Act
us-md-gca|8-101||{n}|Maryland REIT Law
us-md-gca|9A-101||{n}|Maryland Revised Uniform Partnership Act
us-md-gcj|3-201|3-234|{n}|Maryland Uniform Arbitration Act
us-md-gcl|11-1201|11-1209|{n}|Maryland Uniform Trade Secrets Act;MUTSA
us-md-gcl|11-201|11-213|{n}|Maryland Antitrust Act
us-md-gcl|13-101|13-501|{n}|Maryland Consumer Protection Act
us-md-gcl|14-201|14-204|{n}|Maryland Consumer Debt Collection Act
us-md-gcl|14-3501|14-3508|{n}|Maryland Personal Information Protection Act
us-md-gcl|14-4701|14-4714|{n}|Maryland Online Data Privacy Act;Maryland Online Data Privacy Act of 2024;MODPA
us-md-gcl|15-201|15-214|{n}|Maryland Uniform Fraudulent Conveyance Act
us-md-gcl|21-101|21-120|{n}|Maryland Uniform Electronic Transactions Act
us-md-gcl|22-101|22-816|{n}|Maryland Uniform Computer Information Transactions Act;MUCITA
us-md-get|14.5-101|14.5-1006|{n}|Maryland Trust Act
us-md-gle|11-301|11-306|{n}|Maryland Economic Stabilization Act
us-md-gle|3-401|3-431|{n}|Maryland Wage and Hour Law
us-md-gle|3-501|3-509|{n}|Maryland Wage Payment and Collection Law
us-md-gle|3-716|3-716||Maryland Noncompete and Conflict of Interest Clauses Act
us-md-grp|11-101|11-143|{n}|Maryland Condominium Act
us-md-grp|11B-101||{n}|Maryland Homeowners Association Act
us-md-gsg|20-101||{n}|Maryland Fair Employment Practices Act
us-me-stat|10/1541|10/1548|10/{n}|Maine Uniform Trade Secrets Act
us-me-stat|10/9401|10/9420|10/{n}|Maine Uniform Electronic Transactions Act
us-me-stat|13-C/101||13-C/{n}|Maine Business Corporation Act
us-me-stat|14/3571|14/3582|14/{n}|Maine Uniform Fraudulent Transfer Act
us-me-stat|14/5927|14/5949|14/{n}|Maine Uniform Arbitration Act
us-me-stat|31/1301|31/1461|31/{n}|Maine Uniform Limited Partnership Act
us-me-stat|31/1501|31/1693|31/{n}|Maine Limited Liability Company Act
us-me-stat|32/16101|32/16808|32/{n}|Maine Uniform Securities Act
us-me-stat|5/205-A|5/214|5/{n}|Maine Unfair Trade Practices Act
us-me-stat|5/4551|5/4634|5/{n}|Maine Human Rights Act
us-me-stat|9-A/1-101||9-A/{n}|Maine Consumer Credit Code
us-mi-mcl|124.501|124.512|{n}|Michigan Urban Cooperation Act of 1967
us-mi-mcl|15.361|15.369|{n}|Michigan Whistleblowers' Protection Act
us-mi-mcl|37.2101|37.2804|{n}|Elliott-Larsen Civil Rights Act;Michigan Elliott-Larsen Civil Rights Act;ELCRA
us-mi-mcl|408.471|408.490|{n}|Michigan Payment of Wages and Fringe Benefits Act
us-mi-mcl|408.931|408.945|{n}|Michigan Improved Workforce Opportunity Wage Act
us-mi-mcl|408.961|408.974|{n}|Michigan Earned Sick Time Act
us-mi-mcl|445.1501|445.1546|{n}|Michigan Franchise Investment Law
us-mi-mcl|445.1901|445.1910|{n}|Michigan Uniform Trade Secrets Act
us-mi-mcl|445.61|445.79d|{n}|Michigan Identity Theft Protection Act
us-mi-mcl|445.771|445.788|{n}|Michigan Antitrust Reform Act
us-mi-mcl|445.901|445.922|{n}|Michigan Consumer Protection Act
us-mi-mcl|450.1101|450.2098|450.{n+1000}|Michigan Business Corporation Act
us-mi-mcl|450.4101|450.5200|450.{n+4000}|Michigan Limited Liability Company Act
us-mi-mcl|450.831|450.849|{n}|Michigan Uniform Electronic Transactions Act
us-mi-mcl|559.101|559.276|{n}|Michigan Condominium Act
us-mi-mcl|566.31|566.45|{n}|Michigan Uniform Voidable Transactions Act;Michigan Uniform Fraudulent Transfer Act
us-mi-mcl|691.1681|691.1713|{n}|Michigan Uniform Arbitration Act
us-mn-stat|13.01|13.991|{n}|Minnesota Government Data Practices Act
us-mn-stat|177.21|177.35|{n}|Minnesota Fair Labor Standards Act
us-mn-stat|181.932|181.932||Minnesota Whistleblower Act
us-mn-stat|268B.01|268B.30|{n}|Minnesota Paid Leave Law
us-mn-stat|302A.001|302A.92|{n}|Minnesota Business Corporation Act
us-mn-stat|317A.001|317A.909|{n}|Minnesota Nonprofit Corporation Act
us-mn-stat|321.0101|321.1208|{n}|Minnesota Uniform Limited Partnership Act
us-mn-stat|322C.0101|322C.1205|{n}|Minnesota Revised Uniform Limited Liability Company Act
us-mn-stat|323A.0101|323A.1203|{n}|Minnesota Uniform Partnership Act
us-mn-stat|325C.01|325C.08|{n}|Minnesota Uniform Trade Secrets Act
us-mn-stat|325D.43|325D.48|{n}|Minnesota Uniform Deceptive Trade Practices Act;Minnesota Deceptive Trade Practices Act
us-mn-stat|325D.49|325D.66|{n}|Minnesota Antitrust Law of 1971;Minnesota Antitrust Law
us-mn-stat|325F.68|325F.70|{n}|Minnesota Prevention of Consumer Fraud Act
us-mn-stat|325L.01|325L.19|{n}|Minnesota Uniform Electronic Transactions Act
us-mn-stat|325M.10|325M.21|{n}|Minnesota Consumer Data Privacy Act
us-mn-stat|363A.01|363A.50|{n}|Minnesota Human Rights Act
us-mn-stat|501C.0101|501C.1304|{n}|Minnesota Trust Code
us-mn-stat|513.41|513.51|{n}|Minnesota Uniform Voidable Transactions Act
us-mn-stat|515B.1-101|515B.5-101|{n}|Minnesota Common Interest Ownership Act
us-mn-stat|572B.01|572B.31|{n}|Minnesota Revised Uniform Arbitration Act
us-mn-stat|80A.40|80A.91|{n}|Minnesota Securities Act
us-mn-stat|80C.01|80C.30|{n}|Minnesota Franchise Act
us-mo-rs|213.010|213.137|{n}|Missouri Human Rights Act
us-mo-rs|290.500|290.530|{n}|Missouri Minimum Wage Law
us-mo-rs|347.010|347.740|{n}|Missouri Limited Liability Company Act
us-mo-rs|351.010|351.1228|{n}|Missouri General and Business Corporation Law;General and Business Corporation Law of Missouri
us-mo-rs|355.001|355.881|{n}|Missouri Nonprofit Corporation Act
us-mo-rs|358.010|358.520|{n}|Missouri Uniform Partnership Law
us-mo-rs|359.011|359.691|{n}|Missouri Uniform Limited Partnership Law
us-mo-rs|407.010||{n}|Missouri Merchandising Practices Act;MMPA
us-mo-rs|407.1500|407.1500||Missouri Data Breach Notification Law
us-mo-rs|409.1-101|409.7-703|{n}|Missouri Securities Act of 2003
us-mo-rs|416.011|416.161|{n}|Missouri Antitrust Law
us-mo-rs|417.450|417.467|{n}|Missouri Uniform Trade Secrets Act
us-mo-rs|428.005|428.059|{n}|Missouri Uniform Fraudulent Transfer Act
us-mo-rs|432.200|432.295|{n}|Missouri Uniform Electronic Transactions Act
us-mo-rs|435.350|435.470|{n}|Missouri Uniform Arbitration Act
us-mo-rs|448.1-101|448.4-120|{n}|Missouri Uniform Condominium Act
us-mo-rs|456.1-101|456.11-1106|{n}|Missouri Uniform Trust Code
us-ms-code|75-12-1||{n}|Mississippi Uniform Electronic Transactions Act
us-ms-code|75-24-1||{n}|Mississippi Consumer Protection Act
us-ms-code|75-26-1||{n}|Mississippi Uniform Trade Secrets Act
us-ms-code|79-29-101||{n}|Mississippi Revised Limited Liability Company Act
us-ms-code|79-4-1.01||{n}|Mississippi Business Corporation Act
us-mt-code|27-5-111||{n}|Montana Uniform Arbitration Act
us-mt-code|30-10-101||{n}|Securities Act of Montana
us-mt-code|30-14-101|30-14-143|{n}|Montana Unfair Trade Practices and Consumer Protection Act of 1973;Montana Consumer Protection Act
us-mt-code|30-14-1701|30-14-1736|{n}|Montana Impediment of Identity Theft Act
us-mt-code|30-14-2801|30-14-2820|{n}|Montana Consumer Data Privacy Act;MTCDPA
us-mt-code|30-14-401|30-14-409|{n}|Montana Uniform Trade Secrets Act
us-mt-code|30-18-101|30-18-118|{n}|Montana Uniform Electronic Transactions Act
us-mt-code|31-2-326|31-2-342|{n}|Montana Uniform Fraudulent Transfer Act
us-mt-code|35-10-101||{n}|Montana Uniform Partnership Act
us-mt-code|35-12-501||{n}|Montana Uniform Limited Partnership Act
us-mt-code|35-14-101||{n}|Montana Business Corporation Act
us-mt-code|35-8-101||{n}|Montana Limited Liability Company Act
us-mt-code|39-2-901|39-2-915|{n}|Montana Wrongful Discharge From Employment Act;WDEA
us-mt-code|49-1-101||{n}|Montana Human Rights Act
us-mt-code|70-24-101||{n}|Montana Residential Landlord and Tenant Act of 1977
us-nc-gs|1-569.1|1-569.31|{n}|North Carolina Revised Uniform Arbitration Act
us-nc-gs|143-422.1|143-422.3|{n}|North Carolina Equal Employment Practices Act
us-nc-gs|1G-1|1G-5|{n}|North Carolina Choice of Law and Forum in Business Contracts Act
us-nc-gs|36C-1-101|36C-11-1106|{n}|North Carolina Uniform Trust Code
us-nc-gs|39-23.1|39-23.12|{n}|North Carolina Uniform Voidable Transactions Act
us-nc-gs|47C-1-101|47C-4-120|{n}|North Carolina Condominium Act
us-nc-gs|47F-1-101|47F-3-122|{n}|North Carolina Planned Community Act
us-nc-gs|55-1-01|55-17-05|{n}|North Carolina Business Corporation Act
us-nc-gs|55A-1-01|55A-18-07|{n}|North Carolina Nonprofit Corporation Act
us-nc-gs|57D-1-01|57D-11-03|{n}|North Carolina Limited Liability Company Act
us-nc-gs|59-101|59-1107|{n}|North Carolina Revised Uniform Limited Partnership Act
us-nc-gs|59-31|59-73|{n}|North Carolina Uniform Partnership Act
us-nc-gs|66-152|66-157|{n}|North Carolina Trade Secrets Protection Act
us-nc-gs|66-311|66-330|{n}|North Carolina Uniform Electronic Transactions Act
us-nc-gs|75-1.1|75-1.1||North Carolina Unfair and Deceptive Trade Practices Act;North Carolina Unfair and Deceptive Practices Act
us-nc-gs|75-60|75-66|{n}|North Carolina Identity Theft Protection Act;North Carolina Identity Theft Protection Act of 2005
us-nc-gs|78A-1|78A-66|{n}|North Carolina Securities Act
us-nc-gs|95-240|95-246|{n}|North Carolina Retaliatory Employment Discrimination Act
us-nc-gs|95-25.1|95-25.25|{n}|North Carolina Wage and Hour Act
us-nd-cc|10-04-01|10-04-21|{n}|North Dakota Securities Act of 1951
us-nd-cc|10-19.1-01|10-19.1-152|{n}|North Dakota Business Corporation Act
us-nd-cc|10-32.1-01|10-32.1-102|{n}|North Dakota Uniform Limited Liability Company Act
us-nd-cc|13-02.1-01|13-02.1-13|{n}|North Dakota Uniform Voidable Transactions Act
us-nd-cc|14-02.4-01|14-02.4-23|{n}|North Dakota Human Rights Act
us-nd-cc|32-29.3-01|32-29.3-29|{n}|North Dakota Revised Uniform Arbitration Act
us-nd-cc|45-10.2-01|45-10.2-117|{n}|North Dakota Uniform Limited Partnership Act
us-nd-cc|47-25.1-01|47-25.1-08|{n}|North Dakota Uniform Trade Secrets Act
us-nd-cc|51-15-01|51-15-12|{n}|North Dakota Unlawful Sales or Advertising Practices Act
us-nd-cc|51-19-01|51-19-18|{n}|North Dakota Franchise Investment Law
us-nd-cc|9-16-01|9-16-19|{n}|North Dakota Uniform Electronic Transactions Act
us-ne-stat|21-101|21-197|{n}|Nebraska Uniform Limited Liability Company Act
us-ne-stat|21-1901|21-19,177|{n}|Nebraska Nonprofit Corporation Act
us-ne-stat|21-201|21-2,232|{n}|Nebraska Model Business Corporation Act
us-ne-stat|25-2601|25-2622|{n}|Nebraska Uniform Arbitration Act
us-ne-stat|36-801|36-815|{n}|Nebraska Uniform Voidable Transactions Act
us-ne-stat|48-1101|48-1127|{n}|Nebraska Fair Employment Practice Act
us-ne-stat|48-1201|48-1209.01|{n}|Nebraska Wage and Hour Act
us-ne-stat|48-1228|48-1236|{n}|Nebraska Wage Payment and Collection Act
us-ne-stat|59-1601|59-1623|{n}|Nebraska Consumer Protection Act
us-ne-stat|67-233|67-296|{n}|Nebraska Uniform Limited Partnership Act
us-ne-stat|67-401|67-467|{n}|Nebraska Uniform Partnership Act of 1998
us-ne-stat|8-1101|8-1124|{n}|Securities Act of Nebraska
us-ne-stat|86-611|86-643|{n}|Nebraska Uniform Electronic Transactions Act
us-ne-stat|87-1101|87-1130|{n}|Nebraska Data Privacy Act
us-ne-stat|87-301|87-306|{n}|Nebraska Uniform Deceptive Trade Practices Act
us-ne-stat|87-401|87-410|{n}|Nebraska Franchise Practices Act
us-ne-stat|87-501|87-507|{n}|Nebraska Trade Secrets Act
us-ne-stat|87-801|87-808|{n}|Nebraska Financial Data Protection and Consumer Notification of Data Security Breach Act of 2006
us-nh-rsa|293-A:1.01|293-A:17.04|{n}|New Hampshire Business Corporation Act
us-nh-rsa|304-C:1|304-C:210|{n}|New Hampshire Limited Liability Company Act
us-nh-rsa|350-B:1|350-B:9|{n}|New Hampshire Uniform Trade Secrets Act
us-nh-rsa|354-A:1|354-A:38|{n}|New Hampshire Law Against Discrimination
us-nh-rsa|358-A:1|358-A:13|{n}|New Hampshire Consumer Protection Act
us-nh-rsa|421-B:1-101|421-B:7-701|{n}|New Hampshire Uniform Securities Act
us-nh-rsa|507-H:1|507-H:12|{n}|New Hampshire Data Privacy Act;New Hampshire Consumer Data Privacy Act
us-nj-stat|10:5-1|10:5-50|{n}|New Jersey Law Against Discrimination;NJLAD
us-nj-stat|12A:12-1|12A:12-26|{n}|New Jersey Uniform Electronic Transactions Act
us-nj-stat|14A:1-1||{n}|New Jersey Business Corporation Act
us-nj-stat|15A:1-1|15A:16-2|{n}|New Jersey Nonprofit Corporation Act
us-nj-stat|25:2-20|25:2-36|{n}|New Jersey Uniform Voidable Transactions Act;New Jersey Uniform Fraudulent Transfer Act
us-nj-stat|2A:23B-1|2A:23B-32|{n}|New Jersey Revised Uniform Arbitration Act;New Jersey Arbitration Act
us-nj-stat|2A:32C-1|2A:32C-18|{n}|New Jersey False Claims Act
us-nj-stat|2A:44A-1|2A:44A-38|{n}|New Jersey Construction Lien Law
us-nj-stat|34:11-4.1|34:11-4.14|{n}|New Jersey Wage Payment Law
us-nj-stat|34:11-56a|34:11-56a30|{n}|New Jersey State Wage and Hour Law;New Jersey Wage and Hour Law
us-nj-stat|34:11B-1|34:11B-16|{n}|New Jersey Family Leave Act;NJFLA
us-nj-stat|34:11D-1|34:11D-13|{n}|New Jersey Earned Sick Leave Law
us-nj-stat|34:19-1|34:19-8|{n}|Conscientious Employee Protection Act;New Jersey Conscientious Employee Protection Act;CEPA
us-nj-stat|34:21-1|34:21-7|{n}|Millville Dallas Airmotive Plant Job Loss Notification Act;New Jersey WARN Act;NJ WARN Act
us-nj-stat|34:8D-1|34:8D-13|{n}|New Jersey Temporary Workers' Bill of Rights
us-nj-stat|42:1A-1|42:1A-56|{n}|New Jersey Uniform Partnership Act
us-nj-stat|42:2A-1|42:2A-72|{n}|New Jersey Uniform Limited Partnership Law
us-nj-stat|42:2C-1|42:2C-94|{n}|New Jersey Revised Uniform Limited Liability Company Act
us-nj-stat|46:8B-1|46:8B-38|{n}|New Jersey Condominium Act
us-nj-stat|49:3-47||{n}|New Jersey Uniform Securities Law
us-nj-stat|56:10-1||{n}|New Jersey Franchise Practices Act
us-nj-stat|56:12-14|56:12-18|{n}|Truth-in-Consumer Contract, Warranty and Notice Act;New Jersey Truth-in-Consumer Contract, Warranty and Notice Act;TCCWNA
us-nj-stat|56:15-1|56:15-9|{n}|New Jersey Trade Secrets Act
us-nj-stat|56:8-1||{n}|New Jersey Consumer Fraud Act
us-nj-stat|56:8-166.4|56:8-166.19|{n}|New Jersey Data Privacy Act;New Jersey Data Privacy Law;NJDPA
us-nj-stat|56:9-1|56:9-19|{n}|New Jersey Antitrust Act
us-nm-stat|14-16-1||{n}|New Mexico Uniform Electronic Transactions Act
us-nm-stat|28-1-1||{n}|New Mexico Human Rights Act
us-nm-stat|44-7A-1||{n}|New Mexico Uniform Arbitration Act
us-nm-stat|53-11-1||{n}|New Mexico Business Corporation Act
us-nm-stat|53-19-1||{n}|New Mexico Limited Liability Company Act
us-nm-stat|57-1-1||{n}|New Mexico Antitrust Act
us-nm-stat|57-12-1||{n}|New Mexico Unfair Practices Act
us-nm-stat|57-12C-1||{n}|New Mexico Data Breach Notification Act
us-nm-stat|57-3A-1||{n}|New Mexico Uniform Trade Secrets Act
us-nv-rs|112.140|112.250|{n}|Nevada Uniform Fraudulent Transfer Act
us-nv-rs|116.001|116.795|{n}|Nevada Common-Interest Ownership Act
us-nv-rs|118A.010|118A.530|{n}|Nevada Residential Landlord and Tenant Act
us-nv-rs|38.206|38.248|{n}|Nevada Uniform Arbitration Act of 2000
us-nv-rs|598.0903|598.0999|{n}|Nevada Deceptive Trade Practices Act
us-nv-rs|598A.010|598A.280|{n}|Nevada Unfair Trade Practice Act
us-nv-rs|600A.010|600A.100|{n}|Nevada Uniform Trade Secrets Act
us-nv-rs|603A.010|603A.290|{n}|Nevada Security and Privacy of Personal Information Act
us-nv-rs|719.010|719.360|{n}|Nevada Uniform Electronic Transactions Act
us-nv-rs|78.010|78.785|{n}|Nevada General Corporation Law
us-nv-rs|86.011|86.590|{n}|Nevada Limited Liability Company Act
us-nv-rs|87A.010|87A.700|{n}|Nevada Uniform Limited Partnership Act
us-nv-rs|88A.010|88A.950|{n}|Nevada Business Trust Act
us-nv-rs|90.211|90.860|{n}|Nevada Uniform Securities Act
us-nv-rs|92A.005|92A.500|{n}|Nevada Mergers and Exchanges Law
us-ny-dcd|270||{n}|New York Uniform Voidable Transactions Act
us-ny-exc|290||{n}|New York State Human Rights Law;NYSHRL
us-ny-gbs|340||{n}|Donnelly Act;New York Donnelly Act
us-ny-gbs|352||{n}|Martin Act;New York Martin Act
us-ny-gbs|680||{n}|New York Franchise Sales Act
us-ny-gbs|899-aa||{n}|New York SHIELD Act;NY SHIELD Act;Stop Hacks and Improve Electronic Data Security Act
us-ny-lab|195|||New York Wage Theft Prevention Act;New York State Wage Theft Prevention Act
us-ny-lab|650||{n}|New York Minimum Wage Act
us-ny-lab|860||{n}|New York State Worker Adjustment and Retraining Notification Act;New York WARN Act;NY WARN Act
us-ny-nycadc|8-101||{n}|New York City Human Rights Law;NYCHRL
us-ny-ptr|121-101||{n}|New York Revised Limited Partnership Act
us-ny-stt|301||{n}|New York Electronic Signatures and Records Act
us-oh-rc|1306.01|1306.23|{n}|Ohio Uniform Electronic Transactions Act
us-oh-rc|1331.01|1331.99|{n}|Ohio Valentine Act;Valentine Act
us-oh-rc|1333.61|1333.69|{n}|Ohio Uniform Trade Secrets Act
us-oh-rc|1334.01|1334.99|{n}|Ohio Business Opportunity Purchasers Protection Act
us-oh-rc|1336.01|1336.11|{n}|Ohio Uniform Fraudulent Transfer Act
us-oh-rc|1345.01|1345.13|{n}|Ohio Consumer Sales Practices Act
us-oh-rc|1349.19|1349.19||Ohio Data Breach Notification Law
us-oh-rc|1354.01|1354.05|{n}|Ohio Data Protection Act
us-oh-rc|1701.01|1701.99|{n}|Ohio General Corporation Law
us-oh-rc|1702.01|1702.99|{n}|Ohio Nonprofit Corporation Law
us-oh-rc|1706.01|1706.84|{n}|Ohio Revised Limited Liability Company Act
us-oh-rc|1707.01|1707.50|{n}|Ohio Securities Act
us-oh-rc|1776.01|1776.96|{n}|Ohio Uniform Partnership Act
us-oh-rc|1782.01|1782.65|{n}|Ohio Uniform Limited Partnership Act
us-oh-rc|2711.01|2711.24|{n}|Ohio Arbitration Act
us-oh-rc|4111.01|4111.99|{n}|Ohio Minimum Fair Wage Standards Act
us-oh-rc|4112.01|4112.99|{n}|Ohio Civil Rights Act
us-oh-rc|4165.01|4165.04|{n}|Ohio Deceptive Trade Practices Act
us-oh-rc|5311.01|5311.27|{n}|Ohio Condominium Act
us-oh-rc|5321.01|5321.20|{n}|Ohio Landlord and Tenant Act
us-oh-rc|5801.01|5801.24|{n}|Ohio Trust Code
us-ok-stat|12/1851|12/1881|12/{n}|Oklahoma Uniform Arbitration Act
us-ok-stat|12A/15-101|12A/15-121|12A/{n}|Oklahoma Uniform Electronic Transactions Act
us-ok-stat|15/751|15/763|15/{n}|Oklahoma Consumer Protection Act
us-ok-stat|18/1001|18/1155|18/{n}|Oklahoma General Corporation Act
us-ok-stat|18/2000|18/2072|18/{n}|Oklahoma Limited Liability Company Act
us-ok-stat|24/112|24/123|24/{n}|Oklahoma Uniform Fraudulent Transfer Act
us-ok-stat|24/161|24/166|24/{n}|Oklahoma Security Breach Notification Act
us-ok-stat|25/1101|25/1911|25/{n}|Oklahoma Anti-Discrimination Act
us-ok-stat|40/197.1|40/197.17|40/{n}|Oklahoma Minimum Wage Act
us-ok-stat|54/1-100|54/1-1207|54/{n}|Oklahoma Revised Uniform Partnership Act
us-ok-stat|54/500-101A|54/500-1207A|54/{n}|Oklahoma Uniform Limited Partnership Act of 2010
us-ok-stat|60/1601.1|60/1609.7|60/{n}|Oklahoma Uniform Trust Code
us-ok-stat|71/1-101|71/1-701|71/{n}|Oklahoma Uniform Securities Act of 2004
us-ok-stat|78/51|78/55|78/{n}|Oklahoma Deceptive Trade Practices Act
us-ok-stat|78/85|78/94|78/{n}|Oklahoma Uniform Trade Secrets Act
us-ok-stat|79/201|79/212|79/{n}|Oklahoma Antitrust Reform Act
us-or-ors|100.005|100.990|{n}|Oregon Condominium Act
us-or-ors|36.600|36.740|{n}|Oregon Uniform Arbitration Act
us-or-ors|59.005|59.505|{n}|Oregon Securities Law
us-or-ors|60.001|60.994|{n}|Oregon Business Corporation Act
us-or-ors|63.001|63.992|{n}|Oregon Limited Liability Company Act
us-or-ors|646.461|646.475|{n}|Oregon Uniform Trade Secrets Act;Oregon Trade Secrets Act
us-or-ors|646.605|646.656|{n}|Oregon Unlawful Trade Practices Act
us-or-ors|646.705|646.805|{n}|Oregon Antitrust Law
us-or-ors|646A.570|646A.589|{n}|Oregon Consumer Privacy Act
us-or-ors|646A.600|646A.628|{n}|Oregon Consumer Information Protection Act
us-or-ors|65.001|65.992|{n}|Oregon Nonprofit Corporation Act
us-or-ors|650.005|650.085|{n}|Oregon Franchise Act
us-or-ors|653.295|653.295||Oregon Noncompetition Agreement Law
us-or-ors|653.601|653.661|{n}|Oregon Sick Time Law
us-or-ors|657B.005|657B.925|{n}|Paid Leave Oregon Act
us-or-ors|659A.150|659A.186|{n}|Oregon Family Leave Act;OFLA
us-or-ors|67.005|67.815|{n}|Oregon Revised Partnership Act
us-or-ors|70.005|70.990|{n}|Oregon Uniform Limited Partnership Act
us-or-ors|84.001|84.061|{n}|Oregon Uniform Electronic Transactions Act
us-or-ors|87.001|87.093|{n}|Oregon Construction Lien Law
us-or-ors|90.100||{n}|Oregon Residential Landlord and Tenant Act
us-or-ors|95.200|95.310|{n}|Oregon Uniform Voidable Transactions Act
us-pa-cs|12/5101|12/5114|12/{n}|Pennsylvania Uniform Voidable Transactions Act;PUVTA;Pennsylvania Uniform Fraudulent Transfer Act
us-pa-cs|12/5301|12/5308|12/{n}|Pennsylvania Uniform Trade Secrets Act;PUTSA
us-pa-cs|15/1101|15/1110|15/{n}|Pennsylvania Business Corporation Law of 1988;Pennsylvania Business Corporation Law
us-pa-cs|15/8411|15/8486|15/{n}|Pennsylvania Uniform Partnership Act of 2016
us-pa-cs|15/8611|15/8695|15/{n}|Pennsylvania Uniform Limited Partnership Act of 2016
us-pa-cs|15/8811|15/8850|15/{n}|Pennsylvania Uniform Limited Liability Company Act of 2016
us-pa-cs|42/7321.1|42/7321.31|42/{n}|Pennsylvania Revised Statutory Arbitration Act
us-pa-ps|43/1421||43/{n+1420}|Pennsylvania Whistleblower Law
us-pa-ps|43/260.1||43/260.{n}|Pennsylvania Wage Payment and Collection Law;WPCL
us-pa-ps|43/333.101||43/333.{n+100}|Pennsylvania Minimum Wage Act of 1968;Pennsylvania Minimum Wage Act
us-pa-ps|43/951||43/{n+950}|Pennsylvania Human Relations Act;PHRA
us-pa-ps|73/201-1|73/201-9.3|73/201-{n}|Pennsylvania Unfair Trade Practices and Consumer Protection Law;UTPCPL
us-pa-ps|73/2260.101||73/2260.{n}|Pennsylvania Electronic Transactions Act
us-pa-ps|73/2301||73/{n+2300}|Pennsylvania Breach of Personal Information Notification Act
us-ri-gl|11-49.3-1|11-49.3-7|{n}|Rhode Island Identity Theft Protection Act of 2015
us-ri-gl|19-28.1-1|19-28.1-34|{n}|Rhode Island Franchise Investment Act
us-ri-gl|28-5-1|28-5-43|{n}|Rhode Island Fair Employment Practices Act
us-ri-gl|28-50-1|28-50-9|{n}|Rhode Island Whistleblowers' Protection Act
us-ri-gl|28-57-1|28-57-15|{n}|Rhode Island Healthy and Safe Families and Workplaces Act
us-ri-gl|28-58-1|28-58-7|{n}|Rhode Island Noncompetition Agreement Act
us-ri-gl|34-18-1|34-18-67|{n}|Rhode Island Residential Landlord and Tenant Act
us-ri-gl|42-127.1-1|42-127.1-20|{n}|Rhode Island Uniform Electronic Transactions Act
us-ri-gl|6-13.1-1|6-13.1-30|{n}|Rhode Island Deceptive Trade Practices Act
us-ri-gl|6-16-1|6-16-17|{n}|Rhode Island Uniform Voidable Transactions Act
us-ri-gl|6-36-1|6-36-26|{n}|Rhode Island Antitrust Act
us-ri-gl|6-41-1|6-41-11|{n}|Rhode Island Uniform Trade Secrets Act
us-ri-gl|6-48.1-1|6-48.1-10|{n}|Rhode Island Data Transparency and Privacy Protection Act
us-ri-gl|6-50-1|6-50-9|{n}|Rhode Island Fair Dealership Act
us-ri-gl|7-16-1|7-16-77|{n}|Rhode Island Limited Liability Company Act
us-ri-gl|7-6-1|7-6-108|{n}|Rhode Island Nonprofit Corporation Act
us-sc-code|1-13-10|1-13-110|{n}|South Carolina Human Affairs Law
us-sc-code|15-48-10|15-48-240|{n}|South Carolina Uniform Arbitration Act
us-sc-code|26-6-10|26-6-210|{n}|South Carolina Uniform Electronic Transactions Act
us-sc-code|27-31-10|27-31-440|{n}|South Carolina Horizontal Property Act
us-sc-code|27-40-10|27-40-940|{n}|South Carolina Residential Landlord and Tenant Act
us-sc-code|33-1-101||{n}|South Carolina Business Corporation Act of 1988;South Carolina Business Corporation Act
us-sc-code|33-41-10|33-41-1330|{n}|South Carolina Uniform Partnership Act
us-sc-code|33-42-10|33-42-2140|{n}|South Carolina Uniform Limited Partnership Act
us-sc-code|33-44-101|33-44-1208|{n}|South Carolina Uniform Limited Liability Company Act of 1996
us-sc-code|35-1-101|35-1-880|{n}|South Carolina Uniform Securities Act of 2005
us-sc-code|37-1-101||{n}|South Carolina Consumer Protection Code
us-sc-code|39-1-90|39-1-90||South Carolina Data Breach Notification Law
us-sc-code|39-5-10|39-5-1000|{n}|South Carolina Unfair Trade Practices Act;SCUTPA
us-sc-code|39-8-10|39-8-130|{n}|South Carolina Trade Secrets Act
us-sc-code|41-10-10|41-10-110|{n}|South Carolina Payment of Wages Act
us-sc-code|62-7-101|62-7-1106|{n}|South Carolina Trust Code
us-sd-cl|20-13-1|20-13-63|{n}|South Dakota Human Relations Act
us-sd-cl|21-25A-1|21-25A-38|{n}|South Dakota Uniform Arbitration Act
us-sd-cl|37-24-1|37-24-64|{n}|South Dakota Deceptive Trade Practices and Consumer Protection Act
us-sd-cl|37-29-1|37-29-11|{n}|South Dakota Uniform Trade Secrets Act
us-sd-cl|37-5B-1|37-5B-53|{n}|South Dakota Franchise Investment Act
us-sd-cl|47-1A-101|47-1A-1703.1|{n}|South Dakota Business Corporation Act
us-sd-cl|47-31B-101|47-31B-703|{n}|South Dakota Uniform Securities Act
us-sd-cl|47-34A-101|47-34A-1207|{n}|South Dakota Uniform Limited Liability Company Act
us-sd-cl|48-7-101|48-7-1106|{n}|South Dakota Uniform Limited Partnership Act
us-sd-cl|48-7A-101|48-7A-1208|{n}|South Dakota Uniform Partnership Act
us-sd-cl|53-12-1|53-12-50|{n}|South Dakota Uniform Electronic Transactions Act
us-sd-cl|54-8A-1|54-8A-12|{n}|South Dakota Uniform Fraudulent Transfer Act
us-tn-code|4-21-101||{n}|Tennessee Human Rights Act
us-tn-code|47-10-101||{n}|Tennessee Uniform Electronic Transactions Act
us-tn-code|47-18-101||{n}|Tennessee Consumer Protection Act of 1977;Tennessee Consumer Protection Act
us-tn-code|47-18-3301||{n}|Tennessee Information Protection Act
us-tn-code|47-25-1701||{n}|Tennessee Uniform Trade Secrets Act
us-tn-code|48-1-101||{n}|Tennessee Securities Act of 1980
us-tn-code|48-11-101||{n}|Tennessee Business Corporation Act
us-tn-code|48-249-101||{n}|Tennessee Revised Limited Liability Company Act
us-tn-code|50-1-601||{n}|Tennessee Plant Closing and Reduction in Operations Act
us-tn-code|66-28-101||{n}|Tennessee Uniform Residential Landlord and Tenant Act
us-tx-bc|15.01|15.52|{n}|Texas Free Enterprise and Antitrust Act of 1983;Texas Free Enterprise and Antitrust Act
us-tx-bc|15.50|15.52|{n}|Texas Covenants Not to Compete Act
us-tx-bc|17.41|17.63|{n}|Texas Deceptive Trade Practices-Consumer Protection Act;Deceptive Trade Practices-Consumer Protection Act;Texas Deceptive Trade Practices Act;DTPA
us-tx-bc|24.001|24.013|{n}|Texas Uniform Fraudulent Transfer Act;TUFTA
us-tx-bc|322.001|322.021|{n}|Texas Uniform Electronic Transactions Act;TUETA
us-tx-bc|503.001|503.001||Texas Capture or Use of Biometric Identifier Act;CUBI
us-tx-bc|51.001|51.303|{n}|Texas Business Opportunity Act
us-tx-bc|521.001|521.152|{n}|Texas Identity Theft Enforcement and Protection Act
us-tx-bc|541.001|541.205|{n}|Texas Data Privacy and Security Act;TDPSA
us-tx-bc|551.001|551.003|{n}|Texas App Store Accountability Act
us-tx-bc|552.001|552.106|{n}|Texas Responsible Artificial Intelligence Governance Act;TRAIGA
us-tx-cp|101.001|101.109|{n}|Texas Tort Claims Act;TTCA
us-tx-cp|134A.001|134A.008|{n}|Texas Uniform Trade Secrets Act;TUTSA
us-tx-cp|171.001|171.098|{n}|Texas Arbitration Act;Texas General Arbitration Act
us-tx-cp|172.001|172.215|{n}|Texas International Arbitration Act
us-tx-cp|27.001|27.011|{n}|Texas Citizens Participation Act
us-tx-cp|33.001|33.017|{n}|Texas Proportionate Responsibility Act
us-tx-fi|392.001|392.404|{n}|Texas Debt Collection Act;TDCA
us-tx-gv|2251.001|2251.055|{n}|Texas Prompt Payment Act
us-tx-gv|4001.001||{n}|Texas Securities Act
us-tx-gv|552.001|552.407|{n}|Texas Public Information Act
us-tx-hs|181.001|181.207|{n}|Texas Medical Records Privacy Act
us-tx-la|21.001|21.556|{n}|Texas Commission on Human Rights Act;TCHRA
us-tx-la|61.001|61.095|{n}|Texas Payday Law;Texas Payday Act
us-tx-la|62.001|62.205|{n}|Texas Minimum Wage Act
us-tx-pr|111.001||{n}|Texas Trust Code
us-tx-pr|162.001|162.033|{n}|Texas Construction Trust Fund Act
us-tx-pr|209.001|209.017|{n}|Texas Residential Property Owners Protection Act
us-tx-pr|221.001|221.111|{n}|Texas Timeshare Act
us-tx-pr|82.001|82.164|{n}|Texas Uniform Condominium Act;TUCA
us-ut-code|13-11-1|13-11-23|{n}|Utah Consumer Sales Practices Act
us-ut-code|13-11a-1|13-11a-6|{n}|Utah Truth in Advertising Act
us-ut-code|13-24-1|13-24-9|{n}|Utah Uniform Trade Secrets Act
us-ut-code|13-44-101|13-44-301|{n}|Utah Protection of Personal Information Act
us-ut-code|13-61-101|13-61-404|{n}|Utah Consumer Privacy Act;UCPA
us-ut-code|16-10a-101|16-10a-1902|{n}|Utah Revised Business Corporation Act
us-ut-code|16-6a-101|16-6a-1705|{n}|Utah Revised Nonprofit Corporation Act
us-ut-code|25-6-101|25-6-407|{n}|Utah Uniform Voidable Transactions Act
us-ut-code|34-28-1|34-28-19|{n}|Utah Payment of Wages Act
us-ut-code|34A-5-101|34A-5-115|{n}|Utah Antidiscrimination Act
us-ut-code|46-4-101|46-4-503|{n}|Utah Uniform Electronic Transactions Act
us-ut-code|48-1d-101||{n}|Utah Uniform Partnership Act
us-ut-code|48-2e-101||{n}|Utah Uniform Limited Partnership Act
us-ut-code|48-3a-101||{n}|Utah Revised Uniform Limited Liability Company Act
us-ut-code|57-8-1|57-8-60|{n}|Utah Condominium Ownership Act
us-ut-code|61-1-1||{n}|Utah Uniform Securities Act
us-ut-code|70C-1-101||{n}|Utah Consumer Credit Code
us-ut-code|76-16-101|76-16-512|{n}|Utah Antitrust Act
us-ut-code|78B-11-101|78B-11-131|{n}|Utah Uniform Arbitration Act
us-va-code|13.1-1000|13.1-1099.27|{n}|Virginia Limited Liability Company Act
us-va-code|13.1-1200|13.1-1285|{n}|Virginia Business Trust Act
us-va-code|13.1-501|13.1-527.3|{n}|Virginia Securities Act
us-va-code|13.1-557|13.1-574|{n}|Virginia Retail Franchising Act
us-va-code|13.1-601|13.1-792|{n}|Virginia Stock Corporation Act
us-va-code|13.1-801|13.1-946|{n}|Virginia Nonstock Corporation Act
us-va-code|18.2-152.1|18.2-152.17|{n}|Virginia Computer Crimes Act
us-va-code|18.2-186.6|18.2-186.6||Virginia Breach of Personal Information Notification Law
us-va-code|2.2-3900|2.2-3909|{n}|Virginia Human Rights Act
us-va-code|2.2-4300|2.2-4377|{n}|Virginia Public Procurement Act
us-va-code|40.1-28.8|40.1-28.12|{n}|Virginia Minimum Wage Act
us-va-code|40.1-29|40.1-29||Virginia Wage Payment Act
us-va-code|50-73.1|50-73.78|{n}|Virginia Revised Uniform Limited Partnership Act
us-va-code|50-73.79|50-73.150|{n}|Virginia Uniform Partnership Act
us-va-code|55.1-1200|55.1-1262|{n}|Virginia Residential Landlord and Tenant Act;VRLTA
us-va-code|55.1-1800|55.1-1837|{n}|Virginia Property Owners' Association Act
us-va-code|55.1-1900|55.1-1990|{n}|Virginia Condominium Act
us-va-code|59.1-196|59.1-207|{n}|Virginia Consumer Protection Act;VCPA
us-va-code|59.1-336|59.1-343|{n}|Virginia Uniform Trade Secrets Act;VUTSA
us-va-code|59.1-479|59.1-498|{n}|Virginia Uniform Electronic Transactions Act
us-va-code|59.1-501.1|59.1-509.2|{n}|Virginia Uniform Computer Information Transactions Act;Virginia UCITA
us-va-code|59.1-575|59.1-585|{n}|Virginia Consumer Data Protection Act;VCDPA
us-va-code|59.1-593|59.1-602|{n}|Virginia Genetic Data Privacy Act
us-va-code|59.1-9.1|59.1-9.18|{n}|Virginia Antitrust Act
us-va-code|8.01-581.01|8.01-581.016|{n}|Virginia Uniform Arbitration Act
us-vt-stat|11/3201|11/3313|11/{n}|Vermont Uniform Partnership Act
us-vt-stat|11/3401|11/3503|11/{n}|Vermont Uniform Limited Partnership Act
us-vt-stat|11/4001|11/4176|11/{n}|Vermont Limited Liability Company Act
us-vt-stat|11A/1.01||11A/{n}|Vermont Business Corporation Act
us-vt-stat|11B/1.01||11B/{n}|Vermont Nonprofit Corporation Act
us-vt-stat|12/5651|12/5681|12/{n}|Vermont Arbitration Act
us-vt-stat|21/495|21/495q|21/{n}|Vermont Fair Employment Practices Act
us-vt-stat|27A/1-101||27A/{n}|Vermont Common Interest Ownership Act
us-vt-stat|9/2285|9/2299|9/{n}|Vermont Uniform Voidable Transactions Act
us-vt-stat|9/2435|9/2435||Vermont Security Breach Notice Act
us-vt-stat|9/2451|9/2495f|9/{n}|Vermont Consumer Protection Act;Vermont Consumer Fraud Act
us-vt-stat|9/270|9/290|9/{n}|Vermont Uniform Electronic Transactions Act
us-vt-stat|9/4601|9/4609|9/{n}|Vermont Trade Secrets Act
us-vt-stat|9/5101|9/5617|9/{n}|Vermont Uniform Securities Act
us-wa-rcw|1.80.010|1.80.900|{n}|Washington Uniform Electronic Transactions Act
us-wa-rcw|19.100.010|19.100.940|{n}|Washington Franchise Investment Protection Act
us-wa-rcw|19.108.010|19.108.930|{n}|Washington Uniform Trade Secrets Act
us-wa-rcw|19.255.005|19.255.040|{n}|Washington Data Breach Notification Law
us-wa-rcw|19.373.005|19.373.900|{n}|Washington My Health My Data Act;My Health My Data Act
us-wa-rcw|19.375.010|19.375.900|{n}|Washington Biometric Privacy Protection Act
us-wa-rcw|19.40.011|19.40.905|{n}|Washington Uniform Voidable Transactions Act
us-wa-rcw|19.86.010|19.86.920|{n}|Washington Consumer Protection Act
us-wa-rcw|21.20.005|21.20.940|{n}|Securities Act of Washington
us-wa-rcw|23B.01.010||{n}|Washington Business Corporation Act
us-wa-rcw|24.03A.005|24.03A.966|{n}|Washington Nonprofit Corporation Act
us-wa-rcw|25.05.005|25.05.907|{n}|Washington Revised Uniform Partnership Act
us-wa-rcw|25.10.006|25.10.926|{n}|Washington Uniform Limited Partnership Act
us-wa-rcw|25.15.006|25.15.905|{n}|Washington Limited Liability Company Act
us-wa-rcw|49.45.010|49.45.900|{n}|Washington Mini-WARN Act;Securing Timely Notification and Benefits for Laid-Off Employees Act
us-wa-rcw|49.46.005|49.46.920|{n}|Washington Minimum Wage Act
us-wa-rcw|49.52.010|49.52.090|{n}|Washington Wage Rebate Act
us-wa-rcw|49.58.005|49.58.900|{n}|Washington Equal Pay and Opportunities Act;Equal Pay and Opportunities Act
us-wa-rcw|49.60.010|49.60.540|{n}|Washington Law Against Discrimination;WLAD
us-wa-rcw|49.62.005|49.62.900|{n}|Washington Noncompete Act
us-wa-rcw|50A.05.005||{n}|Washington Paid Family and Medical Leave Act
us-wa-rcw|59.18.010|59.18.912|{n}|Washington Residential Landlord-Tenant Act of 1973;Washington Residential Landlord-Tenant Act
us-wa-rcw|60.04.011|60.04.904|{n}|Washington Construction Lien Act
us-wa-rcw|64.34.005|64.34.950|{n}|Washington Condominium Act
us-wa-rcw|7.04A.010|7.04A.903|{n}|Washington Uniform Arbitration Act
us-wi-stat|100.18|||Wisconsin Deceptive Trade Practices Act
us-wi-stat|109.07|||Wisconsin Business Closing and Mass Layoff Law
us-wi-stat|111.31||{n}|Wisconsin Fair Employment Act
us-wi-stat|134.90|||Wisconsin Uniform Trade Secrets Act
us-wi-stat|135.01||{n}|Wisconsin Fair Dealership Law;WFDL
us-wi-stat|137.11||{n}|Wisconsin Uniform Electronic Transactions Act
us-wi-stat|180.0101||{n}|Wisconsin Business Corporation Law
us-wi-stat|183.0101||{n}|Wisconsin Uniform Limited Liability Company Law
us-wi-stat|242.01||{n}|Wisconsin Uniform Fraudulent Transfer Act
us-wi-stat|421.101||{n}|Wisconsin Consumer Act
us-wi-stat|551.101||{n}|Wisconsin Uniform Securities Law
us-wi-stat|553.01||{n}|Wisconsin Franchise Investment Law
us-wv-code|21-5-1|21-5-18|{n}|West Virginia Wage Payment and Collection Act
us-wv-code|31B-1-101||{n}|West Virginia Uniform Limited Liability Company Act
us-wv-code|31D-1-101||{n}|West Virginia Business Corporation Act
us-wv-code|31E-1-101||{n}|West Virginia Nonprofit Corporation Act
us-wv-code|32-1-101||{n}|West Virginia Uniform Securities Act
us-wv-code|39A-1-1|39A-1-17|{n}|West Virginia Uniform Electronic Transactions Act
us-wv-code|40-1A-1|40-1A-15|{n}|West Virginia Uniform Voidable Transactions Act
us-wv-code|47-18-1|47-18-23|{n}|West Virginia Antitrust Act
us-wv-code|47-22-1|47-22-10|{n}|West Virginia Uniform Trade Secrets Act
us-wv-code|47-9-1|47-9-63|{n}|West Virginia Uniform Limited Partnership Act
us-wv-code|47B-1-1||{n}|West Virginia Uniform Partnership Act
us-wv-code|5-11-1|5-11-21|{n}|West Virginia Human Rights Act
us-wv-code|55-10-1|55-10-33|{n}|West Virginia Revised Uniform Arbitration Act
us-wy-stat|1-36-101|1-36-119|{n}|Wyoming Uniform Arbitration Act
us-wy-stat|17-14-201|17-14-1104|{n}|Wyoming Uniform Limited Partnership Act
us-wy-stat|17-16-101||{n}|Wyoming Business Corporation Act
us-wy-stat|17-19-101|17-19-1807|{n}|Wyoming Nonprofit Corporation Act
us-wy-stat|17-21-101|17-21-1107|{n}|Wyoming Uniform Partnership Act
us-wy-stat|17-23-101|17-23-302|{n}|Wyoming Statutory Trust Act
us-wy-stat|17-29-101|17-29-1105|{n}|Wyoming Limited Liability Company Act
us-wy-stat|17-4-101|17-4-701|{n}|Wyoming Uniform Securities Act
us-wy-stat|27-9-101|27-9-108|{n}|Wyoming Fair Employment Practices Act of 1965
us-wy-stat|34-14-201|34-14-212|{n}|Wyoming Uniform Fraudulent Transfer Act
us-wy-stat|4-10-101|4-10-1103|{n}|Wyoming Uniform Trust Code
us-wy-stat|40-12-101|40-12-114|{n}|Wyoming Consumer Protection Act
us-wy-stat|40-21-101|40-21-119|{n}|Wyoming Uniform Electronic Transactions Act
us-wy-stat|40-24-101|40-24-110|{n}|Wyoming Uniform Trade Secrets Act
"""


def table(text: str) -> list[list[str]]:
    """Split a ``|`` table written as a string."""
    return [line.split("|") for line in text.strip().splitlines()]


def lead(cite: str) -> str:
    """Return the words of a cite form that come before the number: ``Ala. Code``."""
    words = cite.removeprefix("{title}").split("{title}")[0].replace("{section}", "")
    return re.sub(r"\s*(?:§|, §|,|-|¶|, ¶)?\s*$", "", re.sub(r"\s+", " ", words)).strip(" ,-")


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
            f"CA {full}",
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
            f"Annotated Code of Maryland, {name} Article",
            f"Maryland {name} Code",
            f"MD Code, {name}",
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
            f"NY {short or name} Law",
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
            f"V.T.C.A. {name} Code",
            f"Texas {short} Code",
            f"Texas {name} Code Annotated",
            f"TX {name} Code",
            f"TX {short} Code",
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
                f"{short} {CONSTITUTION_CITE.get(state, 'Const. art. {title}, § {section}')}",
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
    for code, more in table(MORE_FORMS):
        extra.setdefault(code, set()).update(more.split(";"))
    codes: list[tuple[str, ...]] = []
    forms: set[tuple[str, ...]] = set()
    for code, name, cite, regex, url, more in CODES + subject + basic:
        codes.append((jurisdiction(code), code, name, cite, regex, url))
        first = lead(cite)
        plain = re.sub(r" (?:tit|ch|art|r|pt)\.$", "", first)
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
