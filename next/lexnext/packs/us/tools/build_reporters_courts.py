# ruff: noqa: E501, PLR0915, PLW2901, RUF001
"""Build the reporter and court tables of the US pack.

Inputs (all BSD-2-Clause or CC0):

* ``reporters_db`` and ``courts_db`` (Free Law Project, BSD-2-Clause), read as
  plain JSON from an installed ``site-packages`` directory; no code is imported.
* https://static.case.law reporter and case metadata (Harvard Caselaw Access
  Project, CC0 1.0), used only to measure which court each reporter covers.

Outputs, in ``--out`` (UTF-8, tab separated, no header, sorted):

``reporters.tsv.gz``
    form, canonical edition, reporter root id, cite type, start year, end year,
    jurisdiction codes (joined by ``|``), flags (joined by ``,``).  The codes are
    those of reporters-db; a list of more than ten is cut to its states
    (``us:ca``) and ``us`` for the federal courts.  Dates are those of
    reporters-db, whose filler start year 1750 is written as empty.
``courts.tsv.gz``
    form, court id, name, jurisdiction, level, start year, end year.
``reporter_court.tsv``
    canonical edition, reporter root id, court id, share of sampled cases in
    that reporter decided by that court (empty: Bluebook convention, no sample).

Reporter flags
    ``edition``      the form is the canonical abbreviation, not a variation
    ``amb``          the form belongs to more than one reporter
    ``word``         an ordinary English word, surname or place name
    ``bare``         no full stop, digit or ampersand to tell it from prose
    ``short``        one or two letters
    ``neutral``      neutral citation: the volume is the year
    ``journal``      law journal, not a case reporter
    ``year-volume``  the volume must be a year (neutral or not)
    ``no-volume``    the volume may be missing
    ``hyphen``       written ``2000-Ohio-123``
    ``page-letter``, ``page-roman``, ``page-comma``, ``page-para``
                     the page may carry a letter, be a roman numeral, have
                     thousands commas, or be a paragraph number
    ``volume-suffix``  volume such as ``1982-1`` or ``12A``
    ``year-inside``  a year in brackets between reporter and page
    ``nominative``   a nominative reporter in brackets between reporter and page
    ``special``      has an own pattern in reporters-db that the flags above do
                     not describe in full

Court forms are literal text.  Compare them through :func:`court_key`, which
drops case, spaces and punctuation, so ``S. D. N. Y.`` finds ``S.D.N.Y.``.

    python build_reporters_courts.py --site-packages DIR --cache DIR --out data
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import itertools
import json
import re
import shutil
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

CAP = "https://static.case.law/"
USER_AGENT = "Mozilla/5.0 (compatible; data-build/1.0)"

# Single words among the reporter forms that also occur in running text: common
# English words first, then surnames and place names that end sentences or
# stand before a number.
ENGLISH = frozenset(
    [
        "add",
        "all",
        "bail",
        "bay",
        "bee",
        "black",
        "bland",
        "bond",
        "bush",
        "call",
        "chase",
        "col",
        "cold",
        "con",
        "day",
        "dem",
        "den",
        "des",
        "dev",
        "dig",
        "div",
        "doc",
        "docket",
        "ed",
        "gall",
        "gill",
        "grant",
        "gray",
        "green",
        "hall",
        "hand",
        "hard",
        "harp",
        "head",
        "hill",
        "how",
        "hum",
        "id",
        "ill",
        "in",
        "just",
        "law",
        "lit",
        "low",
        "mar",
        "marsh",
        "mass",
        "me",
        "met",
        "mill",
        "mills",
        "min",
        "miner",
        "minor",
        "misc",
        "miss",
        "mo",
        "mon",
        "oh",
        "on",
        "op",
        "or",
        "pen",
        "penny",
        "pet",
        "pick",
        "pin",
        "port",
        "posey",
        "power",
        "rand",
        "raw",
        "reporter",
        "rice",
        "rich",
        "rob",
        "root",
        "rose",
        "saw",
        "sick",
        "so",
        "south",
        "stock",
        "story",
        "sum",
        "swan",
        "tax",
        "ten",
        "terry",
        "tribal",
        "wall",
        "ware",
        "wash",
        "watts",
        "will",
        "win",
        "woods",
        "wool",
        "digest",
        "economist",
        "idea",
        "landslide",
        "nexus",
        "risk",
        "scholar",
        "taxes",
        "briefcase",
    ]
)

NEUTRAL_PATTERNS = ("$volume_year", "$full_cite_format_neutral", "$full_cite_illinois_neutral")

STATES: dict[str, tuple[str, str, str]] = {
    # postal: (Bluebook abbreviation, name, compact abbreviation after "D."/"S.D.")
    "al": ("Ala.", "Alabama", ""), "ak": ("Alaska", "Alaska", ""), "az": ("Ariz.", "Arizona", ""),
    "ar": ("Ark.", "Arkansas", ""), "ca": ("Cal.", "California", ""),
    "co": ("Colo.", "Colorado", ""), "ct": ("Conn.", "Connecticut", ""),
    "de": ("Del.", "Delaware", ""), "dc": ("D.C.", "District of Columbia", ""),
    "fl": ("Fla.", "Florida", ""), "ga": ("Ga.", "Georgia", ""), "gu": ("Guam", "Guam", ""),
    "hi": ("Haw.", "Hawaii", ""), "id": ("Idaho", "Idaho", ""), "il": ("Ill.", "Illinois", ""),
    "in": ("Ind.", "Indiana", ""), "ia": ("Iowa", "Iowa", ""), "ks": ("Kan.", "Kansas", ""),
    "ky": ("Ky.", "Kentucky", ""), "la": ("La.", "Louisiana", ""), "me": ("Me.", "Maine", ""),
    "md": ("Md.", "Maryland", ""), "ma": ("Mass.", "Massachusetts", ""),
    "mi": ("Mich.", "Michigan", ""), "mn": ("Minn.", "Minnesota", ""),
    "ms": ("Miss.", "Mississippi", ""), "mo": ("Mo.", "Missouri", ""),
    "mt": ("Mont.", "Montana", ""), "ne": ("Neb.", "Nebraska", ""), "nv": ("Nev.", "Nevada", ""),
    "nh": ("N.H.", "New Hampshire", ""), "nj": ("N.J.", "New Jersey", ""),
    "nm": ("N.M.", "New Mexico", ""), "ny": ("N.Y.", "New York", ""),
    "nc": ("N.C.", "North Carolina", ""), "nd": ("N.D.", "North Dakota", ""),
    "mp": ("N. Mar. I.", "Northern Mariana Islands", "the "), "oh": ("Ohio", "Ohio", ""),
    "ok": ("Okla.", "Oklahoma", ""), "or": ("Or.", "Oregon", ""),
    "pa": ("Pa.", "Pennsylvania", ""), "pr": ("P.R.", "Puerto Rico", ""),
    "ri": ("R.I.", "Rhode Island", ""), "sc": ("S.C.", "South Carolina", ""),
    "sd": ("S.D.", "South Dakota", ""), "tn": ("Tenn.", "Tennessee", ""),
    "tx": ("Tex.", "Texas", ""), "ut": ("Utah", "Utah", ""), "vt": ("Vt.", "Vermont", ""),
    "va": ("Va.", "Virginia", ""), "vi": ("V.I.", "Virgin Islands", "the "),
    "wa": ("Wash.", "Washington", ""), "wv": ("W. Va.", "West Virginia", ""),
    "wi": ("Wis.", "Wisconsin", ""), "wy": ("Wyo.", "Wyoming", ""),
    "as": ("Am. Samoa", "American Samoa", ""),
}  # fmt: skip
COMMONWEALTHS = frozenset({"ky", "ma", "mp", "pa", "pr", "va"})
EXTRA_ABBR = {
    "hi": ["Hawaii", "Hawai'i"], "or": ["Ore."], "pa": ["Penn."], "ca": ["Calif."],
    "id": ["Ida."], "ks": ["Kans."], "wi": ["Wisc."], "wv": ["W.Va."], "fl": ["Florida"],
}  # fmt: skip

DIRECTIONS = {"n": "Northern", "s": "Southern", "e": "Eastern", "w": "Western",
              "m": "Middle", "c": "Central"}  # fmt: skip
# The 94 federal judicial districts, 28 U.S.C. 81-131 and the territorial acts.
DISTRICTS = {
    "al": "nms", "ak": "", "az": "", "ar": "ew", "ca": "necs", "co": "", "ct": "", "de": "",
    "dc": "", "fl": "nms", "ga": "nms", "hi": "", "id": "", "il": "ncs", "in": "ns", "ia": "ns",
    "ks": "", "ky": "ew", "la": "emw", "me": "", "md": "", "ma": "", "mi": "ew", "mn": "",
    "ms": "ns", "mo": "ew", "mt": "", "ne": "", "nv": "", "nh": "", "nj": "", "nm": "",
    "ny": "nsew", "nc": "emw", "nd": "", "oh": "ns", "ok": "new", "or": "", "pa": "emw", "ri": "",
    "sc": "", "sd": "", "tn": "emw", "tx": "nsew", "ut": "", "vt": "", "va": "ew", "wa": "ew",
    "wv": "ns", "wi": "ew", "wy": "", "pr": "", "gu": "", "mp": "", "vi": "",
}  # fmt: skip
DISTRICT_ID = {"mpd": "nmid"}
BANKRUPTCY_ID = {"azb": "arb", "neb": "nebraskab", "mpb": "nmib"}
# Districts that no longer exist (or were not divided yet): (direction, state) -> id.
FORMER = {
    ("", "al"): "ald", ("", "ar"): "ard", ("", "ca"): "californiad", ("", "fl"): "fld",
    ("", "ga"): "gad", ("", "il"): "illinoisd", ("e", "il"): "illinoised", ("", "in"): "indianad",
    ("", "ia"): "iad", ("", "ky"): "kyd", ("", "la"): "lad", ("", "mi"): "michd",
    ("", "ms"): "missd", ("", "mo"): "mod", ("", "ny"): "nyd", ("", "nc"): "ncd",
    ("", "oh"): "ohiod", ("", "ok"): "okd", ("", "pa"): "pennsylvaniad", ("", "tn"): "tennessed",
    ("", "tx"): "texd", ("", "va"): "vad", ("", "wa"): "washd", ("", "wv"): "wvad",
    ("", "wi"): "wisd",
}  # fmt: skip

ORDINALS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth",
            "Tenth", "Eleventh", "Twelfth", "Thirteenth", "Fourteenth"]  # fmt: skip

SPECIAL_FEDERAL: dict[str, list[str]] = {
    "scotus": ["U.S.", "SCOTUS", "S. Ct.", "Supreme Court of the United States",
               "United States Supreme Court", "U.S. Supreme Court", "U.S. Sup. Ct."],
    "cadc": ["D.C. Cir.", "C.A.D.C.", "CADC", "C.A. D.C.", "App. D.C.",
             "United States Court of Appeals for the District of Columbia Circuit",
             "United States Court of Appeals for the D.C. Circuit",
             "U.S. Court of Appeals for the District of Columbia Circuit",
             "U.S. Court of Appeals for the D.C. Circuit",
             "Court of Appeals for the District of Columbia Circuit",
             "District of Columbia Circuit", "D.C. Circuit"],
    "cafc": ["Fed. Cir.", "C.A.F.C.", "C.A. Fed.", "CAFC", "Federal Circuit",
             "United States Court of Appeals for the Federal Circuit",
             "U.S. Court of Appeals for the Federal Circuit",
             "Court of Appeals for the Federal Circuit"],
    "uscfc": ["Fed. Cl.", "Cl. Ct.", "United States Court of Federal Claims",
              "U.S. Court of Federal Claims", "Court of Federal Claims",
              "United States Claims Court", "U.S. Claims Court"],
    "cc": ["Ct. Cl.", "United States Court of Claims", "U.S. Court of Claims"],
    "cit": ["Ct. Int'l Trade", "Ct. Intl. Trade", "C.I.T.", "Court of International Trade",
            "United States Court of International Trade", "U.S. Court of International Trade"],
    "tax": ["T.C.", "Tax Ct.", "U.S. Tax Ct.", "United States Tax Court", "U.S. Tax Court"],
    "bta": ["B.T.A.", "Board of Tax Appeals", "United States Board of Tax Appeals"],
    "cavc": ["Vet. App.", "Ct. Vet. App.", "Ct. App. Vet. Cl.", "C.A.V.C.",
             "United States Court of Appeals for Veterans Claims",
             "U.S. Court of Appeals for Veterans Claims", "Court of Appeals for Veterans Claims",
             "United States Court of Veterans Appeals"],
    "armfor": ["C.A.A.F.", "United States Court of Appeals for the Armed Forces",
               "U.S. Court of Appeals for the Armed Forces",
               "Court of Appeals for the Armed Forces"],
    "cma": ["C.M.A.", "United States Court of Military Appeals", "U.S. Court of Military Appeals",
            "Court of Military Appeals"],
    "acca": ["A. Ct. Crim. App.", "Army Ct. Crim. App.", "A.C.C.A."],
    "afcca": ["A.F. Ct. Crim. App.", "A.F.C.C.A."],
    "nmcca": ["N-M. Ct. Crim. App.", "N.M.C.C.A.", "N.M. Ct. Crim. App."],
    "uscgcoca": ["C.G. Ct. Crim. App."],
    "usarmymilrev": ["A.C.M.R."], "usafctmilrev": ["A.F.C.M.R."], "usnmcmilrev": ["N.M.C.M.R."],
    "cgcomilrev": ["C.G.C.M.R."],
    "ccpa": ["C.C.P.A.", "United States Court of Customs and Patent Appeals",
             "Court of Customs and Patent Appeals"],
    "cusc": ["Cust. Ct.", "United States Customs Court", "U.S. Customs Court"],
    "jpml": ["J.P.M.L.", "Jud. Pan. Mult. Lit.", "Judicial Panel on Multidistrict Litigation",
             "United States Judicial Panel on Multidistrict Litigation"],
    "tecoa": ["Temp. Emer. Ct. App.", "Temp. Emerg. Ct. App.",
              "Temporary Emergency Court of Appeals"],
    "eca": ["Emer. Ct. App.", "Emergency Court of Appeals"],
    "circtddc": ["C.C.D.C.", "Circuit Court of the District of Columbia"],
    "com": ["Comm. Ct.", "United States Commerce Court"],
    "reglrailreorgct": ["Reg'l Rail Reorg. Ct.", "Regional Rail Reorganization Court"],
    "fisc": ["FISA Ct.", "FISC", "Foreign Intelligence Surveillance Court"],
    "fiscr": ["FISA Ct. Rev.", "FISCR", "Foreign Intelligence Surveillance Court of Review"],
    "bia": ["B.I.A.", "Board of Immigration Appeals"],
    "ttab": ["T.T.A.B.", "Trademark Trial and Appeal Board"],
    "ptab": ["P.T.A.B.", "Patent Trial and Appeal Board"],
    "bpai": ["B.P.A.I.", "Bd. Pat. App. & Interf.",
             "Board of Patent Appeals and Interferences"],
}  # fmt: skip

SUP, APP = "Supreme Court", "Court of Appeals"
# Bluebook table T1.3, plus the forms West prints.  Per state: (court id, abbreviations with "@"
# for the state, kinds of court used for the spelled-out names).
STATE_COURTS: dict[str, list[tuple[str, str, str]]] = {
    "al": [("ala", "@", SUP), ("alacivapp", "@ Civ. App.", "Court of Civil Appeals"),
           ("alacrimapp", "@ Crim. App.", "Court of Criminal Appeals"),
           ("alactapp", "@ Ct. App.|@ App.", APP), ("alacirct", "@ Cir. Ct.", "Circuit Court")],
    "ak": [("alaska", "@", SUP), ("alaskactapp", "@ Ct. App.|@ App.", APP)],
    "az": [("ariz", "@", SUP), ("arizctapp", "@ Ct. App.|@ App.", APP),
           ("ariztaxct", "@ Tax Ct.", "Tax Court")],
    "ar": [("ark", "@", SUP), ("arkctapp", "@ Ct. App.|@ App.", APP),
           ("arkcirct", "@ Cir. Ct.", "Circuit Court")],
    "ca": [("cal", "@", SUP),
           ("calctapp", "@ Ct. App.|@ App.|@ Dist. Ct. App.|@ App. Ct.",
            "Court of Appeal|Courts of Appeal|Court of Appeals|District Court of Appeal"),
           ("calappdeptsuper", "@ App. Dep't Super. Ct.|@ Super. Ct. App. Div.|@ Super.",
            "Superior Court, Appellate Division|Superior Court, Appellate Department"),
           ("calsuperct", "@ Super. Ct.", "Superior Court")],
    "co": [("colo", "@", SUP), ("coloctapp", "@ App.|@ Ct. App.", APP)],
    "ct": [("conn", "@", SUP), ("connappct", "@ App. Ct.|@ App.", "Appellate Court|" + APP),
           ("connsuperct", "@ Super. Ct.|@ Super.", "Superior Court"),
           ("conncirct", "@ Cir. Ct.", "Circuit Court")],
    "de": [("del", "@", SUP), ("delch", "@ Ch.|@ Ch. Ct.", "Court of Chancery|Chancery Court"),
           ("delsuperct", "@ Super. Ct.|@ Super.", "Superior Court"),
           ("delfamct", "@ Fam. Ct.", "Family Court"),
           ("delctcompl", "@ Ct. Com. Pl.|@ C.P.|@ Com. Pl.", "Court of Common Pleas")],
    "dc": [("dc", "@|@ App.|@ Ct. App.", APP),
           ("supctdc", "@ Super. Ct.|@ Super.", "Superior Court")],
    "fl": [("fla", "@", SUP),
           ("fladistctapp", "@ Dist. Ct. App.|@ App.|@ Ct. App.|@ D.C.A.",
            "District Court of Appeal|District Courts of Appeal"),
           ("flacirct", "@ Cir. Ct.", "Circuit Court")],
    "ga": [("ga", "@", SUP), ("gactapp", "@ Ct. App.|@ App.", APP),
           ("gasuperct", "@ Super. Ct.", "Superior Court"),
           ("gabizct", "@ Bus. Ct.", "State-wide Business Court|Business Court")],
    "gu": [("guam", "@", SUP), ("superctguam", "@ Super. Ct.", "Superior Court")],
    "hi": [("haw", "@", SUP),
           ("hawapp", "@ Ct. App.|@ App.|@ Interm. Ct. App.",
            "Intermediate Court of Appeals|" + APP), ("hawcirct", "@ Cir. Ct.", "Circuit Court")],
    "id": [("idaho", "@", SUP), ("idahoctapp", "@ Ct. App.|@ App.", APP)],
    "il": [("ill", "@", SUP), ("illappct", "@ App. Ct.|@ App.|@ Ct. App.", "Appellate Court"),
           ("illcirct", "@ Cir. Ct.", "Circuit Court")],
    "in": [("ind", "@", SUP), ("indctapp", "@ Ct. App.|@ App.|@ App. Ct.", APP),
           ("indtc", "@ T.C.|@ Tax Ct.|@ Tax", "Tax Court"),
           ("indsuperct", "@ Super. Ct.", "Superior Court"),
           ("indcirct", "@ Cir. Ct.", "Circuit Court")],
    "ia": [("iowa", "@", SUP), ("iowactapp", "@ Ct. App.|@ App.", APP),
           ("iadistct", "@ Dist. Ct.", "District Court")],
    "ks": [("kan", "@", SUP), ("kanctapp", "@ Ct. App.|@ App.", APP)],
    "ky": [("ky", "@", SUP), ("kyctapp", "@ Ct. App.|@ App.", APP),
           ("kycirct", "@ Cir. Ct.", "Circuit Court")],
    "la": [("la", "@", SUP), ("lactapp", "@ Ct. App.|@ App.", "Court of Appeal")],
    "me": [("me", "@", "Supreme Judicial Court|" + SUP),
           ("mesuperct", "@ Super. Ct.|@ Super.", "Superior Court")],
    "md": [("md", "@|@ Ct. App.", APP + "|" + SUP),
           ("mdctspecapp", "@ Ct. Spec. App.|@ App. Ct.|@ Spec. App.|@ App.",
            "Court of Special Appeals|Appellate Court"),
           ("mdcirctct", "@ Cir. Ct.", "Circuit Court")],
    "ma": [("mass", "@|@ SJC", "Supreme Judicial Court"),
           ("massappct", "@ App. Ct.|@ App.", "Appeals Court"),
           ("masssuperct", "@ Super. Ct.|@ Super.", "Superior Court"),
           ("massdistct", "@ Dist. Ct.", "District Court"),
           ("masslandct", "@ Land Ct.", "Land Court")],
    "mi": [("mich", "@", SUP), ("michctapp", "@ Ct. App.|@ App.", APP),
           ("michchanct", "@ Ct. Ch.|@ Ch.", "Court of Chancery"),
           ("micirct", "@ Cir. Ct.", "Circuit Court")],
    "mn": [("minn", "@", SUP), ("minnctapp", "@ Ct. App.|@ App.", APP),
           ("minndistct", "@ Dist. Ct.", "District Court")],
    "ms": [("miss", "@", SUP), ("missctapp", "@ Ct. App.|@ App.", APP),
           ("misschanceryct", "@ Ch. Ct.", "Chancery Court")],
    "mo": [("mo", "@", SUP), ("moctapp", "@ Ct. App.|@ App.", APP)],
    "mt": [("mont", "@", SUP)],
    "ne": [("neb", "@", SUP), ("nebctapp", "@ Ct. App.|@ App.", APP)],
    "nv": [("nev", "@", SUP), ("nevapp", "@ Ct. App.|@ App.", APP),
           ("nevdistct", "@ Dist. Ct.", "District Court")],
    "nh": [("nh", "@", SUP), ("nhsuperct", "@ Super. Ct.", "Superior Court")],
    "nj": [("nj", "@", SUP),
           ("njsuperctappdiv", "@ Super. Ct. App. Div.|@ Super. App. Div.|@ Super. A.D.",
            "Superior Court, Appellate Division"),
           ("njsuper", "@ Super. Ct.|@ Super. Ct. Ch. Div.|@ Super. Ct. Law Div.|@ Super. Ch.|"
            "@ Super. L.|@ Super.", "Superior Court|Superior Court, Law Division|"
            "Superior Court, Chancery Division"),
           ("njch", "@ Ch.", "Court of Chancery"), ("njtaxct", "@ Tax Ct.|@ Tax", "Tax Court")],
    "nm": [("nm", "@", SUP), ("nmctapp", "@ Ct. App.|@ App.", APP)],
    "ny": [("ny", "@|@ Ct. App.", APP),
           ("nyappdiv", "@ App. Div.|@ A.D.|@ Sup. Ct. App. Div.",
            "Supreme Court, Appellate Division|Appellate Division of the Supreme Court|"
            "Appellate Division"),
           ("nyappterm", "@ App. Term|@ Sup. App. Term", "Supreme Court, Appellate Term"),
           ("nysupct", "@ Sup. Ct.|@ Sup.|@ Gen. Term", SUP),
           ("nychanct", "@ Ch.", "Court of Chancery"),
           ("nysuperctnyc", "@ Super. Ct.", ""),
           ("nyctcompl", "@ Ct. Com. Pl.|@ C.P.", "Court of Common Pleas"),
           ("nyfamct", "@ Fam. Ct.", "Family Court"),
           ("nysurct", "@ Sur. Ct.|@ Surr. Ct.|@ Sur.", "Surrogate's Court"),
           ("nyclaimsct", "@ Ct. Cl.", "Court of Claims"),
           ("nycivct", "@ Civ. Ct.|@ City Civ. Ct.", ""),
           ("nycrimct", "@ Crim. Ct.", ""), ("nycityct", "@ City Ct.", "City Court")],
    "nc": [("nc", "@", SUP), ("ncctapp", "@ Ct. App.|@ App.", APP),
           ("ncbizct", "@ Super. Ct. Bus. Ct.|@ Bus. Ct.", "Business Court"),
           ("ncsuperct", "@ Super. Ct.", "Superior Court")],
    "nd": [("nd", "@", SUP), ("ndctapp", "@ Ct. App.", APP)],
    "mp": [("nmi", "@", SUP)],
    "oh": [("ohio", "@", SUP), ("ohioctapp", "@ Ct. App.|@ App.", APP),
           ("ohiocirct", "@ Cir. Ct.", "Circuit Court"),
           ("ohioctcl", "@ Ct. Cl.", "Court of Claims"),
           ("ohioctcompl", "@ C.P.|@ Ct. Com. Pl.|@ Com. Pl.", "Court of Common Pleas")],
    "ok": [("okla", "@", SUP),
           ("oklacrimapp", "@ Crim. App.|@ Crim.|@ Ct. Crim. App.", "Court of Criminal Appeals"),
           ("oklacivapp", "@ Civ. App.|@ Ct. App.|@ Ct. Civ. App.|@ App.",
            "Court of Civil Appeals|" + APP)],
    "or": [("or", "@", SUP), ("orctapp", "@ Ct. App.|@ App.", APP),
           ("ortc", "@ T.C.|@ Tax Ct.|@ Tax", "Tax Court")],
    "pa": [("pa", "@", SUP), ("pasuperct", "@ Super. Ct.|@ Super.", "Superior Court"),
           ("pacommwct", "@ Commw. Ct.|@ Cmwlth.|@ Commw.", "Commonwealth Court"),
           ("pactcompl", "@ Ct. Com. Pl.|@ C.P.|@ Com. Pl.", "Court of Common Pleas")],
    "pr": [("prsupreme", "@", SUP), ("prapp", "@ Ct. App.|@ Cir.", APP)],
    "ri": [("ri", "@", SUP), ("risuperct", "@ Super. Ct.|@ Super.", "Superior Court")],
    "sc": [("sc", "@", SUP), ("scctapp", "@ Ct. App.|@ App.", APP),
           ("scctcompl", "@ Ct. Com. Pl.|@ C.P.", "Court of Common Pleas")],
    "sd": [("sd", "@", SUP)],
    "tn": [("tenn", "@", SUP), ("tennctapp", "@ Ct. App.|@ App.", APP),
           ("tenncrimapp", "@ Crim. App.|@ Ct. Crim. App.", "Court of Criminal Appeals")],
    "tx": [("tex", "@", SUP), ("texcrimapp", "@ Crim. App.|@ Cr. App.|@ Ct. Crim. App.",
                               "Court of Criminal Appeals"),
           ("texapp", "@ App.|@ Civ. App.|@ Ct. App.|@ Ct. Civ. App.",
            "Court of Appeals|Courts of Appeals|Court of Civil Appeals"),
           ("texbizct", "@ Bus. Ct.", "Business Court")],
    "ut": [("utah", "@", SUP), ("utahctapp", "@ Ct. App.|@ App.", APP)],
    "vt": [("vt", "@", SUP), ("vtsuperct", "@ Super. Ct.", "Superior Court")],
    "va": [("va", "@", SUP), ("vactapp", "@ Ct. App.|@ App.", APP),
           ("vacc", "@ Cir. Ct.|@ Cir.", "Circuit Court")],
    "vi": [("virginislands", "@", SUP), ("visuper", "@ Super. Ct.|@ Super.", "Superior Court")],
    "wa": [("wash", "@", SUP), ("washctapp", "@ Ct. App.|@ App.", APP),
           ("washsuperct", "@ Super. Ct.", "Superior Court")],
    "wv": [("wva", "@", "Supreme Court of Appeals|" + SUP),
           ("wvactapp", "@ Ct. App.|@ Interm. Ct. App.", "Intermediate Court of Appeals"),
           ("wvctcl", "@ Ct. Cl.", "Court of Claims")],
    "wi": [("wis", "@", SUP), ("wisctapp", "@ Ct. App.|@ App.", APP),
           ("wisccirct", "@ Cir. Ct.", "Circuit Court")],
    "wy": [("wyo", "@", SUP)],
    "as": [("amsamoa", "@", "High Court")],
}  # fmt: skip
TOP_COURTS = {rows[0][0] for rows in STATE_COURTS.values()}
TEXAS_CITIES = ["Houston [1st Dist.]", "Houston [14th Dist.]", "Fort Worth", "Austin",
                "San Antonio", "Dallas", "Texarkana", "Amarillo", "El Paso", "Beaumont", "Waco",
                "Eastland", "Tyler", "Corpus Christi", "Corpus Christi-Edinburg"]  # fmt: skip

# Editions whose citations name no court because, by Bluebook rule 10.4(b), the reporter implies
# the highest court of the state (other courts printed there are named), and neutral citations.
CONVENTION = {
    "U.S.": "scotus", "S. Ct.": "scotus", "L. Ed.": "scotus", "L. Ed. 2d": "scotus",
    "Cal. 4th": "cal", "Ariz.": "ariz", "Haw.": "haw", "Idaho": "idaho", "N.M.": "nm",
    "N.H.": "nh", "N.C.": "nc", "Ky.": "ky", "Del.": "del", "Del. Ch.": "delch",
    "Fed. Cl.": "uscfc", "N.Y.2d": "ny", "Okla. Crim.": "oklacrimapp", "Or. App.": "orctapp",
    "Ind. App.": "indctapp", "Ala. App.": "alactapp", "Cal. App. 2d": "calctapp",
    "Conn. Supp.": "connsuperct", "Vet. App.": "cavc",
    "ND": "nd", "ND App": "ndctapp", "OK": "okla", "OK CIV APP": "oklacivapp",
    "OK CR": "oklacrimapp", "SD": "sd", "UT": "utah", "UT App": "utahctapp", "WI": "wis",
    "WI App": "wisctapp", "WY": "wyo", "VT": "vt", "MT": "mont", "ME": "me", "CO": "colo",
    "NMSC": "nm", "NMCA": "nmctapp", "IL": "ill", "IL App (1st)": "illappct",
    "IL App (2d)": "illappct", "IL App (3d)": "illappct", "IL App (4th)": "illappct",
    "IL App (5th)": "illappct", "T.C. Memo.": "tax", "T.C. Summary Opinion": "tax", "CIT": "cit",
    "Tex. Bus.": "texbizct",
}  # fmt: skip
# Court abbreviations that only the Caselaw Access Project uses.
CAP_COURTS = {
    "Ariz. Ct. App.": "arizctapp", "Cal. Dist. Ct. App.": "calctapp",
    "Am. Samoa": "amsamoa", "Ct. Int'l Trade": "cit", "Pa. Adm.": "paadmct",
    "Md. Ch.": "mdch", "Tex. App.": "texcrimapp",
    "Phila. Cty. C.P.": "pactcomplphilad",
}  # fmt: skip


def court_key(text: str) -> str:
    """Return the comparison key of a court form: letters and digits only, lower case.

    ``&`` counts as ``and``; ``2nd`` and ``3rd`` count as ``2d`` and ``3d``.
    """
    text = re.sub(r"(\d)(?:nd|rd)\b", r"\1d", text.replace("&", " and ").casefold())
    return "".join(ch for ch in text if ch.isalnum())


def year(value: str | None) -> str:
    """Return the year of an ISO date, or an empty string."""
    return value[:4] if value and not value.startswith("1750") else ""


def short_codes(codes: list[str]) -> str:
    """Join jurisdiction codes, cutting long lists to states and ``us``."""
    if len(codes) > 10:
        states = (code.split(";")[0].split(":")[1:2] for code in codes)
        codes = sorted({f"us:{s[0]}" if s and s[0] in STATES else "us" for s in states})
    return "|".join(codes)


def write_gz(path: Path, rows: Iterable[tuple[str, ...]]) -> int:
    """Write sorted, distinct rows as reproducible gzip'd TSV and return their number."""
    lines = sorted({"\t".join(row) for row in rows})
    for line in lines:
        assert "\n" not in line, line
    with path.open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as out:
        out.write(("\n".join(lines) + "\n").encode())
    return len(lines)


# --------------------------------------------------------------------------- reporters


def pattern_flags(patterns: list[str], neutral: bool) -> set[str]:
    """Translate the reporters-db patterns of one edition into flags."""
    flags = set()
    for pattern in patterns:
        known = pattern == "$full_cite"
        for marker, flag in (
            ("$volume_year", "year-volume"), ("$full_cite_illinois_neutral", "year-volume"),
            ("$full_cite_format_neutral", "hyphen"), ("$full_cite_year_page", "hyphen"),
            ("$full_cite_louisiana", "special"), ("roman_numerals", "page-roman"),
            ("$volume_with_", "volume-suffix"), ("$full_cite_cch", "volume-suffix"),
            ("reporter_nominative", "nominative"), ("$full_cite_year_included", "year-inside"),
            ("\\(\\d{4}", "year-inside"), ("$volume_nominative", "no-volume"),
            ("$full_cite_single_volume", "no-volume"), ("page_with_letter", "page-letter"),
            ("_and_suffix", "page-letter"), ("page_with_commas", "page-comma"),
            ("paragraph", "page-para"), ("$full_cite_cch", "page-para"),
            ("$full_cite_format_neutral", "year-volume"),
        ):  # fmt: skip
            if marker in pattern:
                flags.add(flag)
                known = True
        if pattern.startswith("$reporter"):
            flags.add("no-volume")
            known = True
        if re.search(r"\(\?P<page>\\d[^)]*(\\w|\[[A-Za-z]+\]|[A-Za-z]\??\))", pattern):
            flags.add("page-letter")
            known = True
        if not known:
            flags.add("special")
    if neutral:
        flags |= {"neutral", "year-volume"}
    return flags


def form_flags(form: str) -> set[str]:
    """Describe how easily a written form is mistaken for ordinary text."""
    flags = set()
    if len(re.sub(r"[^A-Za-z]", "", form)) <= 2 and not re.search(r"\d", form):
        flags.add("short")
    if re.fullmatch(r"[A-Za-z'’ -]+", form):
        flags.add("bare")
        if " " not in form and not form.isupper():
            flags.add("word")
    if form.rstrip(".,").casefold() in ENGLISH:
        flags.add("word")
    return flags


def reporter_rows(data: Path) -> tuple[list[tuple[str, ...]], set[tuple[str, str]]]:
    """Return the reporter table and the set of (edition, root id) pairs."""
    raw: list[tuple[str, str, str, str, str, str, str, set[str]]] = []
    editions: set[tuple[str, str]] = set()
    for key, entries in json.loads((data / "reporters.json").read_text("utf-8")).items():
        for number, entry in enumerate(entries, 1):
            root = key.strip() if number == 1 else f"{key.strip()}#{number}"
            codes = short_codes(entry["mlz_jurisdiction"])
            neutral = entry["cite_type"] == "neutral"
            forms = {name: name for name in entry["editions"]} | {
                form: name
                for form, name in entry["variations"].items()
                if form not in entry["editions"]
            }
            for form, name in forms.items():
                edition = entry["editions"][name]
                flags = pattern_flags(edition.get("regexes") or [], neutral) | form_flags(form)
                if form == name:
                    flags.add("edition")
                editions.add((name.strip(), root))
                raw.append((form.strip(), name.strip(), root, entry["cite_type"],
                            year(edition["start"]), year(edition["end"]), codes, flags))  # fmt: skip
    for key, entries in json.loads((data / "journals.json").read_text("utf-8")).items():
        for number, entry in enumerate(entries, 1):
            root = f"journal:{key}" + (f"#{number}" if number > 1 else "")
            for form in dict.fromkeys([key, *entry["variations"]]):
                flags = form_flags(form) | {"journal"} | ({"edition"} if form == key else set())
                raw.append((form.strip(), key, root, "journal", year(entry["start"]),
                            year(entry["end"]), "", flags))  # fmt: skip
    owners = defaultdict(set)
    for row in raw:
        owners[row[0]].add(row[2])
    rows: list[tuple[str, ...]] = [
        (*row[:7], ",".join(sorted(row[7] | ({"amb"} if len(owners[row[0]]) > 1 else set()))))
        for row in raw
    ]
    return rows, editions


# ------------------------------------------------------------------------------ courts


def district_forms(direction: str, postal: str, bankruptcy: bool) -> Iterator[str]:
    """Yield the written forms of one federal district or bankruptcy court."""
    abbreviation, name, article = STATES[postal]
    side = DIRECTIONS.get(direction, "")
    letter = f"{direction.upper()}.D." if direction else "D."
    prefixes = ["Bankr. ", "Bankr.", "Bkrtcy. "] if bankruptcy else [""]
    for prefix, state in itertools.product(prefixes, [abbreviation, *EXTRA_ABBR.get(postal, [])]):
        joined = re.match(r"(?:[A-Z]\.)+$", state) is not None
        yield f"{prefix}{letter}{'' if joined else ' '}{state}"
    if bankruptcy:
        yield f"{letter} {abbreviation} Bankr."
    if postal == "mp":
        yield f"{prefixes[0]}D.N.M.I."
        if bankruptcy:
            yield f"{prefixes[0]}N. Mar. I."
    court = "Bankruptcy Court" if bankruptcy else "District Court"
    places = [f"{side} District of {article}{name}".strip()]
    if article:
        places.append(f"District of {name}")
    if not direction:
        places.append(f"{article}{name}")
    if postal == "dc" or postal in ("mp", "vi", "gu"):
        places.append(f"{article}{name}")
    for place in dict.fromkeys(places):
        of_place = "of" not in place.split(" ")[:3]
        # "District Court of Texas" without a nation may well be a state court.
        nations = ("United States ", "U.S. ", "US ", "Federal ", "")
        for nation in nations if bankruptcy or "District of" in place else nations[:-1]:
            yield f"{nation}{court} for the {place.removeprefix('the ')}"
            yield f"{nation}{court} for {place}"
            yield f"{nation}{court}, {place}"
            yield f"{nation}{court} in the {place.removeprefix('the ')}"
            yield f"{nation}{court} of the {place.removeprefix('the ')}"
            if of_place:
                yield f"{nation}{court} of {place}"
        if not bankruptcy and "District of" in place:
            yield place
    for nation in ("United States ", "U.S. ", ""):
        yield f"{nation}{court}, {letter} {name}"
        yield f"{nation}{court}, {letter} {abbreviation}"
        yield f"{nation}{court} for the {letter} {name}"
        yield f"{nation}{court} for the {letter} {abbreviation}"
        if direction:
            yield f"{nation}{court} for the {side} District, {name}"
            yield f"{nation}{court}, {name} {side} District"
            yield f"{name} {side} {nation}{court}"
    if not bankruptcy:
        yield f"{letter} {name}"
        if direction:
            yield f"{letter} of {name}"


def circuit_forms(number: int, panel: bool) -> Iterator[str]:
    """Yield the written forms of a numbered court of appeals or its bankruptcy panel."""
    word = ORDINALS[number - 1]
    suffix = {1: "st", 2: "d", 3: "d"}.get(number, "th")
    short = f"{number}{suffix} Cir."
    names = [f"{word} Circuit", f"{number}{suffix} Circuit"]
    if panel:
        yield from (f"B.A.P. {short}", f"{short} B.A.P.", f"{short} (B.A.P.)", f"B.A.P. {number}")
        bodies = ["Bankruptcy Appellate Panel", "Bankruptcy Appellate Panels"]
    else:
        yield from (short, f"{number} Cir.", f"C.A.{number}", f"C.C.A. {short}", f"C.C.A.{number}")
        yield from names
        yield from (f"U.S. {name}" for name in names)
        bodies = ["Court of Appeals", "Circuit Court of Appeals", "Court of Appeal"]
    for nation, body, name in itertools.product(("United States ", "U.S. ", ""), bodies, names):
        yield from (f"{nation}{body} for the {name}", f"{nation}{body}, {name}",
                    f"{nation}{body} of the {name}", f"{name} {body}")  # fmt: skip


def state_forms(postal: str, shorts: str, kinds: str) -> Iterator[str]:
    """Yield abbreviated and spelled-out forms of a state court."""
    abbreviation, name, article = STATES[postal]
    for pattern, state in itertools.product(
        shorts.split("|"), [abbreviation, *EXTRA_ABBR.get(postal, [])]
    ):
        yield pattern.replace("@", state)
        if pattern == "@ Ct. App." and postal != "md":
            yield f"{state} App. Ct."
    entity = "Commonwealth" if postal in COMMONWEALTHS else "State"
    for kind in filter(None, kinds.split("|")):
        head, _, division = kind.partition(", ")
        tail = f", {division}" if division else ""
        places = [f"{article}{name}"]
        if postal != "dc":
            places += [f"the {word} of {article}{name}" for word in {entity, "State"}]
        else:
            places.append(f"the {name}")
        for place in places:
            yield f"{head} of {place}{tail}"
            yield f"{head} for {place}{tail}"
            yield f"{head}, {place.removeprefix('the ')}{tail}"
            yield f"{place.removeprefix('the ')} {head}{tail}"
            if division:
                yield f"{division} of the {head} of {place}"
                yield f"{division}, {head} of {place}"


def divided_appeals() -> Iterator[tuple[str, str]]:
    """Yield (form, court id) for state appeals courts cited with a district or department."""
    for number, word in enumerate(ORDINALS, 1):
        nth = f"{number}{ {1: 'st', 2: 'd', 3: 'd'}.get(number, 'th') }"
        if number <= 6:
            for form in (f"Cal. Ct. App. {nth} Dist.", f"Cal. App. {number} Dist.",
                         f"Cal. App. {nth} Dist.",
                         f"California Court of Appeal, {word} Appellate District",
                         f"California Court of Appeal, {word} District",
                         f"Court of Appeal, {word} District, California",
                         f"Court of Appeal of California, {word} Appellate District",
                         f"Court of Appeal of the State of California, "
                         f"{word} Appellate District"):  # fmt: skip
                yield form, f"calctapp{number}d"
            for form in (f"Fla. {nth} DCA", f"Fla. Dist. Ct. App. {nth} Dist.",
                         f"Fla. {nth} Dist. Ct. App.", f"Fla. App. {number} Dist.",
                         f"Fla. App. {nth} Dist.",
                         f"Florida {word} District Court of Appeal",
                         f"{word} District Court of Appeal of Florida",
                         f"District Court of Appeal of Florida, {word} District"):  # fmt: skip
                yield form, f"fladistctapp{number}"
        if number <= 12:
            for form in (f"Ohio Ct. App. {nth} Dist.", f"Ohio App. {number} Dist.",
                         f"Ohio App. {nth} Dist.",
                         f"Court of Appeals of Ohio, {word} District",
                         f"Court of Appeals of Ohio, {word} Appellate District",
                         f"Ohio Court of Appeals, {word} District"):  # fmt: skip
                yield form, f"ohctapp{number}"
        if number <= 5:
            yield f"Ill. App. Ct. {nth} Dist.", "illappct"
            yield f"Ill. App. {number} Dist.", "illappct"
            yield f"Appellate Court of Illinois, {word} District", "illappct"
            yield f"Illinois Appellate Court, {word} District", "illappct"
            yield f"La. Ct. App. {nth} Cir.", "lactapp"
            yield f"La. App. {number} Cir.", "lactapp"
            yield f"La. App. {nth} Cir.", "lactapp"
            yield f"Louisiana Court of Appeal, {word} Circuit", "lactapp"
            yield f"Court of Appeal of Louisiana, {word} Circuit", "lactapp"
        if number <= 4:
            for form in (f"N.Y. App. Div. {nth} Dep't", f"N.Y.A.D. {number} Dept.",
                         f"App. Div. {nth} Dep't", f"{nth} Dep't",
                         f"Appellate Division, {word} Department",
                         f"Supreme Court of New York, Appellate Division, {word} Department",
                         f"Supreme Court of the State of New York, Appellate Division, "
                         f"{word} Judicial Department",
                         f"Appellate Division of the Supreme Court of the State of New York, "
                         f"{word} Judicial Department"):  # fmt: skip
                yield form, "nyappdiv"
        if number <= 3:
            yield f"Wash. Ct. App. Div. {number}", "washctapp"
            yield f"Wash. App. Div. {number}", "washctapp"
        if number <= 2:
            yield f"Ariz. Ct. App. Div. {number}", "arizctapp"
            yield f"Ariz. App. Div. {number}", "arizctapp"
        yield f"Texas Court of Appeals, {word} District", "texapp"
        yield f"Court of Appeals of Texas, {word} District", "texapp"
    for side in "EWS":
        yield f"Mo. Ct. App. {side}.D.", "moctapp"
        yield f"Mo. App. {side}.D.", "moctapp"
    for city, stem in itertools.product(TEXAS_CITIES, ("Tex. App.", "Tex. Civ. App.")):
        yield f"{stem}—{city}", "texapp"
        yield f"Court of Appeals of Texas, {city}", "texapp"


def former_circuit_courts(courts: list[dict[str, Any]]) -> Iterator[tuple[str, str]]:
    """Yield (form, id) for the circuit courts abolished in 1911, parsed from their names."""
    names = {name: postal for postal, (_, name, _) in STATES.items()}
    pattern = re.compile(
        r"(?:U\.S\.|United States) Circuit Court for the (?:District of )?"
        r"(?:(Eastern|Western|Northern|Southern|Middle|Central) )?(?:District of )?(.+)"
    )
    for court in courts:
        match = pattern.fullmatch(court["name"].replace("Illnois", "Illinois"))
        if not (court["id"].startswith("circt") and match and match[2] in names):
            continue
        side, state = match[1] or "", match[2]
        letter = f"{side[0]}.D." if side else "D."
        abbreviation = STATES[names[state]][0]
        joined = re.match(r"(?:[A-Z]\.)+$", abbreviation) is not None
        yield f"C.C.{letter}{'' if joined else ' '}{abbreviation}", court["id"]
        place = f"{side} District of {state}".strip()
        for nation in ("United States ", "U.S. ", ""):
            yield f"{nation}Circuit Court for the {place}", court["id"]
            yield f"{nation}Circuit Court, {place}", court["id"]
            yield f"{nation}Circuit Court, {letter} {state}", court["id"]


def expand(pattern: str, limit: int = 600) -> list[str]:
    """List every string a finite regular expression matches, or [] if there are too many."""
    # The parser moved inside the standard library but has kept this tree format since 3.11.
    code: Any = importlib.import_module("re._constants")
    parser: Any = importlib.import_module("re._parser")

    def join(items: Iterable[Any]) -> list[str]:
        found = [""]
        for item in items:
            choices = one(item)
            found = [a + b for a in found for b in choices]
            if len(found) > limit:
                raise OverflowError
        return found

    def one(item: Any) -> list[str]:
        kind, value = item
        if kind is code.LITERAL:
            return [chr(value)]
        if kind is code.AT:
            return [""]
        if kind is code.SUBPATTERN:
            return join(value[3])
        if kind is code.BRANCH:
            return [text for branch in value[1] for text in join(branch)]
        if kind is code.IN:
            options = []
            for sub, arg in value:
                if sub is code.LITERAL:
                    options.append(chr(arg))
                elif sub is code.RANGE and arg[1] - arg[0] < 10:
                    options += map(chr, range(arg[0], arg[1] + 1))
                elif sub is code.CATEGORY and arg is code.CATEGORY_SPACE:
                    options.append(" ")
                else:
                    raise OverflowError
            return options
        if kind is code.MAX_REPEAT and value[1] <= 3:
            return [t for n in range(value[0], value[1] + 1) for t in join(list(value[2]) * n)]
        raise OverflowError

    try:
        return join(parser.parse(pattern))
    except OverflowError:
        return []


def render_patterns(folder: Path, courts: list[dict[str, Any]]) -> Iterator[tuple[str, str]]:
    """Yield (form, id) for the finite courts-db patterns, with their variables filled in."""
    variables: dict[str, str] = json.loads((folder / "variables.json").read_text("utf-8"))
    for path in (folder / "places").glob("*.txt"):
        variables[path.stem] = "(" + "|".join(path.read_text("utf-8").splitlines()) + ")"
    name = re.compile(r"\$\{(\w+)\}")
    useful = re.compile(r"(?i)court|\bct\b|circuit|panel|board|tribunal|commission|session|term")
    for court in courts:
        for pattern in court.get("regex") or []:
            missing = False
            for _ in range(6):
                if not name.search(pattern):
                    break
                missing |= any(key not in variables for key in name.findall(pattern))
                pattern = name.sub(lambda m: variables.get(m[1], ""), pattern)
            if missing:
                continue
            for text in expand(pattern):
                text = re.sub(r"\s+", " ", text).strip(" ,")
                if useful.search(text) and len(text) > 8:
                    yield text, court["id"]


def court_level(court: dict[str, Any]) -> str:
    """Reduce the courts-db type and level to one of five words."""
    kind, level = court.get("type") or "", court.get("level") or ""
    if court["id"] in TOP_COURTS or court["id"] == "scotus":
        return "supreme"
    if level == "colr" and court["system"] == "state":
        return "supreme"
    if court["id"].startswith("bap"):
        return "appellate"
    if kind == "bankruptcy":
        return "bankruptcy"
    if court["id"].startswith("circt") or kind == "trial" or level in ("gjc", "ljc"):
        return "special" if kind == "special" else "trial"
    if kind == "appellate" or level == "iac":
        return "appellate"
    return "special"


def court_rows(folder: Path) -> tuple[list[tuple[str, ...]], dict[str, str], Counter[str]]:
    """Return the court table, a key-to-id map of its forms, and build statistics."""
    courts = [
        court
        for court in json.loads((folder / "courts.json").read_text("utf-8"))
        if court["system"] != "international"
    ]
    by_id = {court["id"]: court for court in courts}
    regions = {name: postal for postal, (_, name, _) in STATES.items()}
    regions |= {"Washington D.C.": "dc", "Puerto Rico ": "pr"}
    # Sources in falling order of trust: the first one that claims a key keeps it.
    layers: list[list[tuple[str, str]]] = [[], [], [], [], []]
    districts = 0
    for postal, sides in DISTRICTS.items():
        for side in sides or [""]:
            court_id = DISTRICT_ID.get(f"{postal}{side}d", f"{postal}{side}d")
            layers[0] += [(form, court_id) for form in district_forms(side, postal, False)]
            districts += 1
            court_id = BANKRUPTCY_ID.get(f"{postal}{side}b", f"{postal}{side}b")
            if court_id in by_id:
                layers[0] += [(form, court_id) for form in district_forms(side, postal, True)]
    assert districts == 94, districts
    for number in range(1, 12):
        layers[0] += [(form, f"ca{number}") for form in circuit_forms(number, False)]
        if f"bap{number}" in by_id:
            layers[0] += [(form, f"bap{number}") for form in circuit_forms(number, True)]
    for court_id, forms in SPECIAL_FEDERAL.items():
        layers[0] += [(form, court_id) for form in forms]
    for postal, entries in STATE_COURTS.items():
        for court_id, shorts, kinds in entries:
            layers[0] += [(form, court_id) for form in state_forms(postal, shorts, kinds)]
    for form, court_id in divided_appeals():
        layers[0].append((form, court_id))
    for (side, postal), court_id in FORMER.items():
        layers[1] += [(form, court_id) for form in district_forms(side, postal, False)]
    layers[1] += former_circuit_courts(courts)
    for court in courts:
        if court.get("citation_string"):
            layers[2].append((court["citation_string"].strip(), court["id"]))
        layers[3].append((re.sub(r"\s+", " ", court["name"]).strip(), court["id"]))
    layers[4] += render_patterns(folder, courts)

    owner: dict[str, str] = {}
    kept: dict[str, tuple[str, str]] = {}
    stats: Counter[str] = Counter()
    clashes = []
    for depth, layer in enumerate(layers):
        claims: dict[str, dict[str, str]] = defaultdict(dict)
        for form, court_id in layer:
            assert court_id in by_id, (form, court_id)
            claims[court_key(form)].setdefault(court_id, form)
        for key, ids in claims.items():
            if key in owner or not key:
                continue
            if len(ids) > 1:
                stats[f"ambiguous form dropped, layer {depth}"] += 1
                if depth == 0:
                    clashes.append(ids)
                continue
            court_id, form = next(iter(ids.items()))
            owner[key] = court_id
            kept[key] = (form, court_id)
            stats[f"forms, layer {depth}"] += 1
        if depth == 4:
            # "Franklin County Court of Common Pleas" sits in Ohio and in Pennsylvania.
            for key, ids in claims.items():
                if "county" in key and key in kept and set(ids) - {owner[key]}:
                    del kept[key], owner[key]
                    stats["county form shared by two states dropped"] += 1
    if clashes:
        raise ValueError(f"generated forms claimed by two courts: {clashes}")
    rows: list[tuple[str, ...]] = []
    for form, court_id in kept.values():
        court = by_id[court_id]
        region = regions.get(court.get("location") or "", "")
        local = court["system"] != "federal" and court["system"] != "tribal" and region
        starts = [year(span.get("start")) for span in court["dates"]]
        ends = [year(span.get("end")) for span in court["dates"]]
        rows.append((form, court_id, re.sub(r"\s+", " ", court["name"]).strip(),
                     f"us-{region}" if local else "us", court_level(court),
                     starts[0] if starts else "", ends[-1] if ends else ""))  # fmt: skip
    return rows, owner, stats


def validate_courts(folder: Path, owner: dict[str, str]) -> Counter[str]:
    """Count how many courts-db example strings resolve to their own court."""
    score: Counter[str] = Counter()
    for court in json.loads((folder / "courts.json").read_text("utf-8")):
        group = "federal" if court["system"] == "federal" else "other"
        for example in court.get("examples") or []:
            found = owner.get(court_key(example))
            result = "right" if found == court["id"] else "wrong" if found else "missing"
            score[f"{group} {result}"] += 1
    return score


# --------------------------------------------------------------------- reporter -> court


def fetch_json(path: str, cache: Path) -> Any:
    """Return a static.case.law JSON file, keeping a copy in ``cache``."""
    target = cache / path.replace("/", "_")
    if not target.exists():
        request = urllib.request.Request(CAP + path, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())
    return json.loads(target.read_bytes())


def sample_reporter(slug: str, cache: Path) -> dict[str, int]:
    """Count deciding courts in up to five volumes spread over one CAP reporter."""
    summary = cache / f"courts_{slug}.json"
    if not summary.exists():
        folders = sorted((v["volume_folder"] for v in fetch_json(f"{slug}/VolumesMetadata.json",
                                                                 cache)),
                         key=lambda name: (len(name), name))  # fmt: skip
        last = len(folders) - 1
        counts: Counter[str] = Counter()
        for folder in sorted({folders[last * part // 4] for part in range(5)}):
            path = f"{slug}/{folder}/CasesMetadata.json"
            counts.update(c["court"]["name_abbreviation"] for c in fetch_json(path, cache))
            (cache / path.replace("/", "_")).unlink()
        summary.write_text(json.dumps(counts, sort_keys=True))
    found: dict[str, int] = json.loads(summary.read_text())
    return found


def reporter_court_rows(
    editions: set[tuple[str, str]], forms: list[tuple[str, ...]], owner: dict[str, str], cache: Path
) -> tuple[list[tuple[str, ...]], list[str]]:
    """Return (edition, root, court id, share) rows and the CAP courts without an id."""
    by_edition: dict[str, set[tuple[str, str]]] = defaultdict(set)
    by_form: dict[str, set[tuple[str, str]]] = defaultdict(set)
    codes = {}
    for form, edition, root, kind, _, _, code, _ in forms:
        if kind == "neutral" and edition == "Ohio":
            continue  # 2010-Ohio-123 numbers the opinions of every court of the state.
        by_form[re.sub(r"\s", "", form)].add((edition, root))
        by_edition[re.sub(r"\s", "", edition)].add((edition, root))
        codes[root] = code
    reporters = fetch_json("ReportersMetadata.json", cache)
    with ThreadPoolExecutor(4) as pool:
        samples = list(pool.map(lambda r: sample_reporter(r["slug"], cache), reporters))
    names = [re.sub(r"\s", "", reporter["short_name"]) for reporter in reporters]
    exact = {pair for name in names for pair in by_edition.get(name, ())}
    postal_of = {row[0]: postal for postal, group in STATE_COURTS.items() for row in group}
    rows: dict[tuple[str, str], tuple[str, str]] = {}
    unknown = []
    for name, counts in zip(names, samples, strict=True):
        totals: Counter[str] = Counter()
        for court, number in counts.items():
            totals[CAP_COURTS.get(court) or owner.get(court_key(court)) or f"? {court}"] += number
        if not totals:
            continue
        found = by_edition.get(name) or by_form.get(name, set()) - exact
        court_id, top = totals.most_common(1)[0]
        for edition, root in found:
            wanted = CONVENTION.get(edition)
            best, count = (wanted, totals[wanted]) if wanted else (court_id, top)
            # An abbreviation shared by several reporters: keep those of the court's own state.
            local = f"us:{postal_of.get(best, '?')}"
            if len(found) > 1 and local not in re.split(r"[;|]", codes[root]):
                continue
            if wanted or count / totals.total() >= 0.9:
                if best.startswith("?"):
                    unknown.append(f"{edition}: {best[2:]}")
                else:
                    rows[edition, root] = (best, f"{count / totals.total():.2f}")
    seen = {edition for edition, _ in rows}
    for edition, court_id in CONVENTION.items():
        roots = sorted(root for name, root in editions if name == edition)
        if edition not in seen and roots:
            neutral = [r[2] for r in forms if r[1] == edition and r[3] == "neutral"]
            rows[edition, (neutral or roots)[0]] = (court_id, "")
    return [(*key, *value) for key, value in rows.items()], unknown


def main() -> None:
    """Build all tables and print what was made."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    licences = args.out / "licenses"
    licences.mkdir(parents=True, exist_ok=True)
    for package in ("reporters_db", "courts_db"):
        info = next(args.site_packages.glob(f"{package}-*.dist-info"))
        shutil.copyfile(info / "licenses" / "LICENSE", licences / f"{package}-LICENSE.txt")
        print("source", info.name.removesuffix(".dist-info"))

    forms, editions = reporter_rows(args.site_packages / "reporters_db" / "data")
    print("reporters", write_gz(args.out / "reporters.tsv.gz", forms), "rows")
    print("  flags", dict(Counter(flag for row in forms for flag in row[7].split(","))))

    folder = args.site_packages / "courts_db" / "data"
    rows, owner, stats = court_rows(folder)
    print("courts", write_gz(args.out / "courts.tsv.gz", rows), "rows,",
          len({row[1] for row in rows}), "courts")  # fmt: skip
    print("  ", dict(stats))
    print("  examples", dict(validate_courts(folder, owner)))

    links, unknown = reporter_court_rows(editions, forms, owner, args.cache)
    lines = sorted("\t".join(row) for row in links)
    (args.out / "reporter_court.tsv").write_text("\n".join(lines) + "\n", "utf-8")
    print("reporter_court", len(lines), "rows; courts without an id:", "; ".join(unknown))


if __name__ == "__main__":
    main()
