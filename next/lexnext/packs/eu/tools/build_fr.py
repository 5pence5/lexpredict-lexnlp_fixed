# ruff: noqa: E501, RUF001
#!/usr/bin/env python3
"""Rebuild data/laws/fr.tsv from the LEGI and court databases that DILA publishes.

    python3 -I tools/build_fr.py read LEGI.tar.gz legi.tsv          # one line for each text of LEGI, about 10 minutes
    python3 -I tools/build_fr.py cited legi.tsv cited.tsv CASS.tar.gz ...   # count the Acts that courts cite
    python3 -I tools/build_fr.py write legi.tsv cited.tsv           # write data/laws/fr.tsv
    python3 -I tools/build_fr.py names names.tsv CASS.tar.gz ...    # words of company names, for `name_words` in fr.toml
    python3 -I tools/build_fr.py usual usual.tsv CASS.tar.gz ...    # Acts that a date alone means, for `[usual]` in fr.toml

Both last lists are for a person to choose from: verbs and lawyers' words are taken out by hand.

The archives are ``Freemium_<base>_global_<date>.tar.gz`` under https://echanges.dila.gouv.fr/OPENDATA/<BASE>/.
Standard library only. SOURCES-fr.md names the files used last and their licence.
The archives are read as data and never unpacked.
"""

from __future__ import annotations

import html
import re
import sys
import tarfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "laws" / "fr.tsv"
FIELDS = ("ID", "NATURE", "NUM", "ETAT", "DATE_TEXTE", "TITRE", "TITREFULL", "CID")
RANKS = {
    "LOI": "loi", "LOI_ORGANIQUE": "loi", "LOI_CONSTIT": "loi", "LOI_PROGRAMME": "loi",
    "ORDONNANCE": "ordonnance", "DECRET_LOI": "decret-loi", "DECRET": "decret",
}  # fmt: skip
WORDS = {"loi": "loi", "ordonnance": "ordonnance", "decret-loi": "décret-loi", "decret": "décret"}
MIN_CITED = 3
"""A decree is listed when at least so many decisions cite it. Acts and ordinances are all listed."""

# How lawyers shorten the names of codes. The second list needs a provision beside it.
CODES: dict[str, tuple[list[str], list[str]]] = {
    "action-sociale-et-des-familles": (["CASF"], []),
    "assurances": (["C. assur.", "C. ass."], []),
    "aviation-civile": (["C. aviation"], []),
    "civil": (["C. civ.", "Code Napoléon"], ["CC"]),
    "cinema-et-de-l-image-animee": ([], []),
    "commande-publique": ([], ["CCP"]),
    "commerce": (["C. com."], []),
    "commerce-ancien": (["ancien code de commerce"], []),
    "communes": (["C. communes"], []),
    "consommation": (["C. consom.", "C. conso.", "C. consomm."], []),
    "construction-et-de-l-habitation": (["CCH", "code de la construction"], []),
    "defense": (["C. défense"], []),
    "domaine-de-l-etat": (["code du domaine de l'État"], []),
    "juridictions-financieres": (["CJF", "C. jur. fin."], []),
    "livre-des-procedures-fiscales": (["LPF", "L. proc. fisc."], []),
    "minier": (["C. minier"], []),
    "rural-ancien": (["ancien code rural"], []),
    "marches-publics": (["Code des marchés publics", "nouveau code des marchés publics"], ["CMP"]),
    "douanes": (["C. douanes", "C. douan."], []),
    "education": (["C. éduc."], []),
    "electoral": (["C. élect."], []),
    "energie": (["C. énergie"], []),
    "entree-et-du-sejour-des-etrangers-et-du-droit-d-asile": (
        [
            "CESEDA",
            "code de l'entrée et de séjour des étrangers et du droit d'asile",
            "code de l'entrée et du séjour des étrangers en France et du droit d'asile",
        ],
        [],
    ),
    "environnement": (["C. env.", "C. envir."], []),
    "expropriation-pour-cause-d-utilite-publique": (["C. expr.", "code de l'expropriation"], []),
    "forestier": (["C. for."], []),
    "general-de-la-fonction-publique": (["CGFP"], []),
    "general-de-la-propriete-des-personnes-publiques": (["CGPPP", "CG3P"], []),
    "general-des-collectivites-territoriales": (["CGCT"], []),
    "general-des-impots": (["CGI"], []),
    "impositions-sur-les-biens-et-services": (["CIBS"], []),
    "justice-administrative": (["CJA"], []),
    "justice-militaire": ([], ["CJM"]),
    "justice-penale-des-mineurs": (["CJPM"], []),
    "monetaire-et-financier": (["CMF", "C. mon. fin.", "C. monét. fin."], []),
    "mutualite": (["C. mut."], []),
    "organisation-judiciaire": (["COJ", "C. org. jud."], []),
    "patrimoine": (["C. patr."], []),
    "penal": (["C. pén.", "nouveau code pénal"], ["CP"]),
    "penal-ancien": (["ancien code pénal"], []),
    "penitentiaire": (["C. pénit."], []),
    "pensions-civiles-et-militaires-de-retraite": (
        ["CPCMR", "code des pensions civiles et militaires"],
        [],
    ),
    "pensions-militaires-d-invalidite-et-des-victimes-de-guerre": (
        [
            "CPMIVG",
            "code des pensions militaires d'invalidité",
            "code des pensions militaires d'invalidité et des victimes de la guerre",
        ],
        [],
    ),
    "postes-et-des-communications-electroniques": (
        [
            "CPCE",
            "code des postes et télécommunications",
            "code des postes et des télécommunications",
        ],
        [],
    ),
    "procedure-civile": (
        ["CPC", "NCPC", "C. pr. civ.", "C. proc. civ.", "nouveau code de procédure civile"],
        [],
    ),
    "procedure-civile-1807": (["ancien code de procédure civile"], []),
    "procedure-penale": (["CPP", "C. pr. pén.", "C. proc. pén."], []),
    "procedures-civiles-d-execution": (["C. pr. civ. exéc.", "C. proc. civ. exéc."], ["CPCE"]),
    "propriete-intellectuelle": (["CPI", "C. propr. intell."], []),
    "recherche": (["C. rech."], []),
    "relations-entre-le-public-et-l-administration": (["CRPA"], []),
    "route": (["C. route"], []),
    "route-ancien": (["ancien code de la route"], []),
    "rural-et-de-la-peche-maritime": (["C. rur.", "code rural", "CRPM"], []),
    "sante-publique": (["CSP", "C. santé publ."], []),
    "securite-interieure": ([], ["CSI"]),
    "securite-sociale": (["C. séc. soc.", "C. sécu. soc."], ["CSS"]),
    "service-national": ([], []),
    "sport": (["C. sport"], []),
    "tourisme": (["C. tourisme"], []),
    "transports": (["C. transports", "C. transp."], []),
    "travail": (["C. trav."], []),
    "urbanisme": (["C. urb."], []),
    "voirie-routiere": (["C. voirie routière"], []),
}

# Names in common use. The archives decide which of them are kept.
POPULAR: dict[str, tuple[list[str], list[str]]] = {
    "loi/78-17": (
        [
            "loi informatique et libertés",
            "loi Informatique et Libertés",
            "loi « Informatique et Libertés »",
            "loi « informatique et libertés »",
            "loi CNIL",
        ],
        ["LIL"],
    ),
    "loi/70-9": (["loi Hoguet"], []),
    "loi/89-1008": (["loi Doubin"], []),
    "loi/64-696": (["loi Verdeille"], []),
    "loi/1881-07-29": (["loi sur la liberté de la presse"], []),
    "loi/78-753": (["loi CADA"], []),
    "loi/85-677": (["loi Badinter"], []),
    "loi/94-665": (["loi Toubon"], []),
    "loi/75-1334": (["loi sur la sous-traitance", "loi relative à la sous-traitance"], []),
    "loi/89-462": (["loi Mermaz", "loi Mermaz-Malandain"], []),
    "loi/86-1290": (["loi Méhaignerie"], []),
    "loi/82-526": (["loi Quilliot"], []),
    "loi/65-557": (["loi sur la copropriété"], []),
    "loi/2000-1208": (["loi SRU"], []),
    "loi/2014-366": (["loi ALUR", "loi Alur"], []),
    "loi/2018-1021": (["loi ELAN", "loi Elan"], []),
    "loi/2015-990": (["loi Macron"], []),
    "loi/2016-1088": (["loi Travail", "loi El Khomri"], []),
    "loi/2016-1691": (["loi Sapin II", "loi Sapin 2"], []),
    "loi/93-122": (["loi Sapin"], []),
    "loi/2014-344": (["loi Hamon"], []),
    "loi/2008-776": (["loi LME"], ["LME"]),
    "loi/2004-575": (["loi pour la confiance dans l'économie numérique", "loi LCEN"], ["LCEN"]),
    "loi/79-596": (["loi Scrivener"], []),
    "loi/78-22": (["loi Scrivener"], []),
    "loi/89-1010": (["loi Neiertz"], []),
    "loi/98-461": (["loi Aubry I"], []),
    "loi/2000-37": (["loi Aubry II", "loi Aubry 2"], []),
    "loi/91-647": (["loi sur l'aide juridictionnelle", "loi relative à l'aide juridique"], []),
    "loi/2005-845": (["loi de sauvegarde des entreprises"], []),
    "loi/2002-303": (["loi Kouchner"], []),
    "loi/85-660": (["loi Rilhac"], []),
    "loi/84-148": ([], []),
    "loi/83-634": (["loi Le Pors", "statut général des fonctionnaires"], []),
    "loi/84-16": ([], []),
    "loi/2004-204": (["loi Perben II"], []),
    "loi/2000-647": (["loi Fauchon"], []),
    "loi/2005-102": (["loi handicap"], []),
    "loi/2013-504": (
        ["loi de sécurisation de l'emploi", "loi relative à la sécurisation de l'emploi"],
        [],
    ),
    "loi/2015-994": (["loi Rebsamen"], []),
    "loi/2018-771": (["loi Avenir professionnel", "loi « Avenir professionnel »"], []),
    "loi/2018-670": ([], []),
    "loi/2017-399": (["loi sur le devoir de vigilance", "loi relative au devoir de vigilance"], []),
    "loi/2015-912": (["loi relative au renseignement"], []),
    "loi/2019-222": (
        [
            "loi de programmation et de réforme pour la justice",
            "loi de programmation 2018-2022 et de réforme pour la justice",
        ],
        [],
    ),
    "loi/2019-486": (["loi PACTE", "loi Pacte"], []),
    "loi/2019-1428": (["loi d'orientation des mobilités"], []),
    "loi/2021-1104": (["loi Climat et résilience", "loi climat et résilience"], []),
    "loi/2019-744": (["loi Soilihi"], []),
    "loi/2017-86": (
        ["loi Egalité et citoyenneté", "loi relative à l'égalité et à la citoyenneté"],
        [],
    ),
    "loi/2009-323": (["loi Boutin"], []),
    "loi/2006-872": (["loi ENL"], []),
    "loi/2009-879": (["loi HPST"], []),
    "loi/86-2": (["loi Littoral", "loi littoral"], []),
    "loi/85-30": (["loi Montagne", "loi montagne"], []),
    "loi/75-17": (["loi Veil"], []),
    "loi/2003-706": (["loi de sécurité financière"], []),
    "loi/2001-420": (["loi NRE"], []),
    "loi/2001-1168": (["loi MURCEF", "loi Murcef"], []),
    "loi/2008-1249": (["loi TEPA"], []),
    "loi/2007-1223": (["loi TEPA"], []),
    "loi/2022-172": ([], []),
    "loi/2022-1158": ([], []),
    "loi/90-615": (["loi Gayssot"], []),
    "loi/91-32": (["loi Evin", "loi Évin"], []),
    "loi/89-1009": (["loi Evin", "loi Évin"], []),
    "loi/87-588": (["loi Seguin", "loi Séguin"], []),
    "loi/2010-788": (["loi Grenelle II"], []),
    "loi/2010-737": (["loi Lagarde"], []),
    "loi/2015-1779": (["loi Pinel"], []),
    "loi/2014-626": (["loi Pinel"], []),
    "loi/2016-1547": (["loi de modernisation de la justice du XXIe siècle", "loi J21"], []),
    "loi/2018-493": (["loi relative à la protection des données personnelles"], []),
    "ordonnance/58-1067": (["ordonnance portant loi organique sur le Conseil constitutionnel"], []),
    "ordonnance/2016-131": ([], []),
    "ordonnance/45-2658": ([], []),
    "ordonnance/45-174": (["ordonnance relative à l'enfance délinquante"], []),
    "decret/67-236": ([], []),
    "decret/2020-1717": ([], []),
}
"""The job "cited" says how many decisions write each name beside the number or date of its Act.
Names known to stand for several Acts (Aubry, Chatel, Dutreil) are not listed. Those that turn out to, and names seen beside no Act, are dropped by "write"."""

RENAMED = {
    "rural": "rural-et-de-la-peche-maritime",
    "pensions-militaires-d-invalidite-et-des-victimes-de-la-guerre": "pensions-militaires-d-invalidite-et-des-victimes-de-guerre",
}
"""Codes that go on under a new name."""

PRESS_ACT = "LEGITEXT000006070722"
"""29 July 1881 has an unnumbered budget Act as well. The citations mean the one on the press."""

# Texts of constitutional rank, by their number in LEGI
BASIC: dict[str, tuple[str, list[str], list[str]]] = {
    "LEGITEXT000006071194": (
        "frleg:constitution",
        ["Constitution", "Constitution du 4 octobre 1958", "Constitution française", "Constitution de 1958", "Constitution de la République française"],
        [],
    ),
    "LEGITEXT000006071192": (
        "frleg:ddhc",
        [
            "Déclaration des droits de l'homme et du citoyen", "Déclaration des droits de l'homme et du citoyen de 1789",
            "Déclaration des droits de l'homme et du citoyen du 26 août 1789", "Déclaration de 1789", "Déclaration du 26 août 1789", "DDHC",
        ],
        [],
    ),
    "LEGITEXT000006071193": (
        "frleg:constitution/1946",
        [
            "Constitution du 27 octobre 1946", "Constitution de 1946", "Préambule de la Constitution du 27 octobre 1946",
            "Préambule de la Constitution de 1946", "Préambule de 1946",
        ],
        [],
    ),
    "LEGITEXT000006071195": ("frleg:constitution/1848", ["Constitution du 4 novembre 1848"], []),
    "LEGITEXT000006051372": ("frleg:charte-environnement", ["Charte de l'environnement", "Charte de l'environnement de 2004"], []),
}  # fmt: skip


# ------------------------------------------------------------------ reading the archives


def texts(path: str, wanted: str) -> Iterator[tuple[str, str]]:
    """Yield the name and the content of each XML file whose path holds ``wanted``."""
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            if member.isfile() and wanted in member.name and member.name.endswith(".xml"):
                file = archive.extractfile(member)
                if file is not None:
                    yield member.name, file.read(2_000_000).decode("utf-8", "replace")
            archive.members = []  # type: ignore[attr-defined]  # keeps memory flat


def plain(text: str) -> str:
    """Undo entities, which LEGI writes twice in places, and even out the white space."""
    return " ".join(html.unescape(html.unescape(text)).replace("\u200e", "").split())


def read(archive: str, out: str) -> None:
    """Write one line for each text of LEGI."""
    with open(out, "w", encoding="utf-8") as file:
        print(*FIELDS, sep="\t", file=file)
        for _, xml in texts(archive, "/texte/version/"):
            found = (re.search(rf"<{f}>(.*?)</{f}>", xml, re.DOTALL) for f in FIELDS)
            print(*(plain(m[1]) if m else "" for m in found), sep="\t", file=file)


def table(path: str) -> list[dict[str, str]]:
    """Read back what ``read`` wrote."""
    head, *lines = Path(path).read_text(encoding="utf-8").split("\n")
    return [dict(zip(head.split("\t"), line.split("\t"), strict=True)) for line in lines if line]


CITED = re.compile(
    r"\b(loi(?: organique| constitutionnelle)?|ordonnance|d[ée]cret)s? (?:modifiée? )?n ?[°o] ?(\d{2,4}-\d{1,5})(?!\d)",
    re.IGNORECASE,
)


def cited(legi: str, out: str, *archives: str) -> None:
    """Count in how many decisions each Act is cited by its number."""
    counts: Counter[str] = Counter()
    days = {
        f"{RANKS[row['NATURE']]}/{row['NUM']}": row["DATE_TEXTE"]
        for row in table(legi)
        if row["NATURE"] in RANKS
    }
    names = []
    for key, pair in POPULAR.items():
        number = re.escape(key.split("/")[1])
        beside = (
            re.compile(rf"(?<!\d)(?:{number}(?!\d)|{french_date(days[key])})")
            if key in days
            else re.compile("(?!)")
        )
        names += [(key, name, name.casefold(), beside) for name in pair[0] + pair[1]]
    for archive in archives:
        for _, xml in texts(archive, "/"):
            body = plain(re.sub(r"<[^>]+>", "", xml[max(0, xml.find("<BLOC_TEXTUEL>")) :]))
            counts.update(
                {f"{slug(rank.split()[0])}/{number}" for rank, number in CITED.findall(body)}
            )
            body = body.casefold()
            for key, name, folded, beside in names:
                at = body.find(folded)
                if at >= 0 and beside.search(body[max(0, at - 160) : at + len(name) + 80]):
                    counts[f"{key}={name}"] += 1
    lines = [f"{key}\t{n}" for key, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ writing the table


def slug(text: str) -> str:
    """Lower case, no accents, words joined by hyphens."""
    text = unicodedata.normalize("NFKD", text.casefold().replace("œ", "oe").replace("æ", "ae"))
    return "-".join(
        re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c)))
    )


def bare(text: str) -> str:
    """Drop the accents, as headings and old decisions do: "code de procedure civile"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def french_date(iso: str) -> str:
    """2016-02-01 gives "1er février 2016"."""
    months = [
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
    ]
    year, month, day = iso.split("-")
    return f"{'1er' if day == '01' else int(day)} {months[int(month) - 1]} {year}"


def code_key(row: dict[str, str]) -> str:
    """Name a code by the words after "code", without the first "de", "du", "des" or "de la"."""
    words = re.sub(
        r"^code (?:de la |de l['’]|du |des |de |d['’])?",
        "",
        row["TITREFULL"].rstrip("."),
        flags=re.IGNORECASE,
    )
    words = re.sub(r"\((?:nouveau|partie [^)]*|édition \d+)\)", "", words)
    return RENAMED.get(slug(words), slug(words))


def code_rows(rows: list[dict[str, str]]) -> Iterator[tuple[str, ...]]:
    """One line for each code, in force or repealed."""
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if ", annexe" not in row["TITREFULL"]:  # the annexes of the tax code are provisions of it
            groups[code_key(row)].append(row)
    unknown = sorted(set(CODES) - set(groups))
    if unknown:
        print("no such code:", *unknown, file=sys.stderr)
    for key, same in sorted(groups.items()):
        same.sort(
            key=lambda r: (r["ETAT"] != "VIGUEUR", "(nouveau)" not in r["TITREFULL"], r["ID"])
        )
        row = same[0]
        title = row["TITREFULL"].rstrip(".")
        names, unsure = CODES.get(key, ([], []))
        plain_title = re.sub(r" \((?:nouveau|partie [^)]*)\)", "", title)
        own = [] if "(" in plain_title else [plain_title]
        yield (
            f"frleg:code/{key}", title, "|".join(dict.fromkeys([*own, *names, *map(bare, own + names)])), "|".join(unsure),
            f"https://www.legifrance.gouv.fr/codes/texte_lc/{row['ID']}", "", "", "",
        )  # fmt: skip


def act_rows(rows: list[dict[str, str]], counts: dict[str, int]) -> Iterator[tuple[str, ...]]:
    """One line for each Act, ordinance and decree-law, and for each decree that courts cite."""
    best: dict[str, dict[str, str]] = {}
    dates: dict[str, set[str]] = defaultdict(set)
    for row in sorted(rows, key=lambda r: (r["ID"] != PRESS_ACT, r["ETAT"] != "VIGUEUR", r["ID"])):
        rank, date = RANKS[row["NATURE"]], row["DATE_TEXTE"]
        number = row["NUM"].replace(" ", "")
        if number and not re.fullmatch(r"\d{2,4}-\d{1,5}", number):
            number = ""
        if not re.fullmatch(r"(?:1[5-9]|20)\d\d-\d\d-\d\d", date):
            continue
        key = f"{rank}/{number or date}"
        dates[f"{rank}/{date}"].add(key)
        best.setdefault(key, row)
    missing = sorted(set(POPULAR) - set(best))
    if missing:
        print("no such Act:", *missing, file=sys.stderr)
    seen = Counter(
        name
        for key, pair in POPULAR.items()
        for name in pair[0] + pair[1]
        if counts.get(f"{key}={name}", 0)
    )
    twice = {name for name, n in seen.items() if n > 1}
    print(
        "popular names kept:",
        len(seen) - len(twice),
        "standing for two Acts:",
        *sorted(twice),
        file=sys.stderr,
    )
    shared = {day for day, keys in dates.items() if len(keys) > 1 and day.split("/")[0] != "decret"}
    for key, row in sorted(best.items()):
        rank, _, number = key.partition("/")
        date = row["DATE_TEXTE"]
        names, unsure = (
            [n for n in known if counts.get(f"{key}={n}", 0) and n not in twice]
            for known in POPULAR.get(key, ([], []))
        )
        if rank == "decret" and counts.get(key, 0) < MIN_CITED and not names:
            continue
        day = f"{rank}/{date}"
        title = re.sub(r"\s*\(\d\)\.?$", "", row["TITREFULL"] or row["TITRE"]).strip(" .")
        title = re.sub(r"n° ?(?=\d)", "n° ", title)
        way = f"frleg:{day}" if rank != "decret" and number != date else ""
        unsure = list(unsure)
        if rank == "ordonnance" and dates[day] == {key} and number != date:
            unsure.append(f"ordonnance du {french_date(date)}")
        identifier = row["CID"] if row["CID"].startswith("JORFTEXT") else row["ID"]
        yield (
            f"frleg:{key}", title[:300], "|".join(names), "|".join(unsure),
            f"https://www.legifrance.gouv.fr/loda/id/{identifier}", date, "", way,
        )  # fmt: skip
    for day in sorted(shared - set(best)):
        # "the Act of 10 July 1991" may be any of three. The date is then the identifier.
        rank, _, date = day.partition("/")
        yield (
            f"frleg:{day}",
            f"{WORDS[rank].capitalize()} du {french_date(date)}",
            "",
            "",
            "",
            date,
            "",
            f"frleg:{day}",
        )


def write(legi: str, counted: str) -> None:
    """Write data/laws/fr.tsv."""
    rows = table(legi)
    counts = {
        k: int(n)
        for k, n in (
            line.split("\t") for line in Path(counted).read_text(encoding="utf-8").splitlines()
        )
    }
    out: list[tuple[str, ...]] = [
        ("id", "title", "names", "ambiguous", "url", "date", "eli", "cited")
    ]
    for row in rows:
        if row["ID"] in BASIC:
            work, names, unsure = BASIC[row["ID"]]
            url = f"https://www.legifrance.gouv.fr/loda/id/{row['ID']}"
            title = names[0] if work.endswith("environnement") else row["TITREFULL"].rstrip(".")
            out.append((work, title, "|".join(names), "|".join(unsure), url, "", "", ""))
    out += code_rows([r for r in rows if r["NATURE"] == "CODE"])
    out += act_rows([r for r in rows if r["NATURE"] in RANKS], counts)
    OUT.write_text(
        "\n".join("\t".join(cell.replace("\t", " ") for cell in line) for line in out) + "\n",
        encoding="utf-8",
    )
    print(f"{OUT.name}: {len(out) - 1} laws, {OUT.stat().st_size:,} bytes")


# ------------------------------------------------------------------ lists for fr.toml

NAME = re.compile(r"\b[Ss]ociétés? (?:[A-ZÀ-Þ][\w'’&.-]* ){1,3}([a-zà-ÿ][a-zà-ÿ'’-]{2,})")
CAPITALS = re.compile(r"\b[Ss]ociétés? ((?:[A-ZÀ-Þ][\w'’&.-]* ?){2,5})")
DATED = re.compile(
    r"\b(loi|ordonnance|d[ée]cret)(?: organique)? (?:modifiée? )?n ?[°o] ?(\d{2,4}-\d{1,5}) "
    r"(?:modifiée? )?du (\d{1,2}(?:er)? [a-zéû]+ \d{4})",
    re.IGNORECASE,
)


def names(out: str, *archives: str) -> None:
    """List small words that follow "société Alfa", with how often they and their form in capitals occur."""
    small: Counter[str] = Counter()
    large: Counter[str] = Counter()
    for archive in archives:
        for _, xml in texts(archive, "/"):
            body = plain(re.sub(r"<[^>]+>", " ", xml))
            small.update(NAME.findall(body))
            large.update(w.casefold() for m in CAPITALS.findall(body) for w in m.split()[1:])
    lines = [f"{w}\t{n}\t{large[w]}" for w, n in small.most_common() if n > 1 and large[w] > 3]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")


def usual(out: str, *archives: str) -> None:
    """List, for each rank and date, the numbers that decisions give with it, most frequent first."""
    dates: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for archive in archives:
        for _, xml in texts(archive, "/"):
            for rank, number, day in set(DATED.findall(plain(re.sub(r"<[^>]+>", " ", xml)))):
                dates[f"{slug(rank)} du {day.lower()}"][number] += 1
    lines = []
    for date, numbers in dates.items():
        total = sum(numbers.values())
        number, n = numbers.most_common(1)[0]
        if len(numbers) > 1 and total >= 15 and n >= 0.9 * total:
            lines.append(f"{date}\t{number}\t{n}\t{total}")
    Path(out).write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    jobs: dict[str, Callable[..., None]] = {
        "read": read,
        "cited": cited,
        "write": write,
        "names": names,
        "usual": usual,
    }
    if len(sys.argv) < 4 or sys.argv[1] not in jobs:
        raise SystemExit(__doc__)
    jobs[sys.argv[1]](*sys.argv[2:])
