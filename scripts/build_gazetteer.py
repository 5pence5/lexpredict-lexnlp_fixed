"""
Build the word and place lists in ``lexnlp/extract/common/gazetteer``.

Inputs, downloaded by hand into one folder:

* ``cities15000.txt``, ``admin1CodesASCII.txt`` and ``countryInfo.txt`` from
  https://download.geonames.org/export/dump/ (CC BY 4.0)
* ``given.csv`` and ``family.csv``: name and number of people who bear it, from
  Wikidata's P735 and P734 statements (CC0)
* ``vocabulary.csv``: word, number of contracts that have it in lower case, and
  number of contracts that have it capitalised

    python scripts/build_gazetteer.py FOLDER
"""

import csv
import gzip
import re
import sys
import unicodedata
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "lexnlp" / "extract" / "common" / "gazetteer"
LATIN_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
MIN_GIVEN_COUNT = 15
MIN_FAMILY_COUNT = 25
MIN_WORD_DOCUMENTS = 3


def fold(text: str) -> str:
    """Lower-case a name and strip its accents."""
    text = text.replace("’", "'").replace("ß", "ss").replace("ø", "o").replace("Ø", "O").replace("ł", "l")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return text.lower()


def is_latin(text: str) -> bool:
    return all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in text)


def write(name: str, lines: list[str]) -> None:
    # a fixed time and no file name keep the archive identical between runs
    data = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=9, mtime=0)
    (TARGET / name).write_bytes(data)
    print(f"{name}: {len(lines)} lines, {len(data) // 1024} KB")


def names(path: Path, min_count: int) -> set[str]:
    found: dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) == 2 and row[1].isdigit() and LATIN_WORD.fullmatch(row[0]) and is_latin(row[0]):
                key = fold(row[0])
                found[key] = max(found.get(key, 0), int(row[1]))
    return {name for name, count in found.items() if count >= min_count and len(name) > 1}


def main(source: Path) -> None:
    given, family = names(source / "given.csv", MIN_GIVEN_COUNT), names(source / "family.csv", MIN_FAMILY_COUNT)
    write("given_names.txt.gz", sorted(given))
    write("family_names.txt.gz", sorted(family))

    common = []
    with (source / "vocabulary.csv").open(encoding="utf-8") as f:
        for word, lower, title in csv.reader(f):
            # "john" also turns up in lower case, in e-mail addresses and file names
            is_name = fold(word) in given or fold(word) in family
            if int(lower) >= MIN_WORD_DOCUMENTS and is_latin(word) and not (is_name and int(lower) < int(title) * 0.7):
                common.append(word)
    write("common_words.txt.gz", sorted(common))

    regions = []
    with (source / "admin1CodesASCII.txt").open(encoding="utf-8") as f:
        for code, name, _ascii, _id in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            regions.append("\t".join([name, *code.split(".", 1)]))
    write("regions.tsv.gz", sorted(regions))

    cities = []
    with (source / "cities15000.txt").open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if row[7] != "PPLX":  # parts of a city
                cities.append("\t".join([row[1], row[8], row[10], row[14]]))
    write("cities.tsv.gz", sorted(cities))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
