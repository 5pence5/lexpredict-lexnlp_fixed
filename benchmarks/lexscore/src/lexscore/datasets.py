"""Public legal datasets, downloaded on demand and checked by SHA-256.

No dataset text is stored in this repository.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import lzma
import os
import re
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from importlib import resources
from pathlib import Path

from .scoring import LOOSE_EDGES, WHITESPACE, Answer, Document, Span, lines_of

_HF = "https://huggingface.co/datasets"
_SENTENCES = f"{_HF}/rcds/MultiLegalSBD/resolve/990afcdbdacf55f5d39a3ff8ff3a497d5445d5a5/data"
_MAPA = f"{_HF}/joelniklaus/mapa/resolve/bbb2a0157b760465002fd12a61af81b475cd387a"
_LENER = "https://raw.githubusercontent.com/peluz/lener-br/master/leNER-Br"

#: File name in the cache -> (address, SHA-256).
FILES: dict[str, tuple[str, str]] = {
    "CUAD_v1.zip": (
        "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content",
        "88b694d99007d39777fa44cd72daf8297773d285dc3eab0091ba32078888d18e",
    ),
    "de_judgements_0.jsonl.xz": (
        f"{_SENTENCES}/de_judgements_0.jsonl.xz",
        "7bb9d1e890e192aef8573a81fe52aaab861a82c5315ffccad7a94965125c6ca1",
    ),
    "de_laws_0.jsonl.xz": (
        f"{_SENTENCES}/de_laws_0.jsonl.xz",
        "b60f3c36bb98192a76d141d17784ae9189098016e8784205f5bf6be9dd61578b",
    ),
    "en_judgements_0.jsonl.xz": (
        f"{_SENTENCES}/en_judgements_0.jsonl.xz",
        "b476c1ec539bebf8d0c019d8057929023007011151f3d90f2d056dda113a90a7",
    ),
    "en_judgements_1.jsonl.xz": (
        f"{_SENTENCES}/en_judgements_1.jsonl.xz",
        "ffd1a8a34064cae516fd44c9b3c7b8cdf13612ba09bd3c57dbeb623299364491",
    ),
    "en_judgements_2.jsonl.xz": (
        f"{_SENTENCES}/en_judgements_2.jsonl.xz",
        "4872018235b39e1eebb21d63c8b020ea764aaa6fda307f8e52683ce8eb2e9e7c",
    ),
    "en_judgements_3.jsonl.xz": (
        f"{_SENTENCES}/en_judgements_3.jsonl.xz",
        "2ea8bee62aa7607cb77e846c553738332ed83591b24db7d4098f08b6d33d40fe",
    ),
    "es_judgements_0.jsonl.xz": (
        f"{_SENTENCES}/es_judgements_0.jsonl.xz",
        "b4c78f137fe43d2938b0f0dc94225ef7fddfc69b856bbc51bb2c458ee14414f1",
    ),
    "es_judgements_1.jsonl.xz": (
        f"{_SENTENCES}/es_judgements_1.jsonl.xz",
        "e26a99f6d364e8ff1f00689e09d9cccddf566376f5a1e30a10bad100c13da499",
    ),
    "es_laws_0.jsonl.xz": (
        f"{_SENTENCES}/es_laws_0.jsonl.xz",
        "d61d708f87cab80a659d9d149eed79e649889dcb702af36e1b18f68c618fe116",
    ),
    "es_laws_1.jsonl.xz": (
        f"{_SENTENCES}/es_laws_1.jsonl.xz",
        "2c087edc04f6338b1c5fa3b99d37156a9a70b2f31431755e946a891bac2fa9c3",
    ),
    "es_laws_2.jsonl.xz": (
        f"{_SENTENCES}/es_laws_2.jsonl.xz",
        "0e4fefb8b650609a27908b9b548ee5014eb5ff5bf7bc0c9dc19eaba0fb48975d",
    ),
    "pt_judgements_0.jsonl.xz": (
        f"{_SENTENCES}/pt_judgements_0.jsonl.xz",
        "a17808c3a7da32bdefc9e2ebd98d6f109ca3301ac2438ee641bba6a8e9b7f041",
    ),
    "pt_laws_0.jsonl.xz": (
        f"{_SENTENCES}/pt_laws_0.jsonl.xz",
        "5da51fbf4e7441ce9cd990cfe9e09d4149e84cae70a0a0e1f279fc42365221b8",
    ),
    "pt_laws_1.jsonl.xz": (
        f"{_SENTENCES}/pt_laws_1.jsonl.xz",
        "1c9601c866f864f16fe4eabddd23848b13aa351943db952385443a44b586c579",
    ),
    "pt_laws_2.jsonl.xz": (
        f"{_SENTENCES}/pt_laws_2.jsonl.xz",
        "5bc3e45670bb791d4f8ac832b4335c1ec772c150ae8b6d50fa57ce1268ac8c19",
    ),
    "mapa_train.jsonl": (
        f"{_MAPA}/train.jsonl",
        "f2e8da9572e8bdfd699c998803d40b9680b8c6b92ea3356e8786d675cc5a19e4",
    ),
    "mapa_validation.jsonl": (
        f"{_MAPA}/validation.jsonl",
        "a9b1a294688da296414c8042d4a18deb7a8f93006085f197074fe9a3a9b65abc",
    ),
    "mapa_test.jsonl": (
        f"{_MAPA}/test.jsonl",
        "9498f67f080b1745b5b41feb32f66beb30e2bd2ca024306a910a7c59c3134d14",
    ),
    "lener_train.conll": (
        f"{_LENER}/train/train.conll",
        "6fdf9066333c84565f9e3d28ee8f0f519336bece69b63f8d78b8de0fe96dcd47",
    ),
    "lener_dev.conll": (
        f"{_LENER}/dev/dev.conll",
        "7e350feb828198031e57c21d6aadbf8dac92b19a684e45d7081c6cb491e2063b",
    ),
    "lener_test.conll": (
        f"{_LENER}/test/test.conll",
        "f90cd26a31afc2d1f132c4473d40c26d2283a98b374025fa5b5985b723dce825",
    ),
}

#: Characters of each contract read for the parties task. Parties are named at the top.
PARTIES_ZONE = 5000


def cache_dir() -> Path:
    return Path(os.environ.get("LEXSCORE_DATA", Path.home() / ".cache" / "lexscore"))


def fetch(name: str) -> bytes:
    """Return a dataset file, downloading it once and refusing changed content."""
    url, expected = FILES[name]
    path = cache_dir() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "lexscore"})
        with urllib.request.urlopen(request, timeout=300) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() == expected:
            partial = path.with_suffix(path.suffix + f".{os.getpid()}.part")
            partial.write_bytes(data)
            partial.replace(path)
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} does not match its recorded checksum; delete {path} or review the new version")
    return data


def _half(key: str) -> str:
    """Put a group in the tuning or the hidden half, always the same way."""
    return "test" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 else "dev"


# --- Sentences -------------------------------------------------------------


def sentences(language: str) -> Iterator[Document]:
    for name in sorted(FILES):
        if not name.startswith(f"{language}_"):
            continue
        for number, line in enumerate(lzma.decompress(fetch(name)).decode().split("\n")):
            if not line:
                continue
            row = json.loads(line)
            key = f"{name.split('.')[0]}:{number}"
            answers = [Answer(((s["start"], s["end"]),)) for s in row["spans"]]
            yield Document(key, key, _half(key), row["text"], answers)


# --- CUAD contracts --------------------------------------------------------


def _squash(text: str) -> str:
    return re.sub(r"\W", "", text).lower()


def _cuad() -> Iterator[tuple[str, str, str, str, dict[str, list[tuple[int, int]]], dict[str, str]]]:
    with zipfile.ZipFile(io.BytesIO(fetch("CUAD_v1.zip"))) as archive:
        contracts = json.loads(archive.read("CUAD_v1/CUAD_v1.json"))["data"]
        table = archive.read("CUAD_v1/master_clauses.csv").decode("utf-8")
    normalised = {
        _squash(row["Filename"].rsplit(".", 1)[0]): {
            re.sub(r"-\s*Answer$", "", key): value for key, value in row.items() if key and key.endswith("Answer")
        }
        for row in csv.DictReader(io.StringIO(table))
    }
    split_file = resources.files("lexscore").joinpath("splits/cuad.csv").read_text(encoding="utf-8")
    split = {row["title"]: row for row in csv.DictReader(io.StringIO(split_file))}
    for contract in contracts:
        title = contract["title"]
        paragraph = contract["paragraphs"][0]
        labels = {
            question["id"].rsplit("__", 1)[1]: [
                (a["answer_start"], a["answer_start"] + len(a["text"])) for a in question["answers"]
            ]
            for question in paragraph["qas"]
        }
        row = split[title]
        yield title, row["group"], row["split"], paragraph["context"], labels, normalised.get(_squash(title), {})


def _us_date(text: str) -> str | None:
    match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", text.strip())
    if not match:
        return None
    month, day, year = (int(part) for part in match.groups())
    if year < 100:
        year += 2000 if year < 30 else 1900
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


def agreement_dates() -> Iterator[Document]:
    """One answer per contract: the agreement date, where it is written in full."""
    for title, group, split, text, labels, values in _cuad():
        date = _us_date(values.get("Agreement Date", ""))
        spans = tuple(s for s in labels["Agreement Date"] if re.search(r"\d{4}", text[s[0] : s[1]]))
        if date and spans:
            yield Document(title, group, split, text, [Answer(spans, (date,))])


_DAYS = {"day": (1,), "week": (7,), "month": (30,), "quarter": (90, 91), "year": (365, 360)}


def duration_values(amount: int, unit: str) -> tuple[str, ...]:
    """Lengths in days that count as right, allowing 30-day months and 360-day years."""
    days = {amount * size for size in _DAYS[unit]}
    if unit == "month" and amount % 12 == 0:
        days.add(amount // 12 * 365)
    return tuple(str(d) for d in sorted(days))


def contract_durations() -> Iterator[Document]:
    """Renewal terms and notice periods, scored by value inside the labelled clause."""
    for title, group, split, text, labels, values in _cuad():
        answers = []
        for column in ("Notice Period To Terminate Renewal", "Renewal Term"):
            match = re.fullmatch(r"(?:successive )?(\d+) (day|month|year)s?", values.get(column, "").strip())
            if match and labels[column]:
                answers.append(Answer(tuple(labels[column]), duration_values(int(match[1]), match[2])))
        if answers:
            yield Document(title, group, split, text, answers)


_COMPANY_END = re.compile(
    r"(?i)\b(inc|incorporated|corp|corporation|llc|l\.l\.c|ltd|limited|company|co|lp|l\.p|llp|gmbh|plc|n\.?a|s\.?a|ag|bv|b\.v|bank)\b\W*$"
)


def contract_parties() -> Iterator[Document]:
    """Full company names of the parties, near the top of the contract."""
    for title, group, split, text, labels, _ in _cuad():
        text = text[:PARTIES_ZONE]
        names = []
        for start, end in labels["Parties"]:
            name = text[start:end]
            words = name.split()
            if end <= len(text) and len(words) > 1 and name[0].isalnum() and _COMPANY_END.search(name):
                if words[0].lower() not in {"the", "a", "an", "each"} or len(words) > 2:
                    names.append(Answer(((start, end),)))
        if names:
            yield Document(title, group, split, text, names)


# --- Token-labelled court and EU text ---------------------------------------


def join_tokens(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Rebuild readable text from tokens, and where each token landed."""
    text, places = "", []
    for index, token in enumerate(tokens):
        previous = tokens[index - 1] if index else ""
        tight = (
            not text
            or re.fullmatch(r"[.,;:)\]%»”’?!]+", token)
            or re.fullmatch(r"[(\[«“„‘]", previous)
            or (token == "/" or previous == "/")
        )
        text += "" if tight else " "
        places.append((len(text), len(text) + len(token)))
        text += token
    return text, places


def _entities(tags: list[str], places: list[tuple[int, int]]) -> Iterator[tuple[str, int, int]]:
    current: tuple[str, int, int] | None = None
    for tag, (start, end) in zip(tags, places, strict=True):
        kind = tag[2:]
        if tag.startswith("I-") and current and current[0] == kind:
            current = (kind, current[1], end)
            continue
        if current:
            yield current
        current = (kind, start, end) if tag != "O" else None
    if current:
        yield current


_FULL_DATE = re.compile(r"\d{1,2}\D{1,6}[^\W\d]{3,}\D{1,6}\d{4}|\d{1,2}\s?[./-]\s?\d{1,2}\s?[./-]\s?\d{2,4}")


def is_full_date(text: str) -> bool:
    return bool(_FULL_DATE.search(text))


_MONTHS = {
    name: number
    for names in (
        "january february march april may june july august september october november december",
        "januar februar märz april mai juni juli august september oktober november dezember",
        "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
        "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
    )
    for number, name in enumerate(names.split(), 1)
}


def written_date(text: str) -> tuple[str, ...]:
    """Read a complete day-first date, such as ``8 May 2018`` or ``24/08/2001``."""
    parts = re.findall(r"\d+|[^\W\d]{3,}", text)
    month = [_MONTHS[p.lower()] for p in parts if p.lower() in _MONTHS]
    numbers = [int(p) for p in parts if p.isdigit()]
    if month and len(numbers) == 2:
        day, year = numbers
        numbers = [day, month[0], year]
    if len(numbers) != 3 or numbers[2] < 1000:
        return ()
    try:
        return (datetime.date(numbers[2], numbers[1], numbers[0]).isoformat(),)
    except ValueError:
        return ()


def _tagged(
    key: str,
    split: str,
    passages: list[tuple[list[str], list[str]]],
    wanted: str,
    keep: Callable[[str], bool],
    values: Callable[[str], tuple[str, ...]] = lambda text: (),
) -> Document:
    """Join labelled passages. Wanted labels that fail ``keep`` are ignored, not penalised."""
    text, answers, ignore = "", [], []
    for tokens, tags in passages:
        part, places = join_tokens(tokens)
        for kind, start, end in _entities(tags, places):
            if kind == wanted:
                span = (start + len(text), end + len(text))
                if keep(part[start:end]):
                    answers.append(Answer((span,), values(part[start:end])))
                else:
                    ignore.append(span)
        text += part + "\n"
    return Document(key, key, split, text, answers, ignore)


def court_dates(language: str) -> Iterator[Document]:
    """Complete dates in EU court text (MAPA). Bare years and months are ignored."""
    cases: dict[str, list[tuple[list[str], list[str]]]] = {}
    for name in ("mapa_train.jsonl", "mapa_validation.jsonl", "mapa_test.jsonl"):
        for line in fetch(name).decode().split("\n"):
            row = json.loads(line or "{}")
            if row.get("language") == language:
                cases.setdefault(row["file_name"], []).append((row["tokens"], row["coarse_grained"]))
    for key, passages in sorted(cases.items()):
        # The case number is shared by all languages, so a case stays on one side.
        yield _tagged(key, _half(key.split("_")[0]), passages, "DATE", is_full_date, written_date)


def _lener(
    wanted: str, keep: Callable[[str], bool], values: Callable[[str], tuple[str, ...]] = lambda text: ()
) -> Iterator[Document]:
    for name, split in (("lener_train.conll", "dev"), ("lener_dev.conll", "dev"), ("lener_test.conll", "test")):
        passages = []
        for block in re.split(r"\n\s*\n", fetch(name).decode()):
            pairs = [line.rsplit(" ", 1) for line in block.splitlines() if " " in line]
            if pairs:
                passages.append(([p[0] for p in pairs], [p[1] for p in pairs]))
        # The source does not mark where a document ends, so use fixed-size blocks.
        for number, start in enumerate(range(0, len(passages), 50)):
            yield _tagged(f"{name}:{number}", split, passages[start : start + 50], wanted, keep, values)


def brazilian_dates() -> Iterator[Document]:
    return _lener("TEMPO", is_full_date, written_date)


def brazilian_laws() -> Iterator[Document]:
    return _lener("LEGISLACAO", lambda s: True)


# --- The scoreboard's tasks --------------------------------------------------


@dataclass(frozen=True)
class Task:
    name: str
    capability: str
    language: str
    load: Callable[[], Iterator[Document]]
    #: False when the labels are not exhaustive, so false alarms can't be counted.
    exhaustive: bool
    headline: str
    source: str
    note: str = ""
    edges: str = LOOSE_EDGES
    #: False when a label covers a whole clause, so matching its edges means nothing.
    exact_labels: bool = True
    #: True until a person has checked the labels: scores are agreement, not accuracy.
    ai_labels: bool = False
    #: True for long regions, which are scored on the lines they cover.
    by_line: bool = False


_SBD = "MultiLegalSBD, CC BY 4.0"
_CUAD = "CUAD v1, CC BY 4.0"
_SEEN = "Several LexNLP threads read all of CUAD before it was split, so its hidden half is not truly unseen."

TASKS: dict[str, Task] = {
    task.name: task
    for task in [
        *(
            Task(
                f"sentences-{lang}",
                "sentence",
                lang,
                lambda lang=lang: sentences(lang),
                True,
                "exact_f1",
                _SBD,
                "Court rulings only." if lang == "en" else "Court rulings and laws.",
                WHITESPACE,
            )
            for lang in ("en", "de", "es", "pt")
        ),
        Task("contract-dates", "date", "en", agreement_dates, False, "value_accuracy", _CUAD, _SEEN),
        Task(
            "contract-durations",
            "duration",
            "en",
            contract_durations,
            False,
            "value_accuracy",
            _CUAD,
            _SEEN,
            exact_labels=False,
        ),
        Task("contract-parties", "party", "en", contract_parties, False, "exact_recall", _CUAD, _SEEN),
        *(
            Task(
                f"court-dates-{lang}",
                "date",
                lang,
                lambda lang=lang: court_dates(lang),
                True,
                "overlap_f1",
                "MAPA, CC BY 4.0",
                "Few documents, so expect wide ranges. Text is rebuilt from tokens.",
            )
            for lang in ("en", "de", "es", "pt")
        ),
        Task(
            "brazil-dates",
            "date",
            "pt",
            brazilian_dates,
            True,
            "overlap_f1",
            "LeNER-Br, MIT",
            "Text is rebuilt from tokens.",
        ),
        Task(
            "brazil-laws",
            "law",
            "pt",
            brazilian_laws,
            True,
            "overlap_f1",
            "LeNER-Br, MIT",
            "Text is rebuilt from tokens. A label joins the article and its law, so tools that split them score low.",
        ),
    ]
}


# --- Labels supplied as a file ------------------------------------------------


#: Label types whose value is a person or company, compared without case, article or closing full stop.
NAMED = {"obligation", "prohibition", "permission", "exemption", "party_role", "party_alias", "party_label"}
#: Label types that cover many lines, such as a whole table of contents.
REGIONS = {"contents", "signature", "schedule"}


def accepted_values(kind: str, value: str | None) -> tuple[str, ...]:
    """Turn a labelled value into the values a tool may return for it."""
    if value is None:
        return ()
    if kind == "duration":
        match = re.fullmatch(r"(\d+) (day|week|month|quarter|year)", value)
        # A tool may convert to days or keep the unit that was written.
        return (*duration_values(int(match[1]), match[2]), value) if match else (value,)
    return (canonical(value, kind),)


def canonical(value: str, kind: str) -> str:
    """Write numbers inside a value one way: ``USD 1500.00`` becomes ``USD 1500``."""
    if kind == "clause":  # Clause 4.10 is not clause 4.1.
        return value
    if kind in NAMED:
        return re.sub(r"^(?:the|an?|each|any) ", "", " ".join(value.split()).casefold()).strip(" ,.")
    # Two thirds is 66.6666666667 in one place and 66.66666667 in another.
    value = re.sub(r"\d+\.\d{7,}", lambda m: f"{Decimal(m[0]):.6f}", value)
    return re.sub(r"(\d+)\.(\d*?)0*(?!\d)", lambda m: f"{m[1]}.{m[2]}" if m[2] else m[1], value)


def country(jurisdiction: str | None) -> str | None:
    """Two-letter code of a country. ``GB-SCT`` is in ``GB``. The EU is not a country."""
    code = (jurisdiction or "").partition("-")[0].upper()
    return {"UK": "GB", "EU": None, "": None}.get(code, code)


def label_tasks(path: Path) -> dict[str, Task]:
    """Make one task per language and type found in a label file.

    The file holds one JSON object per line. See the README for its fields.
    """
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
    pairs = sorted({(row["language"], kind) for row in rows for kind in row["types"]})
    tasks = {}
    for language, kind in pairs:
        documents: list[Document] = []
        ai_labels = False
        exhaustive = True
        by_line = kind in REGIONS
        clause = kind == "deadline"  # A whole phrase, whose edges are a matter of taste.
        for row in rows:
            if row["language"] != language or kind not in row["types"]:
                continue
            text = row["text"]
            ai_labels |= row["labelled_by"] == "ai"
            exhaustive &= kind not in row.get("finds_only", [])
            if "sha256" in row and hashlib.sha256(text.encode()).hexdigest() != row["sha256"]:
                raise ValueError(f"{row['id']}: this is not the text that was labelled")
            spans = [s for s in row["spans"] if s["type"] == kind]
            # A label two parties share, such as "Sellers", is one place with two right values.
            places: dict[Span, list[str]] = {}
            for s in spans:
                if not s.get("ignore"):
                    whole = (s["start"], s["end"])
                    for span in lines_of(text, whole) if by_line else [whole]:
                        places.setdefault(span, []).extend(accepted_values(kind, s.get("value")))
            answers = [Answer((span,), tuple(values)) for span, values in places.items()]
            ignore = [(s["start"], s["end"]) for s in spans if s.get("ignore")]
            group = row.get("group", row["id"])
            documents.append(
                Document(row["id"], group, row["split"], text, answers, ignore, country(row.get("jurisdiction")))
            )
        name = f"{Path(path).stem}-{kind}-{language}"
        tasks[name] = Task(
            name,
            kind,
            language,
            lambda documents=documents: iter(documents),
            exhaustive,
            "value_accuracy" if clause else ("overlap" if by_line else "exact") + ("_f1" if exhaustive else "_recall"),
            Path(path).name,
            "Each line counts as one answer." if by_line else "",
            ai_labels=ai_labels,
            by_line=by_line,
            exact_labels=not clause,
        )
    return tasks
