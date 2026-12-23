#!/usr/bin/env python3
"""Fuzz every public extractor and segmenter for crashes, bad offsets, hangs and slowdowns.

Targets are discovered, not listed: any public function or class-level method in ``lexnlp``
whose only required argument is a text (or a locale and a text) is exercised, so a new
extractor is covered the day it is added.

Three checks run:

``crash``
    Feeds random mixes of legal vocabulary and damaged legal passages (truncated, wrongly
    decoded, stripped of spaces, full of control characters and so on). A target fails when it
    raises, when it takes longer than the time limit, when an annotation points outside the
    text, or when the same text gives two different answers.

``scaling``
    Feeds one short piece of text repeated many times, then four times as much of it. A target
    fails when the time grows much faster than the text, or passes the time limit.

``document``
    The same comparison on real contracts, with 50,000 and 200,000 characters.

Every input is derived from ``--seed``, so a failure can be replayed exactly::

    python scripts/fuzz_extractors.py                          # what CI runs on a pull request
    python scripts/fuzz_extractors.py --seed 7 --iterations 400
    python scripts/fuzz_extractors.py --mode scaling --match en.amounts
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import multiprocessing
import os
import pkgutil
import random
import re
import signal
import sys
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))  # pragma: no cover - only when started as a script

import lexnlp

#: Starts of words in module names. These need a trained model, a network connection or files
#: instead of a text.
SKIPPED_MODULE_PARTS = ("tests", "stanford", "train", "catalog", "batch")
#: Names under which the library's functions take the text to search.
TEXT_PARAMETERS = frozenset({"text", "sentence", "s", "phrase", "line", "html", "string", "source"})
LOCALES = ("en", "de", "es", "pt")
#: Errors a target raises on purpose, by target prefix. Everything else is a finding.
EXPECTED_ERRORS: dict[str, tuple[type[Exception], ...]] = {
    # Base classes: a language's own parser has to fill in the missing part.
    "lexnlp.extract.common.copyrights.copyright_en_style_parser.": (NotImplementedError,),
    "lexnlp.extract.common.durations.durations_parser.": (NotImplementedError,),
    # Documented: the text has to be a number.
    "lexnlp.extract.en.amounts.text2num": (RuntimeError, ValueError),
    # A language without rules of its own. The functions behind these are fuzzed directly too.
    "lexnlp.extract.all_locales.": (ValueError,),
    # These need the optional spaCy and GLiNER packages.
    "lexnlp.extract.ml.classifier.spacy_token_sequence_model.": (ImportError,),
    "lexnlp.extract.ner.gliner_backend.": (ImportError,),
}

CRASH_TIME_LIMIT = 10.0
SCALING_SMALL = 2_000
SCALING_TIME_LIMIT = 8.0
#: Below this the measurement is noise, however large the ratio is.
SCALING_NOTICEABLE = 0.8
#: Enough to see the cause; each further one can cost a minute.
MAX_SLOWDOWNS = 3
DOCUMENT_SMALL = 50_000
DOCUMENT_TIME_LIMIT = 90.0
DOCUMENT_NOTICEABLE = 1.5
#: How much longer the second text of a pair is. Linear work then takes 4 times as long, quadratic work 16 times.
GROWTH = 4
MAX_GROWTH = 9.0

_VOCABULARY_TEXT = """
1 0 00 1/0 0/0 1/2 ½ ¾ ² ٣ 12,34.5.6 1,000,000.00 1.000,00 -5 99999999999999999999999 1e999 $ € £ USD EUR R$ ¥ %
percent per cent million billion hundred thousand and a half dozen one two three twenty-five eins zwei hundert
tausend dreißig uno dos mil cien um dois cem milhões February 30 , 2020 31/02/2019 0/0/0000 99/99/9999 13:75
2020-13-45 January Jan. März enero janeiro 5th 29.02.2019 30. Februar 32 de enero days years months day week Tage
Jahre dias años 10:0 1:0 0:0 to ratio Section 1.1 (a) (i) ( ) [ ] { } " “ ” ' ’ „ « » : ; . .. ... - – — / \\ |
* + ? ^ & @ # _ ~ ` < > <a> </a> &nbsp; &#0; Inc. LLC GmbH S.A. Ltda. Corp L.P. Acme Bank of America N.A. New York
California Germany Deutschland USA CH-1204 means "Term" shall mean the "Company" hereinafter if unless until provided
that at least no more than 123-45-6789 (212) 555-1212 037833100 000000000 http://a.b www. a@b.c © Copyright 2019 (c)
2001-1999 ® ™ TM 410 U.S. 113 (1973) 17 C.F.R. § 240 5 Abs. BGB BGBl. I S. Pub. L. 104-191 Supreme Court Landgericht
Berlin LG Tribunal CPF 123.456.789-09 OAB/SP miles km mm feet square 12-34 12/ /12 1. 1) A. Article IV ARTICLE
Schedule quarter third zero im Sinne dieses Gesetzes el Banco significa denominado Lei nº 8.666
"""
VOCABULARY = _VOCABULARY_TEXT.split()
CONTROL_CHARACTERS = [
    "\x00",
    "\ud800",
    "\u200b",
    "\u00a0",
    "\ufeff",
    "\u2028",
    "\u202e",
    "\u0301",
    "\U0001f600",
    "\t",
    "\n",
    "\r\n",
    "\r",
    "\f",
]
EDGE_CASES = [
    "",
    " ",
    "\n",
    "\n\n\n",
    "\t\t",
    "a",
    '"" means',
    "()",
    "0" * 5000,
    "9" * 5000,
    "1," * 300,
    "1." * 300,
    "one " * 200,
    "million " * 50,
    "hundred thousand million billion trillion quadrillion",
]
PASSAGES = [
    'This Agreement is made on January 5, 2019 by and between Acme Holdings, Inc., a Delaware corporation (the "Company"),'
    " and John A. Smith (the “Executive”).\n\n1. TERM. The term shall be two (2) years, unless terminated earlier.",
    "Section 2.1 Payment. (a) Borrower shall pay $1,250,000.00 plus 3.5% per annum within thirty (30) days; "
    "(b) the ratio of debt to equity shall be no more than 3.5 to 1.0.\n\nSee 410 U.S. 113 (1973) and 17 C.F.R. § 240.10b-5.",
    "ARTICLE IV\nNOTICES\n\nNotices go to 100 Main St., New York, NY 10001, phone (212) 555-1212, http://example.com. "
    "© 2019 Acme Corp. All rights reserved. Acme® and Widget™ are marks of Acme Corp.\n\n\f12\n",
    "Der Kaufpreis beträgt 1.250.000,00 EUR und ist bis zum 31. März 2019 zu zahlen. Im Sinne dieses Gesetzes sind "
    "„Verbraucher“ natürliche Personen. Vgl. § 433 Abs. 1 BGB, BGBl. I S. 42, LG Berlin, Urteil vom 5.1.2018.",
    "El precio es de dos mil quinientos euros (2.500 €), pagadero el 5 de enero de 2019. A los efectos de esta ley, "
    '"consumidor" significa toda persona física. Tribunal Supremo, Ley 26/1984, artículo 3.',
    "O preço é de R$ 1.250.000,00 (um milhão, duzentos e cinquenta mil reais), a pagar em 5 de janeiro de 2019. "
    "Nos termos do art. 5º da Lei nº 8.666/93, CPF 123.456.789-09, Tribunal de Justiça de São Paulo.",
]
#: Short pieces that have made a pattern or a loop slow, or are likely to.
SCALING_SEEDS = [
    *(" ", "\n", "\t", "\r", "\u00a0", "a", "A", "é", "0", "1", ".", ",", "-", "_", "&", "<", "|", "=", "\\"),
    *("(", ")", '"', "“", "'", "“a", '("', "(a) ", "(the ", "<a", "<a>", "<!--", "...", ". . "),
    *(
        "a ",
        "A ",
        "Aa ",
        "Aa",
        "Aa-",
        "Aa'",
        "A.",
        "A. ",
        "ACME CORP ",
        "Bank ",
        "the ",
        "of ",
        "de ",
        "the Aa of ",
        "Aa and ",
        "Aa, ",
    ),
    *("1 ", "1,", "1.", "1/", "1-", "1:", "1/1/", "0,", "12 ", "123-", "(212) ", "1st ", "$", "$ ", "$1 ", "% ", "% 1"),
    *(
        "one ",
        "and ",
        "ein ",
        "eine Million ",
        "mil ",
        "um ",
        "one hundred and ",
        "to ",
        "January ",
        "1 de ",
        "5 days ",
    ),
    *("© ", "©", "§ ", "§", "Abs. ", "BGB ", "U.S. ", "1 U.S. ", "S.A. ", "Inc., ", "Ltda ", "@", "a@", "a.a@"),
    *("http://", "www.", "a.", "a-", "means ", '"Aa" ', '"Aa" and ', "if ", "no ", "at least "),
    *("x\n", "\n1. ", "\n ", "A\n", "Section 1.", "SECTION 1. TERM\n\n", "\f"),
    *(passage + "\n\n" for passage in PASSAGES),
]


class TimeLimitReached(BaseException):
    """Raised by the alarm. Not an ``Exception``, so library error handling cannot swallow it."""


@dataclass(frozen=True)
class Target:
    """One callable to fuzz, with the locale it is called with, if it takes one."""

    name: str
    function: Callable[..., Any]
    locale: str | None = None
    #: The argument is one sentence or phrase, so a whole document is not a fair input.
    takes_fragment: bool = False

    def __call__(self, text: str) -> Any:
        result = self.function(text) if self.locale is None else self.function(self.locale, text)
        return list(result) if isinstance(result, Iterator) else result


@dataclass(frozen=True)
class Finding:
    """One way a target failed, with the shortest input seen that shows it."""

    target: str
    problem: str
    detail: str
    text: str


def _targets_for(name: str, function: Callable[..., Any]) -> Iterator[Target]:
    """Yield the targets for one function: none, one, or one per locale."""
    parameters = [
        parameter
        for parameter in inspect.signature(function).parameters.values()
        if parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    ]
    required = [parameter.name for parameter in parameters if parameter.default is parameter.empty]
    if required == ["locale", "text"]:
        for locale in LOCALES:
            yield Target(f"{name}[{locale}]", function, locale)
    elif (len(required) == 1 and required[0] in TEXT_PARAMETERS) or (
        not required and parameters and parameters[0].name == "text"
    ):
        yield Target(name, function, takes_fragment=bool(required) and required[0] in ("sentence", "phrase", "line"))


def discover_targets(match: str = "") -> list[Target]:
    """Find every public text-taking function in ``lexnlp`` whose name contains *match*."""
    targets: list[Target] = []
    for info in pkgutil.walk_packages(lexnlp.__path__, "lexnlp."):
        if any(word.startswith(SKIPPED_MODULE_PARTS) for word in re.split(r"[._]", info.name)):
            continue
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if name.startswith("_") or getattr(value, "__module__", None) != module.__name__:
                continue
            qualified = f"{module.__name__}.{name}"
            if inspect.isfunction(value):
                targets.extend(_targets_for(qualified, value))
            elif inspect.isclass(value) and not inspect.isabstract(value):
                for attribute, member in vars(value).items():
                    if isinstance(member, (classmethod, staticmethod)) and not attribute.startswith("_"):
                        targets.extend(_targets_for(f"{qualified}.{attribute}", getattr(value, attribute)))
    return sorted((target for target in targets if match in target.name), key=lambda target: target.name)


def damage(text: str, rng: random.Random) -> str:
    """Spoil *text* the way scanners, converters and wrong encodings do."""
    position = rng.randrange(len(text))
    kind = rng.randrange(10)
    if kind == 0:
        return text[position:]
    if kind == 1:
        return text[:position]
    if kind == 2:
        return text.encode("utf-8", errors="replace").decode("latin-1")
    if kind == 3:
        return text.replace(" ", "")
    if kind == 4:
        return text.replace(" ", "\n")
    if kind == 5:
        return text.swapcase()
    if kind == 6:
        return " ".join(text)
    if kind == 7:
        return "".join(character * rng.choice((1, 1, 1, 2)) for character in text)
    if kind == 8:
        words = text.split(" ")
        rng.shuffle(words)
        return " ".join(words)
    return "".join(rng.choice(CONTROL_CHARACTERS) if rng.random() < 0.05 else character for character in text)


def crash_inputs(seed: str, iterations: int) -> Iterator[str]:
    """Yield the fixed edge cases, then *iterations* random texts that depend only on *seed*."""
    yield from EDGE_CASES
    yield from CONTROL_CHARACTERS
    yield from PASSAGES
    rng = random.Random(seed)
    words = VOCABULARY + CONTROL_CHARACTERS
    for index in range(iterations):
        if index % 4 == 0:
            text = rng.choice(PASSAGES)
            for _ in range(rng.randint(1, 3)):
                text = damage(text, rng) or text
            yield text
        else:
            yield rng.choice((" ", " ", "")).join(rng.choices(words, k=rng.randint(1, 14)))


def _raise_time_limit(_signal: int, _frame: Any) -> None:
    raise TimeLimitReached


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Interrupt the block after *seconds*. Works in the main thread of a process only."""
    previous = signal.signal(signal.SIGALRM, _raise_time_limit)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _error_location(error: BaseException) -> str:
    """Name the innermost ``lexnlp`` line that *error* passed through."""
    root = str(Path(lexnlp.__file__).parent)
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename.startswith(root)]
    if not frames:
        return "outside lexnlp"
    return f"{Path(frames[-1].filename).relative_to(Path(root).parent)}:{frames[-1].lineno}"


def bad_offsets(result: Any, text: str) -> str:
    """Describe the first annotation in *result* that does not lie inside *text*, or return ''."""
    if not isinstance(result, (list, tuple)):
        return ""
    for item in result:
        coordinates = getattr(item, "coords", None)
        if not isinstance(coordinates, tuple) or len(coordinates) != 2:
            continue
        start, end = coordinates
        if not 0 <= start <= end <= len(text):
            return f"{type(item).__name__} at {coordinates} in a text of {len(text)} characters"
    return ""


def _fingerprint(result: Any) -> str:
    """Reduce a result to text that is equal for equal answers.

    The time of day is left out: "in 17 years" is read relative to the current moment.
    """
    if isinstance(result, datetime):
        return repr(result.date())
    if isinstance(result, (list, tuple)):
        return "|".join(map(_fingerprint, result))
    if isinstance(result, (set, frozenset)):
        return "|".join(sorted(map(_fingerprint, result)))
    if isinstance(result, dict):
        return "|".join(f"{key!r}:{_fingerprint(value)}" for key, value in result.items())
    if hasattr(result, "coords"):
        names = vars(result) if hasattr(result, "__dict__") else dir(type(result))
        return repr([(name, _fingerprint(getattr(result, name))) for name in sorted(names) if not name.startswith("_")])
    description = repr(result)
    return type(result).__name__ if " at 0x" in description else description


def check_crash(target: Target, seed: int, iterations: int, limit: float = CRASH_TIME_LIMIT) -> list[Finding]:
    """Run *target* on damaged texts and return one finding per distinct problem."""
    findings: dict[str, Finding] = {}
    expected = tuple(
        error for prefix, errors in EXPECTED_ERRORS.items() if target.name.startswith(prefix) for error in errors
    )
    for text in crash_inputs(f"{seed}:{target.name}", iterations):
        problem = detail = ""
        try:
            with time_limit(limit):
                result = target(text)
                detail = bad_offsets(result, text)
                if detail:
                    problem = "offsets outside the text"
                elif _fingerprint(target(text)) != _fingerprint(result):
                    problem = "different answers for the same text"
        except TimeLimitReached:
            problem, detail = "hang", f"over {limit:g} seconds"
        except expected:
            continue
        except Exception as error:
            problem, detail = f"{type(error).__name__} at {_error_location(error)}", ascii(str(error))[:200]
        if problem and (problem not in findings or len(text) < len(findings[problem].text)):
            findings[problem] = Finding(target.name, problem, detail, text)
        if problem == "hang":
            break
    return list(findings.values())


def _seconds(target: Target, text: str, limit: float) -> float:
    """Time one call. A call that raises or passes *limit* counts as the time it took."""
    started = time.perf_counter()
    try:
        with time_limit(limit):
            target(text)
    except (TimeLimitReached, Exception):
        pass
    return time.perf_counter() - started


def _slowdown(target: Target, parts: Sequence[str], large: str, limit: float, noticeable: float) -> str:
    """
    Compare the times for *large* and for its equally long *parts*, and describe the difference if it is too big.

    An extractor returns at once from a text without its keyword, so the slowest part is the one to compare with.
    """
    slow = _seconds(target, large, limit)
    if slow < noticeable:
        return ""
    # A busy machine can only make a run slower, so the fastest run is the fair one.
    slow = min(slow, _seconds(target, large, limit))
    fast = max(min(_seconds(target, part, limit) for _ in range(3)) for part in parts)
    if slow < noticeable or (slow < limit and slow / fast <= MAX_GROWTH):
        return ""
    return f"{len(parts[0])} characters take {fast:.2f} s and {len(large)} take {slow:.2f} s"


def check_scaling(
    target: Target, seeds: Sequence[str] = SCALING_SEEDS, limit: float = SCALING_TIME_LIMIT
) -> list[Finding]:
    """Return a finding for each seed on which *target* slows down faster than the text grows."""
    findings = []
    _seconds(target, PASSAGES[0], limit)  # Load models and compile patterns before timing.
    for seed in seeds:
        text = seed * (GROWTH * SCALING_SMALL // len(seed) + 1)
        small, large = text[: max(SCALING_SMALL, len(seed))] + "!", text[: GROWTH * SCALING_SMALL] + "!"
        detail = _slowdown(target, [small], large, limit, SCALING_NOTICEABLE)
        if detail:
            findings.append(Finding(target.name, "slowdown", detail, seed))
            if len(findings) == MAX_SLOWDOWNS:
                break
    return findings


def _contracts() -> str:
    """Return the sample contracts of this repository as one text."""
    files = sorted(file for file in (REPOSITORY_ROOT / "test_data").glob("1*") if file.is_file())
    return "\n\n".join(file.read_text(encoding="utf-8", errors="replace") for file in files)


def check_document(target: Target, limit: float = DOCUMENT_TIME_LIMIT) -> list[Finding]:
    """Return a finding if *target* slows down faster than a real document grows."""
    if target.takes_fragment:
        return []
    contracts = _contracts()
    contracts *= GROWTH * DOCUMENT_SMALL // len(contracts) + 1
    _seconds(target, PASSAGES[0], limit)
    parts = [contracts[i * DOCUMENT_SMALL : (i + 1) * DOCUMENT_SMALL] for i in range(GROWTH)]
    detail = _slowdown(target, parts, "".join(parts), limit, DOCUMENT_NOTICEABLE)
    return [Finding(target.name, "slowdown", detail, "test_data/1*")] if detail else []


CHECKS = ("crash", "scaling", "document")


def _run_one(job: tuple[str, str], *, seed: int, iterations: int) -> tuple[str, str, float, list[Finding]]:
    """Run one check on one target, inside a worker process."""
    check, name = job
    started = time.perf_counter()
    target = next(target for target in discover_targets(name) if target.name == name)
    if check == "crash":
        findings = check_crash(target, seed, iterations)
    else:
        findings = check_scaling(target) if check == "scaling" else check_document(target)
    return check, name, time.perf_counter() - started, findings


def _quiet_worker() -> None:
    """Keep the library's own warnings about bad input out of the report."""
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuzz every public LexNLP extractor and segmenter.")
    parser.add_argument("--mode", choices=("all", *CHECKS), default="all", help="Which check to run.")
    parser.add_argument("--match", default="", help="Only fuzz targets whose name contains this.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random texts.")
    parser.add_argument("--iterations", type=int, default=60, help="Random texts per target in the crash check.")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="Worker processes.")
    parser.add_argument("--report", type=Path, help="Write the findings to this file as JSON.")
    parser.add_argument("--list", action="store_true", help="Print the targets and exit.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    names = [target.name for target in discover_targets(args.match)]
    if args.list:
        print("\n".join(names))
        return 0
    if not names:
        print(f"No target matches {args.match!r}.")
        return 2
    checks = CHECKS if args.mode == "all" else [args.mode]
    jobs = [(check, name) for check in checks for name in names]
    findings: list[Finding] = []
    slowest: list[tuple[float, str, str]] = []
    run = partial(_run_one, seed=args.seed, iterations=args.iterations)
    # "spawn" gives each worker its own models and works the same on every platform.
    with multiprocessing.get_context("spawn").Pool(args.jobs, initializer=_quiet_worker) as pool:
        for check, name, seconds, found in pool.imap_unordered(run, jobs):
            slowest.append((seconds, check, name))
            findings.extend(found)
            for finding in found:
                print(
                    f"FAIL {finding.target}: {finding.problem} ({finding.detail})\n     {finding.text[:200]!r}",
                    flush=True,
                )
    for seconds, check, name in sorted(slowest, reverse=True)[:5]:
        print(f"slowest: {seconds:6.1f} s  {check:8} {name}")
    print(f"{len(names)} targets, seed {args.seed}, {len(findings)} findings")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps([asdict(finding) for finding in findings], indent=2) + "\n", encoding="utf-8")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
