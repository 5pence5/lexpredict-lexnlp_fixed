# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
# ruff: noqa: B007, D101, D102, D103, E501, PLR0915
"""Synthetic contract PDFs with exact ground truth, plus a scan degrader (MIT).

    python synth.py make --set dev  --seed 1 --out /tmp/w/synth/dev
    python synth.py make --set test --seed 77 --out /tmp/w/synth/test
    python synth.py degrade in.pdf out.pdf --level office --seed 3 [--truth in.json]

A document is planned once as a list of blocks (``build``) and drawn by one of three renderers:
reportlab with the small layout engine below, LibreOffice (flat ODT) or Chromium (HTML print).
The truth is written from the same blocks.  The PDF text is never read.  The only thing taken from
a LibreOffice/Chromium file is the page on which each block landed, which the layout engine itself
records as named destinations, and the page count.
"""

from __future__ import annotations

import argparse
import ctypes
import html
import io
import json
import random
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from . import synth_text as T  # noqa: N812

# =============================================================================== model


@dataclass
class Run:
    text: str
    style: str = ""  # any of b, i, u
    note: int = 0  # footnote number printed after this run


@dataclass
class Block:
    kind: str  # title, heading, clause, para, center, table, signature, toc
    runs: list[Run] = field(default_factory=list)
    label: str = ""
    label_style: str = ""
    level: int = 0
    full: str = ""
    parent: str | None = None
    title: str | None = None
    stack: bool = False  # label and title on separate, centred lines
    align: str = ""  # "" = follow the document
    size: float = 1.0
    space: float = 1.0  # space before, in paragraph gaps
    rows: list[list[str]] = field(default_factory=list)
    ruled: str = "grid"  # grid, lines, none
    repeat_header: bool = True
    columns: list[list[str]] = field(default_factory=list)  # signature blocks
    toc_target: int = -1
    id: int = -1

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)


@dataclass
class Section:
    blocks: list[Block]
    cols: int = 1
    new_page: bool = False
    landscape: bool = False


@dataclass
class Spec:
    """Layout and content switches for one document."""

    name: str
    renderer: str = "rl"  # rl, lo, cr
    scheme: str = "uk"
    topics: int = 6
    font: str = "serif"
    size: float = 11
    lead: float = 1.2
    page: str = "A4"
    margin: float = 72
    justify: bool = False
    hyphen: bool = False
    cols: int = 1
    title_span: bool = True
    indent: str = "hang"  # hang, flush, first, gutter
    h0: str = "own"  # own, runin
    h1: str = "none"  # own, runin, none
    deco0: str = "bC"  # b bold, u underline, i italic, C capitals
    deco1: str = "b"
    stack: bool = False
    center0: bool = False
    cover: bool = False
    toc: bool = False
    opening: str = "uk"  # uk, us, none
    defs: bool = True
    longlist: int = 0
    deep: bool = False
    traps: int = 1
    schedules: int = 1
    sched_word: str = "Schedule"
    sched_sep: str = "\n"
    sched_sub: str = "letters"  # letters: 1./(a)   decimal: 1./1.1/(a)
    parts: bool = False
    tables: tuple[str, ...] = ("grid",)
    big_table: int = 0
    span_table: bool = False
    land: str = ""  # native, rot90, rot270: orientation technique for the big-table page
    rotate_all: int = 0
    hf: str = "plain"
    first_plain: bool = False
    watermark: str = ""
    stamp: str = ""
    linenum: str = ""  # pleading, every
    notes: int = 0
    sig: str = "side"
    curly: bool = True
    gap: float = 6
    word_spaces: bool = True  # reportlab: draw a space glyph after each word
    stream: str = (
        "reading"  # reportlab: "rows" writes text row by row across columns, "shuffled" at random
    )
    seed: int = 0


@dataclass
class Doc:
    spec: Spec
    sections: list[Section]
    notes: list[str]
    ref: str
    short: str
    bank: str

    def blocks(self) -> Iterator[Block]:
        for s in self.sections:
            yield from s.blocks


@dataclass
class Layout:
    """What a renderer reports back: 1-based pages."""

    n_pages: int = 0
    first: dict[int, int] = field(default_factory=dict)
    last: dict[int, int] = field(default_factory=dict)
    note: dict[int, int] = field(default_factory=dict)
    extra: list[dict[str, Any]] = field(default_factory=list)  # further furniture


# =============================================================================== planning

SCHEMES: dict[str, list[str]] = {
    "uk": ["{n}.", "{a}.{n}", "({l})", "({r})", "({U})"],
    "uk_nodot": ["{n}", "{a}.{n}", "({l})", "({r})", "({U})"],
    "article": ["ARTICLE {R}", "Section {a}.{n}", "({l})", "({r})", "({U})"],
    "article_dec": ["Article {n}", "{a}.{n}", "({l})", "({r})", "({U})"],
    "section_dec": ["{n}.", "Section {a}.{n}", "({l})", "({r})", "({U})"],
    "section": ["Section {n}.", "({l})", "({r})", "({U})", "({n})"],
    "flat": ["{n}.", "({l})", "({r})", "({U})", "({n})"],
    "digits": ["{n}.", "{a}.{n}", "({l})", "({n})", "({r})"],
    "dec3": ["{n}.", "{a}.{n}", "{a}.{b}.{n}", "({l})", "({r})"],
    # only used by the held-out set
    "zero": ["{n}.", "{a}.0{n}", "({l})", "({n})", "({r})"],
    "sign": ["§ {n}.", "({l})", "({n})", "({U})", "({r})"],
    "bracket": ["{n}.", "{a}.{n}", "{l})", "{r})", "({U})"],
    "article_word": ["ARTICLE {W}", "{a}.{n}", "({l})", "({r})", "({U})"],
    "clause": ["Clause {n}", "{a}.{n}", "({l})", "({r})", "({U})"],
}
WORDS = [
    "ONE",
    "TWO",
    "THREE",
    "FOUR",
    "FIVE",
    "SIX",
    "SEVEN",
    "EIGHT",
    "NINE",
    "TEN",
    "ELEVEN",
    "TWELVE",
    "THIRTEEN",
]


def roman(n: int) -> str:
    out = ""
    for v, s in ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out, n = out + s, n - v
    return out


def make_label(fmt: str, n: int, path: list[int]) -> str:
    a, b = ([*path, 0, 0])[:2]
    letter = chr(96 + min(n, 26))
    return fmt.format(
        n=n,
        a=a,
        b=b,
        l=letter,
        U=letter.upper(),
        r=roman(n).lower(),
        R=roman(n),
        W=WORDS[min(n, 13) - 1],
    )


def full_label(label: str, parent: Block | None) -> str:
    """Join labels from the top; see FORMAT.md."""
    if label.startswith("(") or re.fullmatch(r"[a-z]+\)", label):
        inherits = parent is not None and re.match(r"[\d(]", parent.full)
        return (parent.full if parent and inherits else "") + label
    return re.sub(r"^(Section|Clause|§)\s+", "", label).rstrip(".")


HF: dict[str, tuple[dict[str, str], dict[str, str] | None]] = {
    # slots: h/f = header/footer, l/c/r = left/centre/right
    "plain": ({"fc": "{p}"}, None),
    "none": ({}, None),
    "pagexy": ({"fr": "Page {p} of {n}", "fl": "{ref}"}, None),
    "header": ({"hl": "{short}", "hr": "{ref}", "fc": "Page {p} of {n}"}, None),
    "conf": ({"hc": "CONFIDENTIAL", "fc": "- {p} -"}, None),
    "oddeven": (
        {"hr": "{short}", "fr": "{p}", "fl": "{ref}"},
        {"hl": "{ref}", "fl": "{p}", "fr": "Execution version"},
    ),
    "draft": (
        {"hr": "Draft (3): {date}", "hl": "Subject to contract", "fc": "{p}", "fr": "{ref}"},
        None,
    ),
    "test_box": (
        {"hc": "{short} | {ref}", "fl": "Initials: ______ / ______", "fr": "{p}/{n}"},
        None,
    ),
    "test_oddeven": (
        {"hl": "Privileged and Confidential", "hr": "{p}"},
        {"hl": "{p}", "hr": "{short}"},
    ),
    "test_foot": ({"fl": "{ref} v7", "fc": "Printed on {date}", "fr": "Page {p}"}, None),
}


def furniture_slots(doc: Doc, page: int, date: str = "14 March 2025") -> dict[str, str]:
    """Header/footer templates that apply to a page, with {p} and {n} still open."""
    if doc.spec.first_plain and page == 1:
        return {}
    odd, even = HF[doc.spec.hf]
    slots = even if even is not None and page % 2 == 0 else odd
    return {
        k: v.replace("{ref}", doc.ref).replace("{short}", doc.short).replace("{date}", date)
        for k, v in slots.items()
    }


class Writer:
    """Expands the wording templates of ``synth_text``."""

    def __init__(self, rng: random.Random, spec: Spec, bank: str) -> None:
        self.rng, self.spec, self.bank = rng, spec, bank
        self.customer, self.supplier = rng.choice(T.TERMS[bank])
        self.refs: list[str] = []
        self.refs_before: list[str] = []
        self.sched = "the Order Form"
        us = spec.opening == "us"
        self.word = (
            "Section"
            if us or "section" in spec.scheme or spec.scheme in ("article", "sign")
            else "clause"
        )
        self.law = rng.choice(
            ["the State of Delaware", "the State of New York", "the State of Ohio"]
            if us
            else ["England and Wales", "Scotland", "Northern Ireland"]
        )
        self.us = us

    def date(self) -> str:
        r = self.rng
        day, month, year = (
            r.randint(1, 28),
            r.choice(["January", "March", "April", "June", "September", "November"]),
            r.randint(2023, 2026),
        )
        return f"{month} {day}, {year}" if self.us else f"{day} {month} {year}"

    def _fill(self, m: re.Match[str]) -> str:
        r, key = self.rng, m.group(1)
        if key == "C":
            return self.customer
        if key == "S":
            return self.supplier
        if key == "N":
            w, n = r.choice(
                [
                    ("ten", 10),
                    ("fourteen", 14),
                    ("twenty", 20),
                    ("thirty", 30),
                    ("forty-five", 45),
                    ("sixty", 60),
                    ("ninety", 90),
                ]
            )
            return r.choice([f"{w} ({n})", str(n), w])
        if key == "M":
            cur = "$" if self.us else "£"
            return cur + r.choice(
                ["250,000", "500,000", "1,000,000", "2,500,000", "75,000", "10,000,000"]
            )
        if key == "P":
            return r.choice(["2", "3", "4", "10", "25", "110", "1.5"])
        if key == "D":
            return self.date()
        if key == "SCH":
            return self.sched
        if key == "LAW":
            return self.law
        if key == "X_ABOVE":
            return (
                f"{self.word[0].upper()}{self.word[1:]} {r.choice(self.refs_before or self.refs)}"
            )
        if self.refs_before and r.random() < 0.35:
            return f"{self.word} {r.choice(self.refs_before)} above"
        return f"{self.word} {r.choice(self.refs)}" if self.refs else "this Agreement"

    def __call__(self, s: str) -> str:
        s = re.sub(r"\[([^\]]*\|[^\]]*)\]", lambda m: self.rng.choice(m.group(1).split("|")), s)
        s = re.sub(r"\{(\w+)\}", self._fill, s)
        if self.spec.curly:
            s = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", s).replace("'", "\u2019")
        return s


def deco(text: str, how: str) -> str:
    return text.upper() if "C" in how else text


def build(spec: Spec, bank: str) -> Doc:
    """Plan one document: content, numbering, layout sections."""
    rng = random.Random(f"{bank}-{spec.name}-{spec.seed}")
    w = Writer(rng, spec, bank)
    fmts = SCHEMES[spec.scheme]
    blocks: list[Block] = []
    pending: list[tuple[Block, str]] = []  # texts expanded once all labels are known

    def add(b: Block, raw: str = "") -> Block:
        blocks.append(b)
        if raw:
            pending.append((b, raw))
        return b

    def para(raw: str, level: int = 1, **kw: Any) -> Block:
        return add(Block("para", level=level, **kw), raw)

    def clause(
        level: int,
        label: str,
        parent: Block | None,
        title: str | None,
        mode: str,
        style: str,
        raw: str,
    ) -> Block:
        """One labelled clause; with an own-line heading its text follows as a separate paragraph."""
        head = deco(title, style) if title and mode != "none" else None
        b = Block(
            "clause",
            level=level,
            label=label,
            full=full_label(label, parent),
            parent=parent.full if parent else None,
            title=head,
        )
        flags = "".join(ch for ch in style if ch in "bui")
        add(b)
        if head:
            stop = "." if mode == "runin" and raw else ""
            b.runs = (
                [Run(head, flags), Run(stop, flags.replace("u", ""))]
                if stop
                else [Run(head, flags)]
            )
            b.label_style = "b" if "b" in style else ""
            if mode == "own" and raw:
                para(raw, level)
                return b
        if raw:
            pending.append((b, raw))
        return b

    def items(
        entries: list[T.Item], level: int, parent: Block, path: list[int], use: list[str]
    ) -> None:
        for i, e in enumerate(entries, 1):
            raw, subs = (e, []) if isinstance(e, str) else e
            b = clause(level, make_label(use[level], i, path), parent, None, "none", "", raw)
            items(subs, level + 1, b, [*path, i], use)

    # -- opening ---------------------------------------------------------------------------
    party_a, party_b = rng.choice(T.PARTIES[bank])
    title = rng.choice(T.TITLES[bank])
    shown = title.upper() if rng.random() < 0.7 else title
    head_style = spec.deco0
    date = w.date()
    sections: list[Section] = []
    if spec.cover:
        add(Block("center", [Run(f"DATED {date}")], space=8))
        add(Block("title", [Run(shown, "b")], size=1.6, space=12))
        for t, style in (("between", "i"), (party_a, "b"), ("and", "i"), (party_b, "b")):
            add(Block("center", [Run(t, style)], space=5))
        sections.append(Section(list(blocks)))
        blocks.clear()
    toc_section: Section | None = None
    if spec.toc:
        toc_section = Section([], new_page=bool(sections))
        sections.append(toc_section)
    first_body = len(sections)
    if not spec.cover:
        add(Block("title", [Run(shown, "b")], size=1.35, space=0))
    title_end = len(blocks) if spec.title_span else 0

    def small_heading(text: str) -> None:
        add(
            Block(
                "heading",
                [Run(deco(text, head_style), "b" if "b" in head_style else "u")],
                align="center" if spec.center0 else "left",
                space=1.6,
            )
        )

    if spec.opening == "uk":
        para(f"This Agreement is made on {date}.", 0)
        small_heading("Parties")
        role = (
            "a company registered in England with number {num} whose registered office is at {addr}"
        )
        for i, (p, term) in enumerate(((party_a, w.customer), (party_b, w.supplier)), 1):
            addr = rng.choice(
                [
                    "7 Tanner Street, Leeds LS1 4QT",
                    "Unit 12, Orchard Way, Bristol BS3 2LB",
                    "The Old Granary, Station Road, York YO1 6HT",
                ]
            )
            desc = role.replace("{num}", f"0{rng.randint(1000000, 9999999)}").replace(
                "{addr}", addr
            )
            clause(
                1,
                f"({i})",
                None,
                None,
                "none",
                "",
                f'{p}, {desc} (the "{term}")' + ("; and" if i == 1 else "."),
            )
        small_heading("Background")
        for i, r in enumerate(T.RECITALS_DEV if bank == "dev" else T.RECITALS_TEST):
            clause(1, f"({chr(65 + i)})", None, None, "none", "", r)
        small_heading("Agreed terms")
    elif spec.opening == "us":
        para(
            f'This {title} (this "Agreement") is entered into as of {date} by and between {party_a} (the "{w.customer}") and {party_b} (the "{w.supplier}").',
            0,
        )
        small_heading("Recitals")
        for r in T.RECITALS_DEV if bank == "dev" else T.RECITALS_TEST:
            para("WHEREAS, " + r[0].lower() + r[1:-1] + ";", 0)
        para(
            "NOW, THEREFORE, in consideration of the mutual promises set out below, the parties agree as follows:",
            0,
        )

    # -- numbered body ---------------------------------------------------------------------
    pool = list(T.BANK_DEV if bank == "dev" else T.BANK_TEST)
    chosen = sorted(rng.sample(range(len(pool)), min(spec.topics, len(pool))))
    topics: list[T.Topic] = [pool[i] for i in chosen]
    if spec.defs:
        topics.insert(0, ("Definitions", []))
    long_at = rng.randrange(1, len(topics)) if spec.longlist else -1
    deep_at = rng.randrange(1, len(topics)) if spec.deep else -1
    trap_at = set(rng.sample(range(1, len(topics)), min(spec.traps, len(topics) - 1)))
    span_at = len(topics) // 2 if spec.span_table else -1
    cuts: list[int] = []  # block indexes around a full-width table
    use = fmts

    def table(kind: str, spanning: bool = False) -> None:
        cap, header, rows = rng.choice(T.TABLES[bank])
        para(cap, 0 if spanning else 1)
        body = [[w(x).replace("£", "$") if w.us else w(x) for x in r] for r in rows]
        add(Block("table", rows=[header, *body], ruled=kind, repeat_header=rng.random() < 0.6))

    for n, (name, clauses) in enumerate(topics, 1):
        lab = make_label(use[0], n, [])
        if spec.h0 == "runin" and clauses:
            t, text, its, tail = clauses[0]
            top = clause(0, lab, None, name, "runin", head_style, text)
            items(its, 1, top, [n], use)
            if tail:
                para(tail, 0)
            for t, text, its, _ in clauses[1:4]:
                if not its:
                    para(text, 0)
            continue
        top = clause(0, lab, None, name, "own", head_style, "")
        top.stack = spec.stack
        top.align = "center" if spec.center0 else "left"
        top.space = 1.8
        if name == "Definitions":
            one = clause(
                1,
                make_label(use[1], 1, [n]),
                top,
                "Defined terms",
                spec.h1,
                spec.deco1,
                "In this Agreement the following terms have the meanings given to them below:",
            )
            for term, meaning in T.DEFS_DEV if bank == "dev" else T.DEFS_TEST:
                d = para("", 1)
                d.runs = [
                    Run(f"\u201c{term}\u201d" if spec.curly else f'"{term}"', "b"),
                    Run(" means "),
                ]
                pending.append((d, meaning))
            two = clause(
                1,
                make_label(use[1], 2, [n]),
                top,
                "Interpretation",
                spec.h1,
                spec.deco1,
                "In this Agreement, unless the context requires otherwise:",
            )
            items(
                [
                    "headings are for convenience only and do not affect meaning;",
                    "the singular includes the plural and the other way round; and",
                    "a reference to a statute is to that statute as amended or re-enacted from time to time.",
                ],
                2,
                two,
                [n, 2],
                use,
            )
            del one
            continue
        todo = list(clauses)
        if n - 1 == long_at:
            lead, entries = T.LONG_LISTS[bank]
            todo.append(
                (
                    "Restricted acts" if bank == "dev" else "Monthly report",
                    lead,
                    [*entries[: spec.longlist - 1], entries[-1]],
                    "",
                )
            )
        if n - 1 == deep_at:
            todo.insert(1, T.DEEP[bank])
        for k, (t, text, its, tail) in enumerate(todo, 1):
            b = clause(1, make_label(use[1], k, [n]), top, t, spec.h1, spec.deco1, text)
            items(its, 2, b, [n, k], use)
            if tail:
                para(tail, 1)
            if k == 2 and n - 1 in trap_at:
                para(rng.choice(T.TRAPS), 1)
        if n - 1 == span_at:
            cuts.append(len(blocks))
            table(spec.tables[0], True)
            cuts.append(len(blocks))
    main_end = len(blocks)

    # -- signature -------------------------------------------------------------------------
    if spec.sig:
        para(
            "The parties have signed this Agreement on the date stated at its beginning.",
            0,
            space=2,
        )
        cols = []
        for p in (party_a, party_b):
            who = rng.choice(T.SIGNATORIES)
            cols.append(
                [
                    f"Signed for and on behalf of {p}" if spec.opening == "uk" else p.upper(),
                    "By: ____________________",
                    f"Name: {who}",
                    f"Title: {rng.choice(['Director', 'President', 'Chief Executive', 'Authorised signatory'])}",
                    "Date: ___________________",
                ]
            )
        if spec.sig == "side":
            add(Block("signature", columns=cols, space=2))
        else:
            for col in cols:
                add(Block("signature", columns=[col], space=3))
    sig_end = len(blocks)

    # -- schedules -------------------------------------------------------------------------
    sched_starts: list[int] = []
    sched_labels: list[str] = []
    s_topics = T.SCHEDULE_TOPICS[bank]
    s_fmts = (
        ["", "{n}.", "({l})", "({r})", "({U})"]
        if spec.sched_sub == "letters"
        else ["", "{n}.", "{a}.{n}", "({l})", "({r})"]
    )
    for s in range(1, spec.schedules + 1):
        sched_starts.append(len(blocks))
        lab = f"{spec.sched_word} " + (
            chr(64 + s) if spec.sched_word.lower() in ("exhibit", "appendix") else str(s)
        )
        sched_labels.append(lab)
        name, clauses = s_topics[(s - 1) % len(s_topics)]
        sch = Block(
            "clause",
            [Run(deco(name, head_style), "b")],
            label=lab,
            label_style="b",
            full=lab,
            title=deco(name, head_style),
            stack=spec.sched_sep == "\n",
            align="center",
            size=1.1,
            space=0,
        )
        if spec.sched_sep not in ("\n", " "):
            sch.runs.insert(0, Run(spec.sched_sep.strip() + " ", "b"))
        add(sch)
        above = sch
        half = len(clauses) // 2 if spec.parts and s == 1 else -1
        number = 0
        for k, (t, text, its, tail) in enumerate(clauses):
            if spec.parts and s == 1 and k in (0, half):
                pname = "General requirements" if k == 0 else "Further requirements"
                above = clause(0, f"Part {'A' if k == 0 else 'B'}", sch, pname, "own", "b", "")
                above.align = "center"
                number = 0
            number += 1
            if spec.sched_sub == "letters":
                b = clause(1, make_label(s_fmts[1], number, []), above, t, "runin", "b", text)
                items(its, 2, b, [number], s_fmts)
            else:
                b = clause(1, make_label(s_fmts[1], number, []), above, t, "own", "b", "")
                sub = clause(2, make_label(s_fmts[2], 1, [number]), b, None, "none", "", text)
                items(its, 3, sub, [number, 1], s_fmts)
            if tail:
                para(tail, 1)
        if s - 1 < len(spec.tables):
            table(spec.tables[s - 1])
    big_start = len(blocks)
    if spec.big_table:
        add(
            Block(
                "heading", [Run(deco("Asset register", head_style), "b")], align="center", space=0
            )
        )
        para(
            "The assets made available for the purposes of this Agreement are listed below, with the value of each at the date of the last stock-take.",
            0,
        )
        header = ["No.", "Description", "Location", "Serial number", "Value"]
        kinds = [
            "Pallet truck, hand-operated",
            "Laser printer",
            "Label printer with spare ribbon and mounting bracket",
            "Rack-mounted server",
            "Barcode reader (wireless)",
            "Forklift, 2.5 tonne",
            "Work bench",
            "Uninterruptible power supply, including replacement battery set",
        ]
        places = ["Main store", "Loading bay 2", "Office, first floor", "Workshop", "Data room"]
        cur = "$" if w.us else "£"
        rows = [
            [
                str(i),
                rng.choice(kinds),
                rng.choice(places),
                f"{rng.choice('ABCDEFG')}{rng.randint(10000, 99999)}",
                f"{cur}{rng.randint(80, 9000):,}.00",
            ]
            for i in range(1, spec.big_table + 1)
        ]
        add(
            Block(
                "table",
                rows=[header, *rows],
                ruled=spec.tables[-1] if spec.tables else "grid",
                repeat_header=True,
            )
        )

    # -- expand texts now that labels exist ------------------------------------------------
    order = {id(b): i for i, b in enumerate(blocks)}
    if sched_labels:
        w.sched = sched_labels[-1 if spec.schedules > 1 else 0]
    refs = [
        (i, b.full)
        for i, b in enumerate(blocks[:main_end])
        if b.kind == "clause" and re.match(r"\d", b.full) and b.level <= 2
    ]
    deep_refs = [r for r in refs if not r[1].isdigit()] or refs
    w.refs = [r for _, r in deep_refs]
    for b, raw in pending:
        at = order.get(id(b), 0)
        w.refs_before = [r for i, r in deep_refs if i < at]
        text = w(raw).strip()
        if b.runs and not b.runs[-1].text.endswith(" "):
            text = " " + text
        b.runs.append(Run(text))
    blocks_all = [b for b in blocks if b.runs or b.kind != "para"]

    # -- footnotes -------------------------------------------------------------------------
    notes: list[str] = []
    if spec.notes:
        cands = [
            b
            for b in blocks[title_end:main_end]
            if b.kind in ("para", "clause") and len(b.text) > 120
        ]
        for b in sorted(rng.sample(cands, min(spec.notes, len(cands))), key=lambda x: order[id(x)]):
            notes.append(w(T.FOOTNOTES[bank][len(notes) % len(T.FOOTNOTES[bank])]))
            b.runs[-1].note = len(notes)

    # -- sections --------------------------------------------------------------------------
    def part(lo: int, hi: int, **kw: Any) -> None:
        chunk = [b for b in blocks[lo:hi] if b.runs or b.kind != "para"]
        if chunk:
            sections.append(Section(chunk, **kw))

    del blocks_all
    broke = first_body > 0
    if spec.cols > 1 and title_end:
        part(0, title_end, new_page=broke)
        broke = False
    lo = title_end if spec.cols > 1 else 0
    for i, cut in enumerate(cuts):
        part(lo, cut, cols=1 if i % 2 else spec.cols, new_page=broke)
        lo, broke = cut, False
    part(lo, main_end, cols=spec.cols, new_page=broke)
    part(main_end, sig_end, new_page=spec.cols > 1 and spec.renderer == "rl")
    bounds = [*sched_starts, big_start]
    for a, b_ in pairwise(bounds):
        part(a, b_, new_page=True)
    if spec.big_table:
        part(big_start, len(blocks), new_page=True, landscape=bool(spec.land))

    if toc_section is not None:
        toc_section.blocks.append(Block("toc", [Run("CONTENTS", "b")], label="heading"))
        for s_ in sections:
            for b in s_.blocks:
                if b.kind == "clause" and (
                    b.level == 0 and not b.full.startswith("Part") and b.title
                ):
                    toc_section.blocks.append(Block("toc", [Run(b.title)], label=b.label))
                    toc_section.blocks[-1].toc_target = id(b)
    doc = Doc(
        spec,
        sections,
        notes,
        ref=f"{rng.choice(['LEGAL', 'HM', 'DOC', 'KT'])}-{rng.randint(1000, 99999)}.{rng.randint(1, 9)}",
        short=title,
        bank=bank,
    )
    ids = {}
    for i, b in enumerate(doc.blocks()):
        b.id = i
        ids[id(b)] = i
    for b in doc.blocks():
        if b.kind == "toc" and b.toc_target != -1:
            b.toc_target = ids[b.toc_target]
    return doc


# =============================================================================== truth


def words(s: str) -> list[str]:
    return s.split()


def block_text(b: Block) -> str:
    return " ".join(words(f"{b.label} {b.text}"))


def truth(doc: Doc, lay: Layout, pdf_name: str, seed: int) -> dict[str, Any]:
    body: list[str] = []
    soft: list[list[int]] = []
    clauses: list[dict[str, Any]] = []
    headings: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []
    for b in doc.blocks():
        page = lay.first.get(b.id, 1)
        if b.kind == "table":
            tables.append(
                {
                    "page": page,
                    "pages": list(range(page, lay.last.get(b.id, page) + 1)),
                    "rows": b.rows,
                }
            )
        elif b.kind == "signature":
            body += [line for col in b.columns for line in col]
        elif b.kind == "toc":
            target = lay.first.get(b.toc_target)
            contents.append(
                {
                    "text": block_text(replace(b, label=""))
                    if target is None
                    else f"{block_text(b)} {target}",
                    "page": page,
                }
            )
        else:
            if b.stack:
                soft.append([len(body), len(words(b.label))])
            body.append(block_text(b))
        if b.kind in ("title", "heading"):
            headings.append({"text": " ".join(words(b.text)), "page": page})
        if b.kind == "clause":
            clauses.append(
                {
                    "label": b.label,
                    "full": b.full,
                    "parent": b.parent,
                    "title": b.title,
                    "starts": " ".join(words(b.text)[:8]),
                    "page": page,
                }
            )
    furniture: list[dict[str, Any]] = []
    for p in range(1, lay.n_pages + 1):
        for slot, tpl in furniture_slots(doc, p).items():
            furniture.append(
                {
                    "page": p,
                    "kind": "header" if slot[0] == "h" else "footer",
                    "text": tpl.format(p=p, n=lay.n_pages),
                }
            )
        for text, kind in ((doc.spec.stamp, "stamp"), (doc.spec.watermark, "watermark")):
            if text:
                furniture.append({"page": p, "kind": kind, "text": text})
        furniture += [f for f in lay.extra if f["page"] == p]
    return {
        "pdf": pdf_name,
        "source": f"synth.py {doc.bank}/{doc.spec.name} renderer={doc.spec.renderer} seed={seed} (MIT, original text)",
        "scan": False,
        "pages": list(range(1, lay.n_pages + 1)),
        "body": body,
        "clauses": clauses,
        "headings": headings,
        "furniture": furniture,
        "footnotes": [
            {"page": lay.note.get(i, 1), "mark": str(i), "text": t}
            for i, t in enumerate(doc.notes, 1)
        ],
        "tables": tables,
        "contents": contents,
        "soft_breaks": soft,
    }


# =============================================================================== shared layout

PAGES = {"A4": (595.28, 841.89), "Letter": (612.0, 792.0), "Legal": (612.0, 1008.0)}
FONT_CSS = {
    "serif": "Liberation Serif",
    "sans": "Liberation Sans",
    "caladea": "Caladea",
    "carlito": "Carlito",
    "mono": "Liberation Mono",
    "times": "Liberation Serif",
    "helv": "Liberation Sans",
}


def geometry(spec: Spec, b: Block) -> tuple[float, float | None, float]:
    """X of the label, x of the first text line (None = right after the label), x of further lines."""
    if (
        b.align == "center"
        or b.kind in ("title", "center", "heading")
        or (b.kind == "para" and b.level == 0)
    ):
        return 0, None, 0
    unit = spec.size * (1.9 if spec.cols > 1 else 2.7)
    fmt = SCHEMES[spec.scheme][min(b.level, 4)]
    wide = (
        spec.size * 5.6
        if fmt.startswith(("Section", "ARTICLE", "Article", "Clause"))
        else unit * 1.15
    )
    if spec.indent == "gutter":
        return 0, wide, wide
    if spec.indent == "flush":
        return 0, None, 0
    if spec.indent == "first":
        return (0 if b.level == 0 else unit * (0.3 + 0.7 * b.level)), None, 0
    base = (
        spec.size * 5.6
        if SCHEMES[spec.scheme][1].startswith("Section") and b.level
        else unit * 1.15
    )
    if b.level <= 1:
        return 0, (wide if b.level == 0 else base), (wide if b.level == 0 else base)
    left = base + unit * (b.level - 2)
    if b.label.count(".") == 2:  # 1.1.1 needs more room
        return left, left + unit * 1.35, left + unit * 1.35
    return left, left + unit, left + unit


def is_justified(spec: Spec, b: Block) -> bool:
    return spec.justify and b.kind in ("para", "clause") and not b.stack and b.align != "center"


VOWELS = "aeiouy"
DIGRAPHS = {
    "th",
    "sh",
    "ch",
    "ph",
    "ck",
    "wh",
    "gh",
    "qu",
    "tr",
    "pr",
    "br",
    "pl",
    "bl",
    "cl",
    "cr",
    "gr",
    "dr",
    "fr",
    "fl",
    "st",
    "ng",
}


BAD_ENDS = {
    "ted",
    "ged",
    "ces",
    "ses",
    "ded",
    "ned",
    "sed",
    "ges",
    "les",
    "lly",
    "ble",
    "der",
    "ties",
    "res",
    "ved",
    "ves",
    "red",
}


def syllable_breaks(word: str) -> list[int]:
    """Plausible English break points (a small rule set, good enough for typesetting tests)."""
    w = word.lower()
    if len(w) < 7 or not w.isalpha():
        return []
    out = []
    for i in range(3, len(w) - 2):
        a, b_ = w[i - 1], w[i]
        if (
            b_ in VOWELS
            or w[i - 1 : i + 1] in DIGRAPHS
            or not any(v in VOWELS for v in w[i + 1 : i + 3])
            or w[i:] in BAD_ENDS
            or not re.search("[aeiou].|y.", w[i:])
        ):
            continue
        if a in VOWELS or (w[i - 2] in VOWELS and w[i + 1 : i + 2] and w[i + 1] in VOWELS):
            out.append(i)
    return out


def soft_hyphenate(text: str) -> str:
    def sub(m: re.Match[str]) -> str:
        s, last = "", 0
        for i in syllable_breaks(m.group()):
            s, last = s + m.group()[last:i] + "\u00ad", i
        return s + m.group()[last:]

    return re.sub(r"[A-Za-z]{7,}", sub, text)


# =============================================================================== reportlab

_LIB = "/usr/share/fonts/truetype/liberation/Liberation"
_CROS = "/usr/share/fonts/truetype/crosextra/"
TTF = {
    "serif": _LIB + "Serif",
    "sans": _LIB + "Sans",
    "mono": _LIB + "Mono",
    "caladea": _CROS + "Caladea",
    "carlito": _CROS + "Carlito",
}
BUILTIN = {
    "times": ("Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"),
    "helv": ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique"),
}


def rl_font(family: str, style: str) -> str:
    i = ("b" in style) + 2 * ("i" in style)
    if family in BUILTIN:
        return BUILTIN[family][i]
    name = f"{family}-{i}"
    if name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(
            TTFont(name, f"{TTF[family]}-{('Regular', 'Bold', 'Italic', 'BoldItalic')[i]}.ttf")
        )
    return name


@dataclass
class Piece:
    text: str
    font: str
    size: float
    underline: bool = False
    note: int = 0

    @property
    def width(self) -> float:
        return float(pdfmetrics.stringWidth(self.text, self.font, self.size))


Word = list[Piece]


@dataclass
class Line:
    words: list[Word] = field(default_factory=list)
    width: float = 0
    last: bool = False


def word_width(w: Word) -> float:
    return sum(p.width for p in w)


def split_word(w: Word, at: int, hyphen: str) -> tuple[Word, Word]:
    left: Word = []
    right: Word = []
    pos = 0
    for p in w:
        n = len(p.text)
        if pos + n <= at:
            left.append(p)
        elif pos >= at:
            right.append(p)
        else:
            left.append(replace(p, text=p.text[: at - pos], note=0))
            right.append(replace(p, text=p.text[at - pos :]))
        pos += n
    if hyphen and left:
        left[-1] = replace(left[-1], text=left[-1].text + hyphen)
    return left, right


def to_words(runs: list[Run], family: str, size: float) -> list[Word]:
    out: list[Word] = []
    glue = False
    for r in runs:
        for tok in re.split(r"( +)", r.text):
            if not tok:
                continue
            if tok.isspace():
                glue = False
                continue
            p = Piece(tok, rl_font(family, r.style), size, "u" in r.style)
            if glue:
                out[-1].append(p)
            else:
                out.append([p])
            glue = True
        if r.note and out:
            out[-1].append(Piece(str(r.note), rl_font(family, ""), size * 0.62, note=r.note))
    return out


def break_lines(ws: list[Word], first: float, rest: float, hyphenate: bool) -> list[Line]:
    """Greedy line breaking, with hyphenation and a liking for cross-reference numbers at line starts."""
    lines: list[Line] = []
    cur = Line()
    space = pdfmetrics.stringWidth(" ", ws[0][0].font, ws[0][0].size) if ws else 3
    queue = list(ws)
    prev = ""
    while queue:
        w = queue.pop(0)
        text = "".join(p.text for p in w)
        limit = rest if lines else first
        room = limit - cur.width - (space if cur.words else 0)
        ref_start = prev in ("clause", "Section") and text[:1].isdigit() and cur.width > 0.8 * limit
        if word_width(w) <= room and not ref_start:
            cur.width += word_width(w) + (space if cur.words else 0)
            cur.words.append(w)
            prev = text
            continue
        if not ref_start:
            cuts = [(m.end(), "") for m in re.finditer(r"(?<=[A-Za-z])-(?=[A-Za-z])", text)]
            core = re.match(r"\W*", text)
            start = core.end() if core else 0
            stem = re.match(r"[A-Za-z]+", text[start:])
            if hyphenate and stem and not cuts:
                cuts += [(start + i, "-") for i in syllable_breaks(stem.group())]
            for at, hy in sorted(cuts, reverse=True):
                left, right = split_word(w, at, hy)
                if word_width(left) <= room:
                    cur.width += word_width(left) + (space if cur.words else 0)
                    cur.words.append(left)
                    w = right
                    break
        if cur.words:
            lines.append(cur)
            cur = Line()
            queue.insert(0, w)
            prev = ""
        else:  # a word wider than the column: let it stick out
            cur.words.append(w)
            cur.width = word_width(w)
            lines.append(cur)
            cur = Line()
    if cur.words:
        lines.append(cur)
    if lines:
        lines[-1].last = True
    return lines


@dataclass
class RlPage:
    size: tuple[float, float]
    rotate: int = 0
    ops: list[tuple[float, float, Callable[[Canvas], None]]] = field(default_factory=list)
    notes: list[int] = field(default_factory=list)
    bottom: float = 72
    count: int = 0


class RlRenderer:
    """Paragraph, column, table and footnote layout on a bare canvas, so every position is known."""

    def __init__(self, doc: Doc, toc_pages: dict[int, int]) -> None:
        self.doc, self.spec, self.toc_pages = doc, doc.spec, toc_pages
        self.pages: list[RlPage] = []
        self.lay = Layout()
        self.leading = self.spec.size * self.spec.lead
        if self.spec.linenum == "pleading":  # text sits on the 28 printed lines
            self.leading = (PAGES[self.spec.page][1] - 2 * self.spec.margin) / 28
        self.cols, self.col = 1, 0
        self.top = self.y = 0.0

    # -- page and column handling
    def new_page(self, landscape: bool = False) -> None:
        w, h = PAGES[self.spec.page]
        rot = self.spec.rotate_all
        if landscape:
            w, h = h, w
            rot = {"rot90": 90, "rot270": 270}.get(self.spec.land, 0)
        self.pages.append(RlPage((w, h), rot, bottom=self.spec.margin))
        self.landscape = landscape
        self.col = 0
        self.top = self.y = h - self.spec.margin

    @property
    def page(self) -> RlPage:
        return self.pages[-1]

    @property
    def gutter(self) -> float:
        return 22

    @property
    def col_width(self) -> float:
        return (
            self.page.size[0] - 2 * self.spec.margin - self.gutter * (self.cols - 1)
        ) / self.cols

    @property
    def x0(self) -> float:
        return self.spec.margin + self.col * (self.col_width + self.gutter)

    def advance(self) -> None:
        if self.col + 1 < self.cols:
            self.col += 1
            self.y = self.top
        else:
            self.new_page(self.landscape)

    def note_height(self, n: int) -> float:
        size = self.spec.size * 0.8
        lines = break_lines(
            to_words([Run(f"{n} " + self.doc.notes[n - 1])], self.spec.font, size),
            self.full_width,
            self.full_width,
            False,
        )
        return len(lines) * size * 1.2 + 2

    @property
    def full_width(self) -> float:
        return self.page.size[0] - 2 * self.spec.margin

    # -- drawing
    def draw_line(self, line: Line, x: float, y: float, width: float, mode: str) -> None:
        ws = line.words
        space = pdfmetrics.stringWidth(" ", ws[0][0].font, ws[0][0].size)
        gap = space
        if mode == "justify" and not line.last and len(ws) > 1:
            gap = space + (width - line.width) / (len(ws) - 1)
        elif mode == "center":
            x += (width - line.width) / 2
        elif mode == "right":
            x += width - line.width
        parts: list[tuple[float, Piece, str]] = []
        for i, w in enumerate(ws):
            for k, p in enumerate(w):
                tail = " " if self.spec.word_spaces and k == len(w) - 1 and i < len(ws) - 1 else ""
                parts.append((x, p, tail))
                x += p.width
            x += gap

        def op(c: Canvas) -> None:
            c.setFillGray(0)
            for px, p, tail in parts:
                c.setFont(p.font, p.size)
                c.drawString(px, y + (self.spec.size * 0.35 if p.note else 0), p.text + tail)
                if p.underline:
                    c.setLineWidth(0.6)
                    c.line(px, y - 1.5, px + p.width, y - 1.5)

        self.page.ops.append((y, parts[0][0], op))

    def text_op(
        self,
        x: float,
        y: float,
        text: str,
        font: str,
        size: float,
        gray: float = 0,
        anchor: str = "l",
    ) -> None:
        def op(c: Canvas) -> None:
            c.setFillGray(gray)
            c.setFont(font, size)
            {"l": c.drawString, "c": c.drawCentredString, "r": c.drawRightString}[anchor](
                x, y, text
            )

        self.page.ops.append((y, x, op))

    def rule(self, x1: float, y1: float, x2: float, y2: float, width: float = 0.6) -> None:
        def op(c: Canvas) -> None:
            c.setLineWidth(width)
            c.line(x1, y1, x2, y2)

        self.page.ops.append((y1, x1, op))

    def mark(self, b: Block) -> None:
        self.lay.first.setdefault(b.id, len(self.pages))
        self.lay.last[b.id] = len(self.pages)

    # -- blocks
    def paragraph(self, b: Block) -> None:
        s = self.spec
        size, lead = s.size * b.size, self.leading * (1 if s.linenum == "pleading" else b.size)
        label_x, first_x, text_x = geometry(s, b)
        label = [Run(b.label, b.label_style)] if b.label else []
        width = self.col_width
        groups: list[list[Line]] = []
        if b.stack:
            for runs in (label, b.runs):
                groups.append(break_lines(to_words(runs, s.font, size), width, width, False))
        elif first_x is None:
            sep = [Run("  ")] if label else []
            groups.append(
                break_lines(
                    to_words(label + sep + b.runs, s.font, size),
                    width - label_x,
                    width - text_x,
                    s.hyphen,
                )
            )
        else:
            lw = word_width(to_words(label, s.font, size)[0]) if label else 0
            if label and " " in b.label:
                lw = pdfmetrics.stringWidth(b.label, rl_font(s.font, b.label_style), size)
            first_x = max(first_x, label_x + lw + 4) if label else text_x
            groups.append(
                break_lines(
                    to_words(b.runs, s.font, size), width - first_x, width - text_x, s.hyphen
                )
            )
        lines = [ln for g in groups for ln in g]
        self.y -= (
            s.gap * b.space
            if self.y < self.top or self.y < self.page.size[1] - s.margin - 1 or b.space >= 5
            else 0
        )
        keep = (
            3
            if b.kind == "heading" or (b.kind == "clause" and b.title and len(lines) <= 2)
            else min(2, len(lines))
        )
        if self.y - keep * lead < self.page.bottom:
            self.advance()
        mode = (
            "center"
            if b.align == "center" or b.kind in ("title", "center") or b.stack
            else "justify"
            if is_justified(s, b)
            else "left"
        )
        for i, ln in enumerate(lines):
            notes = [p.note for w in ln.words for p in w if p.note]
            extra = sum(self.note_height(n) for n in notes) + (
                10 if notes and not self.page.notes else 0
            )
            if self.y - lead - extra < self.page.bottom:
                self.advance()
            self.page.bottom += extra
            self.page.notes += notes
            for n in notes:
                self.lay.note[n] = len(self.pages)
            self.y -= lead
            x = text_x if i else (label_x if first_x is None else first_x)
            if i == 0 and b.label and first_x is not None and not b.stack:
                self.text_op(
                    self.x0 + label_x, self.y, b.label, rl_font(s.font, b.label_style), size
                )
            self.draw_line(ln, self.x0 + x, self.y, width - x, mode)
            self.mark(b)
            if s.linenum == "every":
                self.page.count += 1
                self.text_op(
                    s.margin - 18, self.y, str(self.page.count), rl_font(s.font, ""), 7, 0.3, "r"
                )

    def toc(self, b: Block) -> None:
        s = self.spec
        if self.y - self.leading * 1.5 < self.page.bottom:
            self.advance()
        self.y -= self.leading * 1.35
        self.mark(b)
        if b.label == "heading":
            self.text_op(
                self.x0 + self.col_width / 2,
                self.y,
                b.text,
                rl_font(s.font, "b"),
                s.size * 1.1,
                anchor="c",
            )
            self.y -= self.leading * 0.6
            return
        f = rl_font(s.font, "")
        page = str(self.toc_pages.get(b.toc_target, 1))
        right = self.x0 + self.col_width
        tx = self.x0 + max(36, pdfmetrics.stringWidth(b.label, f, s.size) + 10)
        self.text_op(self.x0, self.y, b.label, f, s.size)
        self.text_op(tx, self.y, b.text, f, s.size)
        self.text_op(right, self.y, page, f, s.size, anchor="r")
        start = tx + pdfmetrics.stringWidth(b.text, f, s.size) + 4
        dot = pdfmetrics.stringWidth(".", f, s.size)
        n = int((right - 14 - start) / dot)
        self.text_op(right - 14, self.y, "." * max(n, 3), f, s.size, anchor="r")

    def table(self, b: Block) -> None:
        s = self.spec
        size = s.size * 0.92
        lead = size * 1.2
        longest = [max(min(len(r[c]), 42) for r in b.rows) + 3 for c in range(len(b.rows[0]))]
        total = self.col_width
        widths = [max(total * n / sum(longest), 0) for n in longest]
        # no column narrower than its longest word
        for c in range(len(widths)):
            need = (
                max(
                    pdfmetrics.stringWidth(w, rl_font(s.font, "b"), size)
                    for r in b.rows
                    for w in r[c].split()
                )
                + 11
            )
            if widths[c] < need:
                big = max(range(len(widths)), key=lambda k: widths[k])
                widths[big] -= need - widths[c]
                widths[c] = need
        pad = 4
        self.y -= s.gap

        def draw_row(row: list[str], head: bool) -> None:
            cells = [
                break_lines(
                    to_words([Run(t, "b" if head else "")], s.font, size),
                    widths[c] - 2 * pad,
                    widths[c] - 2 * pad,
                    False,
                )
                for c, t in enumerate(row)
            ]
            h = max(len(c) for c in cells) * lead + 2 * pad
            if self.y - h < self.page.bottom:
                self.advance()
                if b.repeat_header and not head:
                    draw_row(b.rows[0], True)
            x = self.x0
            right = [bool(re.fullmatch(r"[£$][\d,.]+", t)) for t in row]
            for c, cell in enumerate(cells):
                for i, ln in enumerate(cell):
                    self.draw_line(
                        ln,
                        x + pad,
                        self.y - pad - size * 0.85 - i * lead,
                        widths[c] - 2 * pad,
                        "right" if right[c] else "left",
                    )
                if b.ruled == "grid":
                    self.rule(x, self.y, x, self.y - h)
                x += widths[c]
            if b.ruled == "grid":
                self.rule(x, self.y, x, self.y - h)
                self.rule(self.x0, self.y, x, self.y)
            if b.ruled in ("grid", "lines"):
                self.rule(self.x0, self.y - h, x, self.y - h, 1.0 if head else 0.5)
            self.y -= h
            self.mark(b)

        for i, row in enumerate(b.rows):
            draw_row(row, i == 0)
        self.y -= s.gap

    def signature(self, b: Block) -> None:
        s = self.spec
        lead = self.leading * 1.5
        n = max(len(c) for c in b.columns)
        self.y -= s.gap * b.space
        if self.y - (n + 1) * lead < self.page.bottom:
            self.advance()
        w = self.full_width / 2 - 14
        self.mark(b)
        deepest = self.y
        for k, col in enumerate(b.columns):
            y = self.y
            for i, text in enumerate(col):
                for ln in break_lines(
                    to_words([Run(text, "b" if i == 0 else "")], s.font, s.size), w, w, False
                ):
                    y -= self.leading
                    self.draw_line(ln, self.x0 + k * (w + 28), y, w, "left")
                y -= lead - self.leading
            deepest = min(deepest, y)
        self.y = deepest

    # -- whole document
    def run(self) -> None:
        for sec in self.doc.sections:
            if sec.new_page or not self.pages or self.cols > 1:
                self.new_page(sec.landscape)
            self.cols, self.col, self.top = sec.cols, 0, self.y
            for b in sec.blocks:
                if b.kind == "toc":
                    self.toc(b)
                elif b.kind == "table":
                    self.table(b)
                elif b.kind == "signature":
                    self.signature(b)
                else:
                    self.paragraph(b)
        self.lay.n_pages = len(self.pages)

    def write(self, path: Path) -> Layout:
        s = self.spec
        c = Canvas(str(path), invariant=1, pageCompression=1)
        c.setTitle(self.doc.short)
        for no, pg in enumerate(self.pages, 1):
            w, h = pg.size
            c.setPageRotation(pg.rotate)
            c.setPageSize(
                (w, h)
            )  # the size as displayed: reportlab swaps it for the MediaBox of a turned page
            if pg.rotate in (90, 270):
                c.transform(*((0, 1, -1, 0, h, 0) if pg.rotate == 90 else (0, -1, 1, 0, 0, w)))
            if s.watermark:
                c.saveState()
                c.translate(w / 2, h / 2)
                c.rotate(52)
                c.setFillGray(0.84)
                c.setFont(rl_font(s.font, "b"), 110)
                c.drawCentredString(0, -30, s.watermark)
                c.restoreState()
            ops = list(pg.ops)
            if s.stream == "rows":
                ops.sort(key=lambda o: (-round(o[0]), o[1]))
            elif s.stream == "shuffled":
                random.Random(no).shuffle(ops)
            for _, _, op in ops:
                op(c)
            f, fs = rl_font(s.font, ""), max(s.size * 0.78, 7)
            c.setFillGray(0.15)
            c.setFont(f, fs)
            for slot, tpl in furniture_slots(self.doc, no).items():
                y = h - s.margin * 0.55 if slot[0] == "h" else s.margin * 0.5
                x, draw = {
                    "l": (s.margin, c.drawString),
                    "c": (w / 2, c.drawCentredString),
                    "r": (w - s.margin, c.drawRightString),
                }[slot[1]]
                draw(x, y, tpl.format(p=no, n=len(self.pages)))
            if s.stamp:
                tw = pdfmetrics.stringWidth(s.stamp, rl_font("helv", "b"), 9)
                c.setStrokeColorRGB(0.7, 0.1, 0.1)
                c.setFillColorRGB(0.7, 0.1, 0.1)
                c.setFont(rl_font("helv", "b"), 9)
                c.rect(w - s.margin * 0.4 - tw - 10, h - 30, tw + 10, 16)
                c.drawString(w - s.margin * 0.4 - tw - 5, h - 26, s.stamp)
                c.setStrokeGray(0)
            if s.linenum == "pleading":
                c.setFillGray(0.2)
                c.setFont(f, 9)
                pitch = (h - 2 * s.margin) / 28
                for i in range(1, 29):
                    c.drawRightString(s.margin - 16, h - s.margin - i * pitch, str(i))
                c.setLineWidth(0.5)
                c.line(s.margin - 9, 20, s.margin - 9, h - 20)
                self.lay.extra.append(
                    {"page": no, "kind": "line_number", "text": " ".join(map(str, range(1, 29)))}
                )
            elif pg.count:
                self.lay.extra.append(
                    {
                        "page": no,
                        "kind": "line_number",
                        "text": " ".join(map(str, range(1, pg.count + 1))),
                    }
                )
            if pg.notes:
                y = pg.bottom - 6
                c.setLineWidth(0.5)
                c.line(s.margin, y, s.margin + 140, y)
                size = s.size * 0.8
                y -= 3
                for n in pg.notes:
                    lines = break_lines(
                        to_words([Run(f"{n} " + self.doc.notes[n - 1])], s.font, size),
                        w - 2 * s.margin,
                        w - 2 * s.margin,
                        False,
                    )
                    for i, ln in enumerate(lines):
                        y -= size * 1.2
                        c.setFillGray(0)
                        x = s.margin
                        for k, wd in enumerate(ln.words):
                            sup = i == 0 and k == 0
                            c.setFont(wd[0].font, size * 0.7 if sup else size)
                            c.drawString(
                                x, y + (size * 0.3 if sup else 0), "".join(p.text for p in wd)
                            )
                            x += word_width(wd) + size * 0.25
                    y -= 2
            c.showPage()
        c.save()
        return self.lay


def render_rl(doc: Doc, out: Path) -> Layout:
    pages: dict[int, int] = {}
    for _ in range(2):  # the second pass knows the page numbers for the contents page
        r = RlRenderer(doc, pages)
        r.run()
        pages = dict(r.lay.first)
    return r.write(out)


# =============================================================================== page lookup


def named_pages(pdf: Path) -> tuple[int, dict[str, int]]:
    """Page count and {destination name: page}, as recorded by the producer.  Reads no text."""
    d = pdfium.PdfDocument(str(pdf))
    out = {}
    for i in range(pdfium_c.FPDF_CountNamedDests(d)):
        n = ctypes.c_long(0)
        pdfium_c.FPDF_GetNamedDest(d, i, None, n)
        buf = ctypes.create_string_buffer(n.value)
        dest = pdfium_c.FPDF_GetNamedDest(d, i, buf, n)
        out[buf.raw.decode("utf-16le").rstrip("\0")] = (
            pdfium_c.FPDFDest_GetDestPageIndex(d, dest) + 1
        )
    n_pages = len(d)
    d.close()
    return n_pages, out


def layout_from_dests(pdf: Path) -> Layout:
    n, dests = named_pages(pdf)
    lay = Layout(n)
    for name, page in dests.items():
        m = re.fullmatch(r"([bezn])(\d+)", name)
        if m:
            {"b": lay.first, "e": lay.last, "n": lay.note, "z": lay.last}[m.group(1)][
                int(m.group(2))
            ] = page
    return lay


# =============================================================================== Chromium

CHROME_JS = """
const {chromium}=require(process.argv[2]);const jobs=JSON.parse(require('fs').readFileSync(process.argv[3]));
(async()=>{const b=await chromium.launch();const p=await b.newPage();
for(const j of jobs){await p.goto('file://'+j.html);await p.pdf({path:j.pdf,preferCSSPageSize:true,printBackground:true});}
await b.close()})().catch(e=>{console.error(e);process.exit(1)});
"""


def css_content(tpl: str) -> str:
    parts = re.split(r"(\{[pn]\})", tpl)
    return " ".join(
        {"{p}": "counter(page)", "{n}": "counter(pages)"}.get(x, json.dumps(x, ensure_ascii=False))
        for x in parts
        if x
    )


def html_runs(runs: list[Run], hyphen: bool) -> str:
    out = ""
    for r in runs:
        t = html.escape(soft_hyphenate(r.text) if hyphen and not r.style else r.text)
        css = (
            ("font-weight:bold;" if "b" in r.style else "")
            + ("font-style:italic;" if "i" in r.style else "")
            + ("text-decoration:underline;" if "u" in r.style else "")
        )
        out += f'<span style="{css}">{t}</span>' if css else t
    return out


def to_html(doc: Doc, toc_pages: dict[int, int]) -> str:
    s = doc.spec
    w, h = PAGES[s.page]
    m = s.margin
    names = {
        "hl": "top-left",
        "hc": "top-center",
        "hr": "top-right",
        "fl": "bottom-left",
        "fc": "bottom-center",
        "fr": "bottom-right",
    }

    def boxes(slots: dict[str, str]) -> str:
        return "".join(
            f"@{names[k]}{{content:{css_content(slots[k]) if k in slots else 'none'};font-family:'{FONT_CSS[s.font]}';font-size:{s.size * 0.78:.1f}pt;white-space:nowrap}}"
            for k in names
        )

    plain = replace(s, first_plain=False)
    odd, even = (
        furniture_slots(replace(doc, spec=plain), 1),
        furniture_slots(replace(doc, spec=plain), 2),
    )
    css = f"@page{{size:{w}pt {h}pt;margin:{m}pt;{boxes(odd)}}}"
    if even != odd:
        css += f"@page :left{{{boxes(even)}}}"
    if s.first_plain:
        css += f"@page :first{{{boxes({})}}}"
    css += f"@page land{{size:{h}pt {w}pt}} .land{{page:land}}"
    css += f"body{{margin:0;font:{s.size}pt/{s.lead} '{FONT_CSS[s.font]}'}} p{{margin:0;orphans:2;widows:2}} .at{{display:inline-block;width:0;height:1px}} .lab{{display:inline-block;text-indent:0;white-space:nowrap}}"
    css += "table{border-collapse:collapse;width:100%;margin:6pt 0;font-size:92%;line-height:1.2} td,th{padding:3pt 4pt;text-align:left;vertical-align:top} tr{break-inside:avoid} .grid td,.grid th{border:.7pt solid #000} .lines tr{border-bottom:.5pt solid #333} .num{text-align:right}"
    css += ".toc{display:flex;margin:4pt 0} .toc .dots{flex:1;overflow:hidden;white-space:nowrap;direction:rtl;margin:0 4pt} .sig{display:flex;gap:28pt;break-inside:avoid} .sig div{flex:1} .sig p{margin-bottom:9pt;text-align:left}"
    if s.watermark:
        css += "#wm{position:fixed;left:0;right:0;top:40%;text-align:center;font-size:110pt;font-weight:bold;color:#d9d9d9;transform:rotate(-52deg);z-index:-1}"
    ids: list[str] = []

    def anchor(name: str) -> str:
        ids.append(name)
        return f'<span class="at" id="{name}"></span>'

    out: list[str] = [f'<div id="wm">{s.watermark}</div>'] if s.watermark else []
    for sec in doc.sections:
        style = ("break-before:page;" if sec.new_page and not sec.landscape else "") + (
            f"column-count:{sec.cols};column-gap:22pt;" if sec.cols > 1 else ""
        )
        out.append(f'<div class="{"land" if sec.landscape else ""}" style="{style}">')
        for i, b in enumerate(sec.blocks):
            a = anchor(f"b{b.id}")
            gap = (
                0
                if i == 0 and b.space < 5 and (sec.new_page or sec is doc.sections[0])
                else s.gap * b.space
            )
            if b.kind == "table":
                cls = [bool(re.fullmatch(r"[£$][\d,.]+", x)) for x in b.rows[-1]]
                rows = []
                for k, r in enumerate(b.rows):
                    tag = "th" if k == 0 else "td"
                    mark = a if k == 0 else anchor(f"e{b.id}") if k == len(b.rows) - 1 else ""
                    rows.append(
                        "<tr>"
                        + "".join(
                            f'<{tag} class="{"num" if cls[c] else ""}">{mark if c == 0 else ""}{html.escape(x)}</{tag}>'
                            for c, x in enumerate(r)
                        )
                        + "</tr>"
                    )
                head = f"<thead>{rows[0]}</thead>" if b.repeat_header else rows[0]
                out.append(f'<table class="{b.ruled}">{head}{"".join(rows[1:])}</table>')
            elif b.kind == "signature":
                cols = "".join(
                    "<div>"
                    + "".join(
                        f"<p>{'<b>' if j == 0 else ''}{html.escape(t)}{'</b>' if j == 0 else ''}</p>"
                        for j, t in enumerate(col)
                    )
                    + "</div>"
                    for col in b.columns
                )
                out.append(
                    f'{a}<div class="sig" style="margin-top:{gap}pt">{cols}{"<div></div>" if len(b.columns) == 1 else ""}</div>'
                )
            elif b.kind == "toc" and b.label == "heading":
                out.append(f'<p style="text-align:center;margin-bottom:8pt">{a}<b>{b.text}</b></p>')
            elif b.kind == "toc":
                out.append(
                    f'<div class="toc"><span style="min-width:36pt;margin-right:6pt">{a}{html.escape(b.label)}</span><span>{html.escape(b.text)}</span><span class="dots">{"." * 200}</span><span>{toc_pages.get(b.toc_target, 1)}</span></div>'
                )
            else:
                lx, fx, tx = geometry(s, b)
                align = (
                    "center"
                    if b.align == "center" or b.kind in ("title", "center") or b.stack
                    else "justify"
                    if is_justified(s, b)
                    else "left"
                )
                css_p = f"margin-top:{gap:.1f}pt;padding-left:{tx:.1f}pt;text-align:{align};font-size:{b.size * 100:.0f}%;"
                if b.kind == "heading" or (b.kind == "clause" and b.title and len(b.text) < 80):
                    css_p += "break-after:avoid;"
                lab = html.escape(b.label)
                if "b" in b.label_style:
                    lab = f"<b>{lab}</b>"
                if b.label and b.stack:
                    lab += "<br>"
                elif b.label and fx is not None:
                    css_p += f"text-indent:{lx - tx:.1f}pt;"
                    lab = f'<span class="lab" style="min-width:{fx - lx - 4:.1f}pt;margin-right:4pt">{lab}</span>'
                else:
                    css_p += (
                        f"text-indent:{lx - tx if b.label or s.indent == 'first' else 0:.1f}pt;"
                    )
                    lab += "&nbsp; " if b.label else ""
                out.append(f'<p style="{css_p}">{a}{lab}{html_runs(b.runs, s.hyphen)}</p>')
        out.append("</div>")
    links = "".join(
        f'<a href="#{x}"></a>' for x in ids
    )  # Chromium only writes destinations that are linked to
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(doc.short)}</title><style>{css}</style><body><div style="height:0">{links}</div>{"".join(out)}</body></html>'


def playwright_dir() -> str:
    root = subprocess.run(
        ["npm", "root", "-g"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return f"{root}/playwright"


def print_chromium(jobs: list[tuple[Path, Path]], tmp: Path) -> None:
    js, spec = tmp / "print.cjs", tmp / "jobs.json"
    js.write_text(CHROME_JS)
    spec.write_text(json.dumps([{"html": str(a), "pdf": str(b)} for a, b in jobs]))
    subprocess.run(["node", str(js), playwright_dir(), str(spec)], check=True)


# =============================================================================== LibreOffice

ODF_NS = " ".join(
    f'xmlns:{k}="urn:oasis:names:tc:opendocument:xmlns:{v}:1.0"'
    for k, v in {
        "office": "office",
        "style": "style",
        "text": "text",
        "table": "table",
        "fo": "xsl-fo-compatible",
        "svg": "svg-compatible",
    }.items()
)


class Fodt:
    """Writes a document as a flat OpenDocument text file."""

    def __init__(self, doc: Doc, toc_pages: dict[int, int]) -> None:
        self.doc, self.s, self.toc_pages = doc, doc.spec, toc_pages
        self.styles: dict[str, str] = {}
        self.body: list[str] = []

    def style(self, family: str, inner: str, attrs: str = "") -> str:
        key = f"{family}|{attrs}|{inner}"
        if key not in self.styles:
            self.styles[key] = f"{family[0].upper()}{len(self.styles) + 1}"
        return self.styles[key]

    def par_style(self, props: str, tabs: str = "", size: float = 1.0, attrs: str = "") -> str:
        lead = f'fo:line-height="{self.s.lead / 1.15 * 100:.0f}%"'
        return self.style(
            "paragraph",
            f'<style:paragraph-properties {lead} fo:orphans="2" fo:widows="2" {props}><style:tab-stops>{tabs}</style:tab-stops></style:paragraph-properties><style:text-properties fo:font-size="{self.s.size * size:.1f}pt"/>',
            attrs,
        )

    def runs(self, runs: list[Run]) -> str:
        out = ""
        for r in runs:
            t = html.escape(soft_hyphenate(r.text) if self.s.hyphen and not r.style else r.text)
            if t.startswith(" "):
                t = "<text:s/>" + t[1:]
            props = (
                ('fo:font-weight="bold" ' if "b" in r.style else "")
                + ('fo:font-style="italic" ' if "i" in r.style else "")
                + (
                    'style:text-underline-style="solid" style:text-underline-width="auto" '
                    if "u" in r.style
                    else ""
                )
            )
            out += (
                f'<text:span text:style-name="{self.style("text", f"<style:text-properties {props}/>")}">{t}</text:span>'
                if props
                else t
            )
            if r.note:
                out += f'<text:bookmark text:name="n{r.note}"/><text:note text:id="ftn{r.note}" text:note-class="footnote"><text:note-citation>{r.note}</text:note-citation><text:note-body><text:p text:style-name="Fn">{html.escape(self.doc.notes[r.note - 1])}</text:p></text:note-body></text:note>'
        return out

    def p(self, style: str, inner: str) -> str:
        return f'<text:p text:style-name="{style}">{inner}</text:p>'

    def block(self, b: Block, first: bool, attrs: str, brk: str) -> str:
        s = self.s
        mark = f'<text:bookmark text:name="b{b.id}"/>'
        gap = 0 if first and b.space < 5 else s.gap * b.space
        text_width = PAGES[s.page][0] - 2 * s.margin
        if b.kind == "table":
            return self.table(b, mark)
        if b.kind == "signature":
            col = self.style(
                "table-column", '<style:table-column-properties style:rel-column-width="1*"/>'
            )
            cell = self.style(
                "table-cell",
                '<style:table-cell-properties fo:padding="2pt" fo:padding-right="14pt" fo:border="none"/>',
            )
            row = self.style("table-row", '<style:table-row-properties fo:keep-together="always"/>')
            cols = b.columns if len(b.columns) == 2 else [b.columns[0], []]
            st, sb = (
                self.par_style('fo:margin-bottom="8pt"'),
                self.par_style('fo:margin-bottom="8pt" fo:keep-with-next="always"'),
            )
            cells = "".join(
                f'<table:table-cell table:style-name="{cell}" office:value-type="string">'
                + (
                    "".join(
                        self.p(
                            sb if i == 0 else st,
                            (mark if i == 0 and k == 0 else "")
                            + self.runs([Run(t, "b" if i == 0 else "")]),
                        )
                        for i, t in enumerate(c)
                    )
                    or self.p(st, "")
                )
                + "</table:table-cell>"
                for k, c in enumerate(cols)
            )
            return (
                self.p(self.par_style(f'fo:margin-top="{gap}pt" fo:keep-with-next="always"'), "")
                + f'<table:table table:name="S{b.id}"><table:table-column table:style-name="{col}"/><table:table-column table:style-name="{col}"/><table:table-row table:style-name="{row}">{cells}</table:table-row></table:table>'
            )
        if b.kind == "toc":
            if b.label == "heading":
                return self.p(
                    self.par_style(
                        f'fo:text-align="center" fo:margin-bottom="8pt" {brk}', attrs=attrs
                    ),
                    mark + self.runs(b.runs),
                )
            tabs = f'<style:tab-stop style:position="{s.size * 7.5 if len(b.label) > 6 else 36}pt"/><style:tab-stop style:position="{text_width:.1f}pt" style:type="right" style:leader-style="dotted" style:leader-text="."/>'
            return self.p(
                self.par_style('fo:margin-top="4pt"', tabs),
                f"{mark}{html.escape(b.label)}<text:tab/>{html.escape(b.text)}<text:tab/>{self.toc_pages.get(b.toc_target, 1)}",
            )
        lx, fx, tx = geometry(s, b)
        align = (
            "center"
            if b.align == "center" or b.kind in ("title", "center") or b.stack
            else "justify"
            if is_justified(s, b)
            else "start"
        )
        keep = (
            'fo:keep-with-next="always"'
            if b.kind == "heading" or (b.kind == "clause" and b.title and len(b.text) < 80)
            else ""
        )
        lab = self.runs([Run(b.label, b.label_style)]) if b.label else ""
        if lab:
            lab += (
                "<text:line-break/>"
                if b.stack
                else "<text:tab/>"
                if fx is not None
                else '<text:s text:c="2"/>'
            )
        indent = lx - tx if b.label or s.indent == "first" else 0
        return self.p(
            self.par_style(
                f'fo:margin-left="{tx:.1f}pt" fo:text-indent="{indent:.1f}pt" fo:margin-top="{gap:.1f}pt" fo:text-align="{align}" {keep} {brk}',
                size=b.size,
                attrs=attrs,
            ),
            mark + lab + self.runs(b.runs),
        )

    def table(self, b: Block, mark: str) -> str:
        border = {
            "grid": 'fo:border="0.7pt solid #000000"',
            "lines": 'fo:border="none" fo:border-bottom="0.5pt solid #333333"',
            "none": 'fo:border="none"',
        }[b.ruled]
        cell = self.style("table-cell", f'<style:table-cell-properties fo:padding="3pt" {border}/>')
        row = self.style("table-row", '<style:table-row-properties fo:keep-together="always"/>')
        n = len(b.rows[0])
        weight = [max(min(len(r[c]), 40) for r in b.rows) + 6 for c in range(n)]
        cols = "".join(
            f'<table:table-column table:style-name="{self.style("table-column", f'<style:table-column-properties style:rel-column-width="{w}*"/>')}"/>'
            for w in weight
        )
        rows = []
        for k, r in enumerate(b.rows):
            m = (
                mark
                if k == 0
                else f'<text:bookmark text:name="e{b.id}"/>'
                if k == len(b.rows) - 1
                else ""
            )
            cells = ""
            for c, x in enumerate(r):
                st = self.par_style(
                    'fo:text-align="end"'
                    if re.fullmatch(r"[£$][\d,.]+", x)
                    else 'fo:text-align="start"',
                    size=0.92,
                )
                cells += f'<table:table-cell table:style-name="{cell}" office:value-type="string">{self.p(st, (m if c == 0 else "") + self.runs([Run(x, "b" if k == 0 else "")]))}</table:table-cell>'
            rows.append(f'<table:table-row table:style-name="{row}">{cells}</table:table-row>')
        head = (
            f"<table:table-header-rows>{rows[0]}</table:table-header-rows>"
            if b.repeat_header
            else rows[0]
        )
        return (
            self.p(self.par_style('fo:margin-top="0pt"', size=0.5), "")
            + f'<table:table table:name="T{b.id}">{cols}{head}{"".join(rows[1:])}</table:table>'
        )

    def furniture(self, kind: str, slots: dict[str, str], width: float) -> str:
        if not any(k[0] == kind for k in slots):
            return ""
        fields = {
            "{p}": '<text:page-number text:select-page="current"/>',
            "{n}": "<text:page-count/>",
        }
        side = [
            "".join(
                fields.get(x, html.escape(x))
                for x in re.split(r"(\{[pn]\})", slots.get(kind + k, ""))
            )
            for k in "lcr"
        ]
        return self.p("HFland" if width > 600 else "HF", "<text:tab/>".join(side))

    def xml(self) -> str:
        s, doc = self.s, self.doc
        for i, sec in enumerate(doc.sections):
            attrs = (
                f'style:master-page-name="{"Land" if sec.landscape else "First" if s.first_plain and i == 0 else "Standard"}"'
                if (i == 0 or sec.landscape)
                else ""
            )
            brk = 'fo:break-before="page"' if sec.new_page and not sec.landscape else ""
            inner = "".join(
                self.block(
                    b,
                    k == 0 and (sec.new_page or i == 0),
                    attrs if k == 0 else "",
                    brk if k == 0 else "",
                )
                for k, b in enumerate(sec.blocks)
            )
            if sec.cols > 1:
                st = self.style(
                    "section",
                    f'<style:section-properties text:dont-balance-text-columns="false"><style:columns fo:column-count="{sec.cols}" fo:column-gap="22pt">'
                    + '<style:column style:rel-width="1*" fo:start-indent="0pt" fo:end-indent="11pt"/><style:column style:rel-width="1*" fo:start-indent="11pt" fo:end-indent="0pt"/>'
                    + "</style:columns></style:section-properties>",
                )
                inner = f'<text:section text:style-name="{st}" text:name="Sec{i}">{inner}</text:section>'
            self.body.append(inner)
        w, h = PAGES[s.page]
        m = s.margin
        hf_h = m * 0.45
        plain = replace(doc, spec=replace(s, first_plain=False))
        odd, even = furniture_slots(plain, 1), furniture_slots(plain, 2)

        def page_layout(name: str, pw: float, ph: float, orient: str) -> str:
            hdr = f'<style:header-style><style:header-footer-properties fo:min-height="{hf_h}pt" fo:margin-bottom="4pt"/></style:header-style><style:footer-style><style:header-footer-properties fo:min-height="{hf_h}pt" fo:margin-top="4pt"/></style:footer-style>'
            return f'<style:page-layout style:name="{name}"><style:page-layout-properties fo:page-width="{pw}pt" fo:page-height="{ph}pt" style:print-orientation="{orient}" fo:margin-top="{m * 0.5}pt" fo:margin-bottom="{m * 0.5}pt" fo:margin-left="{m}pt" fo:margin-right="{m}pt"/>{hdr}</style:page-layout>'

        def master(name: str, layout: str, width: float, blank: bool = False, nxt: str = "") -> str:
            parts = ""
            for kind, tag in (("h", "header"), ("f", "footer")):
                parts += f"<style:{tag}>{'' if blank else self.furniture(kind, odd, width) or self.p('HF', '')}</style:{tag}>"
                if even != odd and not blank:
                    parts += f"<style:{tag}-left>{self.furniture(kind, even, width) or self.p('HF', '')}</style:{tag}-left>"
            return f'<style:master-page style:name="{name}" style:page-layout-name="{layout}" {f"style:next-style-name={chr(34)}{nxt}{chr(34)}" if nxt else ""}>{parts}</style:master-page>'

        def hf_style(name: str, width: float) -> str:
            return f'<style:style style:name="{name}" style:family="paragraph"><style:paragraph-properties><style:tab-stops><style:tab-stop style:position="{width / 2:.1f}pt" style:type="center"/><style:tab-stop style:position="{width:.1f}pt" style:type="right"/></style:tab-stops></style:paragraph-properties><style:text-properties fo:font-size="{s.size * 0.8:.1f}pt"/></style:style>'

        auto = ""
        for key, name in self.styles.items():
            family, attrs, inner = key.split("|", 2)
            auto += f'<style:style style:name="{name}" style:family="{family}" {attrs}>{inner}</style:style>'
        font = FONT_CSS[s.font]
        return (
            f'<?xml version="1.0" encoding="UTF-8"?><office:document {ODF_NS} office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.text">'
            f'<office:font-face-decls><style:font-face style:name="F" svg:font-family="\'{font}\'"/></office:font-face-decls>'
            f'<office:styles><style:default-style style:family="paragraph"><style:text-properties style:font-name="F" fo:font-size="{s.size}pt" fo:language="en" fo:country="{"US" if s.opening == "us" else "GB"}" fo:hyphenate="{"true" if s.hyphen else "false"}" fo:hyphenation-remain-char-count="3" fo:hyphenation-push-char-count="3"/></style:default-style>'
            f'<style:style style:name="Fn" style:family="paragraph"><style:paragraph-properties fo:margin-left="12pt" fo:text-indent="-12pt"/><style:text-properties fo:font-size="{s.size * 0.8:.1f}pt"/></style:style>'
            f"{hf_style('HF', w - 2 * m)}{hf_style('HFland', h - 2 * m)}"
            '<text:notes-configuration text:note-class="footnote" style:num-format="1" text:footnotes-position="page" text:start-numbering-at="document"/></office:styles>'
            f"<office:automatic-styles>{auto}{page_layout('PLa', w, h, 'portrait')}{page_layout('PLb', h, w, 'landscape')}</office:automatic-styles>"
            f"<office:master-styles>{master('Standard', 'PLa', w - 2 * m)}{master('First', 'PLa', w - 2 * m, True, 'Standard')}{master('Land', 'PLb', h - 2 * m)}</office:master-styles>"
            f"<office:body><office:text>{''.join(self.body)}</office:text></office:body></office:document>"
        )


def print_libreoffice(files: list[Path], outdir: Path, tmp: Path) -> None:
    flt = 'pdf:writer_pdf_Export:{"ExportBookmarksToPDFDestination":{"type":"boolean","value":"true"}}'
    subprocess.run(
        [
            "libreoffice",
            f"-env:UserInstallation=file://{tmp}/profile",
            "--headless",
            "--convert-to",
            flt,
            "--outdir",
            str(outdir),
            *map(str, files),
        ],
        check=True,
        capture_output=True,
    )


# =============================================================================== document sets

DEV: list[Spec] = [
    Spec(
        "uk-services",
        scheme="uk",
        topics=6,
        justify=True,
        h1="none",
        hf="header",
        notes=2,
        cover=True,
        toc=True,
        first_plain=True,
        tables=("grid",),
    ),
    Spec(
        "us-article",
        scheme="article",
        topics=5,
        page="Letter",
        opening="us",
        center0=True,
        stack=True,
        h1="runin",
        deco1="u",
        hf="plain",
        sched_word="Exhibit",
        indent="first",
        tables=("lines",),
        font="times",
    ),
    Spec(
        "twocol-title",
        scheme="uk",
        topics=8,
        cols=2,
        size=8.5,
        margin=54,
        justify=True,
        hyphen=True,
        h1="none",
        hf="pagexy",
        gap=4,
        font="sans",
        tables=("grid",),
    ),
    Spec(
        "lo-uk-notes",
        "lo",
        scheme="uk_nodot",
        topics=6,
        justify=True,
        notes=4,
        hf="oddeven",
        h1="none",
        font="caladea",
        tables=("grid", "none"),
        schedules=2,
        sched_sub="decimal",
    ),
    Spec(
        "lo-section",
        "lo",
        scheme="article",
        topics=5,
        page="Letter",
        opening="us",
        center0=True,
        h1="runin",
        deco1="bu",
        deco0="bC",
        stack=True,
        hf="header",
        toc=True,
        sched_word="EXHIBIT",
        font="serif",
        indent="first",
        tables=("none",),
    ),
    Spec(
        "lo-twocol",
        "lo",
        scheme="uk",
        topics=7,
        cols=2,
        size=9,
        margin=50,
        justify=True,
        hyphen=True,
        hf="pagexy",
        gap=4,
        notes=2,
        font="carlito",
        span_table=True,
    ),
    Spec(
        "cr-uk-sans",
        "cr",
        scheme="uk",
        topics=6,
        font="sans",
        size=10,
        h1="runin",
        deco1="b",
        hf="header",
        tables=("lines", "grid"),
        schedules=2,
    ),
    Spec(
        "cr-twocol",
        "cr",
        scheme="uk",
        topics=8,
        cols=2,
        size=8.5,
        margin=48,
        justify=True,
        hyphen=True,
        hf="conf",
        gap=4,
        font="serif",
    ),
    Spec(
        "cr-article",
        "cr",
        scheme="article_dec",
        topics=5,
        page="Letter",
        opening="us",
        center0=True,
        stack=False,
        h1="own",
        deco0="b",
        deco1="i",
        hf="oddeven",
        sched_word="Annex",
        font="caladea",
        tables=("none",),
    ),
    Spec(
        "longlist-24",
        scheme="uk",
        topics=4,
        longlist=24,
        h1="none",
        hf="draft",
        tables=("none",),
        sig="stack",
        deco0="b",
    ),
    Spec(
        "digits-l-vs-1",
        scheme="digits",
        topics=4,
        longlist=14,
        h1="runin",
        deco1="u",
        font="helv",
        size=10,
        hf="pagexy",
        deep=True,
        word_spaces=False,
    ),
    Spec(
        "deep-uk",
        scheme="uk",
        stream="shuffled",
        topics=5,
        deep=True,
        longlist=10,
        justify=True,
        h1="none",
        hf="header",
        font="caladea",
    ),
    Spec(
        "big-table-split",
        scheme="uk",
        topics=3,
        big_table=55,
        hf="pagexy",
        tables=("grid",),
        h1="own",
        deco1="b",
    ),
    Spec(
        "landscape-rot90",
        scheme="section_dec",
        topics=3,
        big_table=26,
        land="rot90",
        page="Letter",
        opening="us",
        h1="runin",
        hf="header",
        tables=("grid",),
        sched_word="Exhibit",
    ),
    Spec(
        "lo-landscape",
        "lo",
        scheme="uk",
        topics=4,
        big_table=40,
        land="native",
        hf="header",
        tables=("lines",),
        h1="none",
        deco0="b",
    ),
    Spec(
        "cr-landscape",
        "cr",
        scheme="flat",
        topics=5,
        big_table=40,
        land="native",
        hf="pagexy",
        h1="runin",
        deco1="i",
        tables=("grid",),
    ),
    Spec(
        "pleading-double",
        scheme="flat",
        topics=3,
        page="Letter",
        opening="us",
        lead=2.0,
        size=12,
        linenum="pleading",
        margin=80,
        h1="runin",
        deco1="u",
        deco0="bu",
        schedules=0,
        hf="plain",
        indent="first",
        gap=0,
        font="times",
    ),
    Spec(
        "line-numbers",
        scheme="uk",
        topics=4,
        linenum="every",
        lead=1.5,
        hf="draft",
        h1="none",
        schedules=1,
        tables=("none",),
    ),
    Spec(
        "watermark",
        scheme="uk",
        topics=4,
        watermark="DRAFT",
        hf="draft",
        justify=True,
        h1="runin",
        font="sans",
        size=10,
    ),
    Spec(
        "cr-watermark",
        "cr",
        scheme="section_dec",
        topics=4,
        page="Letter",
        opening="us",
        watermark="DRAFT",
        hf="plain",
        h1="runin",
        deco1="u",
        tables=("grid",),
        sched_word="Exhibit",
    ),
    Spec(
        "stamp-small",
        scheme="flat",
        topics=9,
        size=7.5,
        margin=60,
        justify=True,
        stamp="RECEIVED 21 MAY 2025",
        hf="pagexy",
        h1="runin",
        deco1="b",
        gap=3,
        tables=("grid",),
        font="helv",
    ),
    Spec(
        "runin-flush",
        scheme="flat",
        topics=9,
        h0="runin",
        indent="flush",
        page="Letter",
        opening="us",
        deco0="b",
        hf="none",
        schedules=0,
        defs=False,
        font="times",
        size=11.5,
    ),
    Spec(
        "runin-caps",
        "lo",
        scheme="flat",
        topics=9,
        h0="runin",
        indent="flush",
        page="Letter",
        opening="us",
        deco0="Cu",
        hf="plain",
        schedules=0,
        defs=False,
        font="serif",
        size=12,
        justify=True,
    ),
    Spec(
        "section-only",
        scheme="section",
        topics=6,
        page="Letter",
        opening="us",
        deco0="b",
        h1="none",
        hf="header",
        indent="first",
        sched_word="Appendix",
        sched_sep=" - ",
        tables=("lines",),
    ),
    Spec(
        "dec3",
        "cr",
        scheme="dec3",
        topics=5,
        h1="own",
        deco1="b",
        font="carlito",
        hf="header",
        cover=True,
        toc=True,
        first_plain=True,
        deep=True,
        tables=("grid",),
    ),
    Spec(
        "dec3-hyphen",
        scheme="dec3",
        topics=5,
        justify=True,
        hyphen=True,
        h1="none",
        size=10.5,
        margin=95,
        hf="oddeven",
        notes=2,
        tables=("none", "grid"),
        schedules=2,
    ),
    Spec(
        "lo-hyphen",
        "lo",
        scheme="uk",
        topics=6,
        justify=True,
        hyphen=True,
        margin=100,
        hf="conf",
        h1="none",
        deco0="u",
        tables=("grid",),
        longlist=12,
    ),
    Spec(
        "lo-double",
        "lo",
        scheme="uk",
        topics=3,
        lead=2.0,
        size=12,
        hf="draft",
        h1="none",
        deco0="bu",
        schedules=1,
        tables=("none",),
        notes=1,
    ),
    Spec(
        "rotated-all",
        scheme="uk",
        topics=3,
        rotate_all=90,
        hf="header",
        h1="none",
        tables=("grid",),
    ),
    Spec(
        "twocol-plain",
        scheme="section_dec",
        topics=7,
        cols=2,
        title_span=False,
        page="Letter",
        opening="us",
        size=9,
        margin=50,
        justify=False,
        h1="runin",
        deco1="u",
        deco0="C",
        hf="oddeven",
        gap=5,
        sched_word="Exhibit",
        tables=("none",),
        stream="rows",
    ),
    Spec(
        "plain-headings",
        "cr",
        scheme="uk_nodot",
        topics=6,
        deco0="",
        h1="own",
        deco1="",
        hf="draft",
        font="sans",
        size=10,
        tables=("none",),
        longlist=9,
    ),
]

TEST: list[Spec] = [
    Spec(
        "t-article-word",
        scheme="article_word",
        topics=5,
        page="Letter",
        opening="us",
        center0=True,
        stack=True,
        h1="runin",
        deco1="bi",
        hf="test_box",
        sched_word="ANNEX",
        sched_sep=" ",
        tables=("lines",),
        indent="first",
        toc=True,
    ),
    Spec(
        "t-zero",
        "lo",
        scheme="zero",
        topics=6,
        page="Letter",
        opening="us",
        justify=True,
        h1="runin",
        deco1="u",
        hf="test_oddeven",
        font="serif",
        notes=3,
        sched_word="Exhibit",
        tables=("grid",),
        big_table=34,
    ),
    Spec(
        "t-sign",
        "cr",
        scheme="sign",
        topics=6,
        page="Letter",
        opening="us",
        h1="runin",
        deco1="i",
        font="caladea",
        hf="test_foot",
        tables=("none",),
        longlist=13,
        sched_word="Appendix",
        sched_sep=": ",
    ),
    Spec(
        "t-bracket",
        scheme="bracket",
        topics=5,
        justify=True,
        h1="none",
        deep=True,
        hf="test_box",
        font="carlito",
        size=11.5,
        parts=True,
        tables=("grid", "none"),
        schedules=2,
    ),
    Spec(
        "t-gutter",
        scheme="uk",
        topics=5,
        indent="gutter",
        h1="none",
        hf="test_foot",
        font="sans",
        size=9.5,
        notes=3,
        longlist=22,
        tables=("lines",),
    ),
    Spec(
        "t-gutter-cr",
        "cr",
        scheme="clause",
        topics=5,
        indent="gutter",
        h1="own",
        deco0="b",
        deco1="u",
        hf="test_oddeven",
        font="serif",
        justify=True,
        tables=("grid",),
        parts=True,
        sched_sub="decimal",
    ),
    Spec(
        "t-twocol-us",
        scheme="uk_nodot",
        stream="rows",
        topics=8,
        cols=2,
        page="Letter",
        opening="us",
        size=8,
        margin=46,
        justify=True,
        hyphen=True,
        h1="runin",
        deco1="b",
        hf="test_foot",
        gap=3,
        font="carlito",
        tables=("lines",),
        sched_word="Exhibit",
    ),
    Spec(
        "t-twocol-span",
        "cr",
        scheme="uk",
        topics=7,
        cols=2,
        size=8.8,
        margin=44,
        justify=True,
        hyphen=True,
        hf="test_box",
        gap=4,
        font="sans",
        span_table=True,
        tables=("lines",),
    ),
    Spec(
        "t-twocol-lo",
        "lo",
        scheme="bracket",
        topics=7,
        cols=2,
        title_span=False,
        size=9,
        margin=50,
        justify=True,
        hf="test_box",
        gap=4,
        font="caladea",
        notes=3,
    ),
    Spec(
        "t-legal-double",
        scheme="zero",
        topics=3,
        page="Legal",
        opening="us",
        lead=2.1,
        size=12,
        linenum="pleading",
        margin=84,
        h1="runin",
        deco1="u",
        hf="test_foot",
        gap=0,
        indent="first",
        font="mono",
        schedules=0,
    ),
    Spec(
        "t-rot270",
        scheme="uk",
        topics=3,
        big_table=30,
        land="rot270",
        hf="test_box",
        tables=("lines",),
        h1="own",
        deco1="i",
        font="times",
    ),
    Spec(
        "t-rotated-all",
        scheme="digits",
        topics=4,
        rotate_all=270,
        hf="test_oddeven",
        h1="none",
        font="helv",
        size=10,
        longlist=16,
        tables=("none",),
    ),
    Spec(
        "t-watermark",
        "cr",
        scheme="uk",
        topics=5,
        watermark="COPY",
        justify=True,
        hf="test_foot",
        font="carlito",
        h1="none",
        tables=("grid",),
        cover=True,
        first_plain=True,
        toc=True,
    ),
    Spec(
        "t-stamp",
        scheme="flat",
        stream="shuffled",
        topics=7,
        stamp="COUNTERPART NO. 2",
        indent="hang",
        h1="own",
        deco1="i",
        hf="test_box",
        size=9,
        margin=64,
        tables=("none", "grid"),
        schedules=2,
        notes=2,
    ),
    Spec(
        "t-lines",
        scheme="uk",
        topics=4,
        linenum="every",
        lead=1.35,
        justify=True,
        hyphen=True,
        margin=100,
        hf="test_foot",
        h1="runin",
        tables=("grid",),
        size=10,
    ),
    Spec(
        "t-runin",
        "cr",
        scheme="flat",
        topics=8,
        h0="runin",
        indent="first",
        page="Letter",
        opening="us",
        deco0="bi",
        hf="none",
        schedules=0,
        defs=False,
        font="serif",
        size=12,
        sig="stack",
    ),
    Spec(
        "t-lo-article",
        "lo",
        scheme="article_dec",
        topics=6,
        justify=True,
        hyphen=True,
        margin=90,
        center0=True,
        h1="none",
        deco0="iC",
        hf="test_foot",
        font="carlito",
        toc=True,
        deep=True,
        tables=("none",),
        sched_word="Annex",
    ),
    Spec(
        "t-lo-land",
        "lo",
        scheme="uk_nodot",
        topics=4,
        big_table=60,
        land="native",
        hf="test_oddeven",
        h1="own",
        deco1="b",
        tables=("none",),
        curly=False,
    ),
    Spec(
        "t-dec3-cr",
        "cr",
        scheme="dec3",
        topics=6,
        h1="runin",
        deco1="",
        deco0="",
        font="serif",
        size=11,
        hf="test_oddeven",
        tables=("lines",),
        longlist=11,
        curly=False,
    ),
    Spec(
        "t-longtable-cr",
        "cr",
        scheme="section",
        topics=4,
        page="Letter",
        opening="us",
        big_table=70,
        h1="none",
        deco0="u",
        hf="test_box",
        tables=("none",),
        sched_word="Exhibit",
        sched_sep=" - ",
    ),
]


def make_set(which: str, seed: int, out: Path, only: str = "", scan_every: int = 3) -> None:
    specs = DEV if which == "dev" else TEST
    out.mkdir(parents=True, exist_ok=True)
    docs: list[tuple[int, Doc]] = []
    for i, sp in enumerate(specs):
        if only and not re.search(only, sp.name):
            continue
        r = random.Random(f"{seed}/{sp.name}")
        jitter = replace(
            sp,
            seed=seed,
            size=round(sp.size * r.uniform(0.98, 1.03), 1),
            margin=round(sp.margin * r.uniform(0.95, 1.05)),
        )
        docs.append((i, build(jitter, which)))
    lays: dict[int, Layout] = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for i, d in docs:
            if d.spec.renderer == "rl":
                lays[i] = render_rl(d, out / f"{d.spec.name}.pdf")
        for kind in ("cr", "lo"):
            group = [(i, d) for i, d in docs if d.spec.renderer == kind]
            pages: dict[int, dict[int, int]] = {}
            for attempt in range(2):
                batch = [(i, d) for i, d in group if attempt == 0 or d.spec.toc]
                if not batch:
                    continue
                if kind == "cr":
                    jobs = []
                    for i, d in batch:
                        src = tmp / f"{d.spec.name}.html"
                        src.write_text(to_html(d, pages.get(i, {})))
                        jobs.append((src, out / f"{d.spec.name}.pdf"))
                    print_chromium(jobs, tmp)
                else:
                    files = []
                    for i, d in batch:
                        src = tmp / f"{d.spec.name}.fodt"
                        src.write_text(Fodt(d, pages.get(i, {})).xml())
                        files.append(src)
                    print_libreoffice(files, out, tmp)
                for i, d in batch:
                    lays[i] = layout_from_dests(out / f"{d.spec.name}.pdf")
                    missing = [b.id for b in d.blocks() if b.id not in lays[i].first]
                    if missing:
                        raise RuntimeError(
                            f"{d.spec.name}: no page recorded for blocks {missing[:5]}"
                        )
                    pages[i] = dict(lays[i].first)
    levels = ["clean", "office", "poor"]
    for i, d in docs:
        pdf = out / f"{d.spec.name}.pdf"
        tr = truth(d, lays[i], pdf.name, seed)
        pdf.with_suffix(".json").write_text(json.dumps(tr, indent=1, ensure_ascii=False))
        print(
            f"{pdf.name:34} {lays[i].n_pages:3} pages {len(tr['clauses']):4} clauses {len(tr['tables'])} tables",
            flush=True,
        )
        if scan_every and i % scan_every == 0:
            level = levels[(i // scan_every) % 3]
            degrade(pdf, out / f"{pdf.stem}-scan-{level}.pdf", level, seed * 1000 + i, tr)


# =============================================================================== scan degrader


@dataclass
class Level:
    dpi: tuple[int, int]
    skew: float
    blur: tuple[float, float]
    noise: tuple[float, float]
    light: float
    bleed: float
    speckle: int  # specks per page
    jpeg: tuple[int, int]
    edges: float  # chance of black scanner edges
    turned: float  # chance per document that one page is sideways or upside down
    bilevel: float  # chance that the document was scanned in pure black and white


LEVELS: dict[str, Level] = {
    "clean": Level((250, 300), 0.3, (0.3, 0.6), (1, 3), 0.02, 0.0, 5, (82, 92), 0.0, 0.0, 0.0),
    "office": Level((200, 300), 1.2, (0.5, 0.9), (3, 7), 0.10, 0.05, 60, (55, 75), 0.3, 0.6, 0.25),
    "poor": Level((150, 200), 2.8, (0.6, 1.0), (7, 14), 0.25, 0.12, 300, (28, 45), 0.8, 0.8, 0.15),
    "fax": Level((98, 125), 1.0, (0.7, 1.1), (8, 16), 0.05, 0.0, 250, (40, 60), 0.0, 0.0, 1.0),
}


def degrade_page(
    img: np.ndarray,
    back: np.ndarray | None,
    lv: Level,
    rng: np.random.Generator,
    dpi: int,
    edges: bool,
    bilevel: bool,
) -> np.ndarray:
    """Age one greyscale page image."""
    h, w = img.shape
    f: Any = img.astype(np.float32)
    if back is not None and lv.bleed:
        ghost = cv2.GaussianBlur(
            cv2.resize(back, (w, h))[:, ::-1].astype(np.float32), (0, 0), dpi / 90
        )
        f -= (255 - ghost) * lv.bleed * rng.uniform(0.6, 1.4)
    angle = rng.uniform(-lv.skew, lv.skew)
    shift = rng.uniform(-0.012, 0.012, 2) * np.array([w, h]) * (lv.skew > 0.5)
    m: Any = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[:, 2] += shift
    f = cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=25 if edges else 250)
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(*lv.blur) * dpi / 200)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = rng.uniform(-1, 1, 2)
    slope = (xx / w - 0.5) * dx + (yy / h - 0.5) * dy
    f *= 1 - lv.light * np.clip(slope + rng.uniform(0, 0.3), 0, 1)
    if lv.light > 0.2:  # shadow along the binding
        f *= 1 - 0.35 * np.exp(-xx / (w * 0.03))
    f = (f - 128) * rng.uniform(0.85, 1.0) + 128 + rng.uniform(-4, 6)
    grain = rng.normal(0, rng.uniform(*lv.noise), (h, w)).astype(np.float32)
    f += cv2.GaussianBlur(grain, (0, 0), 0.6) * 1.5
    out = np.clip(f, 0, 255).astype(np.uint8)
    for _ in range(int(rng.poisson(lv.speckle))):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(
            out,
            (x, y),
            int(rng.integers(0, max(2, dpi // 110))),
            int(rng.choice([20, 60, 245])),
            -1,
        )
    if edges:
        t = int(w * rng.uniform(0.004, 0.02))
        side = int(rng.integers(0, 3))
        if side == 0:
            out[:, :t] = 15
        elif side == 1:
            out[:, -t:] = 15
        else:
            out[:t, :] = 15
    if bilevel:
        out = np.where(out > 150, 255, 0).astype(np.uint8)
    return np.asarray(out)


def degrade(
    pdf: Path, out: Path, level: str, seed: int, tr: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Rasterise ``pdf`` into an image-only PDF that looks scanned; optionally write its truth beside it."""
    lv = LEVELS[level]
    rng = np.random.default_rng(seed)
    dpi = int(rng.integers(lv.dpi[0], lv.dpi[1] + 1))
    edges, bilevel = bool(rng.random() < lv.edges), bool(rng.random() < lv.bilevel)
    src = pdfium.PdfDocument(str(pdf))
    images = [src[i].render(scale=dpi / 72, grayscale=True).to_numpy() for i in range(len(src))]
    images = [im[:, :, 0] if im.ndim == 3 else im for im in images]
    src.close()
    turned: dict[int, int] = {}
    if rng.random() < lv.turned:
        turned[int(rng.integers(0, len(images)))] = int(rng.choice([90, 180, 270]))
    c = Canvas(str(out), invariant=1)
    for i, im in enumerate(images):
        back = images[i + 1] if i + 1 < len(images) else None
        res = degrade_page(im, back, lv, rng, dpi, edges, bilevel)
        if i in turned:
            res = np.ascontiguousarray(np.rot90(res, k=-turned[i] // 90))
        fmt, params = (
            (".png", [])
            if bilevel
            else (".jpg", [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(*lv.jpeg))])
        )
        data = io.BytesIO(cv2.imencode(fmt, res, params)[1].tobytes())
        size = (res.shape[1] * 72 / dpi, res.shape[0] * 72 / dpi)
        c.setPageSize(size)
        c.drawImage(ImageReader(data), 0, 0, *size)
        c.showPage()
    c.save()
    info = {
        "level": level,
        "dpi": dpi,
        "seed": seed,
        "bilevel": bilevel,
        "turned_clockwise": {str(k + 1): v for k, v in turned.items()},
    }
    if tr is not None:
        new = {
            **tr,
            "pdf": out.name,
            "scan": True,
            "source": f"{tr['source']} scan={level}",
            "degrade": info,
        }
        out.with_suffix(".json").write_text(json.dumps(new, indent=1, ensure_ascii=False))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="write a document set with truth")
    mk.add_argument("--set", choices=["dev", "test"], default="dev")
    mk.add_argument("--seed", type=int, default=1)
    mk.add_argument("--out", type=Path, required=True)
    mk.add_argument("--only", default="", help="regular expression on document names")
    mk.add_argument(
        "--scan-every", type=int, default=3, help="scan version of every n-th document, 0 = none"
    )
    dg = sub.add_parser("degrade", help="turn a PDF into a scan")
    dg.add_argument("pdf", type=Path)
    dg.add_argument("out", type=Path)
    dg.add_argument("--level", choices=list(LEVELS), default="office")
    dg.add_argument("--seed", type=int, default=0)
    dg.add_argument(
        "--truth", type=Path, help="truth JSON of the input; a copy with scan:true is written"
    )
    a = ap.parse_args()
    if a.cmd == "make":
        make_set(a.set, a.seed, a.out, a.only, a.scan_every)
    else:
        print(
            degrade(
                a.pdf, a.out, a.level, a.seed, json.loads(a.truth.read_text()) if a.truth else None
            )
        )


if __name__ == "__main__":
    main()
