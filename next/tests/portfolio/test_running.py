from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from lexnext.portfolio import Listed, Listing, Portfolio, Row, events, read_contracts, read_file
from lexnext.portfolio.__main__ import _summary, main
from lexnext.portfolio.running import _Pool

from .samples import LEASE, RENEWING, SUPPLY, misbehave

SPANISH = "This Agreement shall be construed in accordance with Spanish law"


def test_one_contract_from_words_to_cells(tmp_path: Path) -> None:
    path = tmp_path / "supply.txt"
    # Positions count every character of the file, so Windows must not write longer line ends.
    path.write_text(SUPPLY, encoding="utf-8", newline="\n")
    row = read_file(path, "supply.txt", locale="en-GB")
    assert row.status == "read"
    assert row.cell("parties").shown == "Northwind Tools Ltd (Supplier); Beta Ltd (Buyer)"
    assert row.cell("date").day == "2026-05-01"
    assert row.cell("exit").shown == "Either party, 60 days' notice"
    assert row.cell("payment").shown == "30 days of receipt"
    assert row.cell("cap").shown == "GBP 500,000"
    assert row.cell("largest").number == "20000"
    assert row.cell("currency").shown == "GBP"
    assert [d.day for d in row.dates] == ["2027-06-30"]
    for cell in row.cells.values():
        for source in cell.sources:
            assert " ".join(SUPPLY[source.start : source.end].split()) == source.quote


def test_the_term_its_renewal_and_the_days_still_to_come(tmp_path: Path) -> None:
    path = tmp_path / "renewing.txt"
    path.write_text(RENEWING, encoding="utf-8")
    row = read_file(path, "renewing.txt", locale="en-GB")
    assert row.cell("title").shown == "SUPPLY AGREEMENT"
    assert row.cell("law").shown == "England and Wales (GB-EAW)"
    assert row.cell("end").day == "2026-02-28"
    assert row.cell("end").state == "check"  # counted, so it may be a day later
    assert row.cell("renewal").shown == "Automatic unless stopped, 1 year each time"
    assert row.cell("notice").shown == "90 days before the end"
    found = events([row], date(2026, 12, 24))
    assert [(e.day, e.what, e.certain) for e in found] == [
        (date(2027, 2, 28), "The term ends, and renews itself unless stopped", False),
        (date(2027, 11, 30), "Last day to stop the renewal", False),
    ]


def test_the_last_day_to_ask_for_a_renewal(tmp_path: Path) -> None:
    path = tmp_path / "asking.txt"
    path.write_text(
        "LEASE\n\nThis Lease is made on 1 March 2026 between Alder Ltd and Birch Ltd.\n\n"
        "1. Term. This Lease ends on 28 February 2028.\n\n"
        "2. Option. The Tenant may renew this Lease for one further term of two (2) years by "
        "giving the Landlord written notice at least ninety (90) days before the end of the "
        "term.\n",
        encoding="utf-8",
    )
    row = read_file(path, "asking.txt", locale="en-GB")
    assert row.cell("notice").shown == "90 days before the end, to ask for a renewal"
    found = events([row], date(2026, 12, 24))
    assert [(e.day, e.what, e.certain) for e in found] == [
        (date(2027, 11, 30), "Last day to ask for a renewal", False),
        (date(2028, 2, 28), "The term ends", True),
    ]
    # Once it is past, nobody knows whether the contract was renewed, so it isn't moved on.
    assert events([row], date(2027, 12, 24))[0].day == date(2027, 11, 30)


@pytest.mark.parametrize(
    ("words", "key", "shown", "state"),
    [
        ("is governed by the laws of [●]", "law", "(left blank)", "blank"),
        (f"is governed by the laws of Spain.\n\n4. {SPANISH}", "law", "Spain (ES)", "found"),
        ("shall not be renewed", "renewal", "No renewal", "found"),
        ("shall continue until terminated by either party", "end", "No fixed end", "found"),
        ("shall expire on 31 May 2027", "end", "31 May 2027", "found"),
        ("shall expire upon completion of the Project", "end", "On an event, see quote", "found"),
    ],
)
def test_law_and_term_in_other_words(
    tmp_path: Path, words: str, key: str, shown: str, state: str
) -> None:
    path = tmp_path / "x.txt"
    path.write_text(f"{LEASE}\n3. This Agreement {words}.\n", encoding="utf-8")
    cell = read_file(path, "x.txt", locale="en-GB").cell(key)
    assert (cell.shown, cell.state) == (shown, state)


@pytest.mark.parametrize(
    "words",
    ["successive periods of 12,000 years", "one further period of 12,000 years"],
)
def test_an_absurd_renewal_costs_only_its_own_date(tmp_path: Path, words: str) -> None:
    path = tmp_path / "x.txt"
    text = (
        "This Agreement shall expire on 31 May 2020. "
        f"It then renews automatically for {words} unless either party gives notice."
    )
    path.write_text(f"{LEASE}\n3. {text}\n", encoding="utf-8")
    row = read_file(path, "x.txt", locale="en-GB")
    assert row.status == "read"
    assert row.cell("renewal").shown.startswith("Automatic")
    (event,) = [e for e in events([row], date(2026, 12, 24)) if "term ends" in e.what]
    assert event.day == date(2020, 5, 31)
    assert "for how long was not understood" in event.why[-1]


@pytest.mark.parametrize(
    ("words", "key", "shown", "state"),
    [
        (
            "Neither party may assign this Agreement without the prior written consent of the "
            "other party.",
            "assignment",
            "Both sides: only with consent",
            "found",
        ),
        (
            "The Landlord grants the Tenant the exclusive right to sell books in the building.",
            "exclusivity",
            "Exclusive rights or role",
            "check",
        ),
        (
            "The Tenant shall not compete with the Landlord for two (2) years after the "
            "termination of this Lease.",
            "compete",
            "One side, 2 years after the end",
            "check",
        ),
        (
            "The Landlord may audit the books and records of the Tenant once per year upon ten "
            "(10) days' notice.",
            "audit",
            "One side, records, 10 days' notice, once a year",
            "found",
        ),
        (
            "In no event shall either party be liable for any indirect or consequential damages.",
            "excluded",
            "For both sides: indirect, consequential",
            "found",
        ),
        (
            "The Tenant shall maintain commercial general liability and workers' compensation "
            "insurance.",
            "insurance",
            "One side, general liability, workers' compensation",
            "found",
        ),
        (
            "The Tenant hereby assigns to the Landlord all right, title and interest in any "
            "inventions made under this Lease.",
            "ownership",
            "Passes at once",
            "check",
        ),
        (
            "The Tenant shall have a right of first refusal to purchase the building.",
            "refusal",
            "Right of first refusal",
            "found",
        ),
        (
            "The Tenant shall not solicit any employee of the Landlord for one (1) year after the "
            "termination of this Lease.",
            "solicit",
            "One side, staff, 1 year after the end",
            "found",
        ),
        (
            "The Landlord warrants the goods for a warranty period of twelve (12) months from "
            "delivery.",
            "warranty",
            "12 months",
            "check",
        ),
        (
            "The Landlord may terminate this Lease upon a change of control of the Tenant.",
            "control",
            "One side: it can end the contract",
            "check",
        ),
        (
            "The Tenant shall not contest the validity of the Landlord's trademarks.",
            "challenge",
            "One side: not to contest rights",
            "check",
        ),
    ],
)
def test_rules_in_a_few_words(tmp_path: Path, words: str, key: str, shown: str, state: str) -> None:
    path = tmp_path / "x.txt"
    path.write_text(f"{LEASE}\n3. {words}\n", encoding="utf-8", newline="\n")
    cell = read_file(path, "x.txt", locale="en-US", review=False).cell(key)
    assert (cell.shown, cell.state) == (shown, state)
    assert words in cell.sources[0].quote


def test_a_vague_rule_gives_way_to_a_full_one(tmp_path: Path) -> None:
    path = tmp_path / "x.txt"
    rules = (
        "3. The Tenant shall not compete with the Landlord.\n\n4. The Tenant shall not compete "
        "with the Landlord for two (2) years after the termination of this Lease."
    )
    path.write_text(f"{LEASE}\n{rules}\n", encoding="utf-8", newline="\n")
    cell = read_file(path, "x.txt", locale="en-US", review=False).cell("compete")
    assert cell.shown == "One side, 2 years after the end"
    assert len(cell.sources) == 2


def test_risks_come_with_their_words_unless_nobody_asks(tmp_path: Path) -> None:
    path = tmp_path / "renewing.txt"
    path.write_text(RENEWING, encoding="utf-8", newline="\n")
    findings = read_file(path, "x.txt", locale="en-GB").findings
    assert findings is not None
    (renewal,) = [f for f in findings if f.check == "renewal"]
    assert renewal.sure
    assert "automatically renew" in renewal.sources[0].quote
    assert read_file(path, "x.txt", locale="en-GB", review=False).findings is None


def test_a_review_that_fails_costs_only_the_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_: object) -> None:
        raise ValueError("id is used twice")

    monkeypatch.setattr("lexnext.portfolio.running.review_contract", fail)
    path = tmp_path / "x.txt"
    path.write_text(SUPPLY, encoding="utf-8")
    row = read_file(path, "x.txt", locale="en-GB")
    assert row.status == "read"
    assert row.cell("cap").shown == "GBP 500,000"
    assert row.findings is None
    assert row.problems[-1] == "risks and gaps were not looked for: id is used twice"


def test_a_right_that_needs_a_reason_is_not_a_free_exit(tmp_path: Path) -> None:
    path = tmp_path / "lease.txt"
    path.write_text(LEASE, encoding="utf-8")
    assert read_file(path, "lease.txt", locale="en-US").cell("exit").state == "none"


@pytest.mark.parametrize(
    ("content", "said"),
    [
        (b"", "no text"),
        (b"caf\xe9 \xff", "UTF-8"),
        (
            b"Der Vertrag wird zwischen den Parteien geschlossen und tritt mit der "
            b"Unterzeichnung in Kraft. Die Laufzeit ist nicht auf eine Zeit begrenzt.",
            "another language",
        ),
    ],
)
def test_what_cannot_be_read_says_why(tmp_path: Path, content: bytes, said: str) -> None:
    path = tmp_path / "x.txt"
    path.write_bytes(content)
    row = read_file(path, "x.txt")
    assert row.status == "failed"
    assert said in row.problems[0]


def test_a_folder_with_broken_files_and_a_second_run(tmp_path: Path) -> None:
    box = tmp_path / "box"
    box.mkdir()
    (box / "a.txt").write_text(SUPPLY, encoding="utf-8")
    (box / "b.txt").write_text(LEASE, encoding="utf-8")
    (box / "copy.txt").write_text(SUPPLY, encoding="utf-8")
    (box / "broken.docx").write_bytes(b"PK\x03\x04 not a zip")
    journal = tmp_path / "p.jsonl"
    told: list[int] = []
    first = read_contracts(
        [box], locale="en-GB", workers=2, journal=journal, on_progress=lambda p: told.append(p.done)
    )
    assert told == [1, 2, 3, 4]
    assert [(r.file, r.status) for r in first.rows] == [
        ("a.txt", "read"),
        ("b.txt", "read"),
        ("broken.docx", "failed"),
        ("copy.txt", "read"),
    ]
    assert first.rows[3].same_as == "a.txt"
    assert first.read_now == 2

    (box / "a.txt").rename(box / "renamed.txt")
    (box / "b.txt").write_text(LEASE + "\n3. Pets. No pets.\n", encoding="utf-8")
    second = read_contracts([box], locale="en-GB", workers=1, journal=journal)
    assert second.read_now == 1  # only the one that changed
    assert {r.file: r.cell("cap").shown for r in second.rows}["renamed.txt"] == "GBP 500,000"


def test_crashes_and_endless_files_cost_only_themselves() -> None:
    names = ["crash.txt", "good1.txt", "slow.txt", "good2.txt", "good3.txt"]
    files = [(i, Listed(Path(name), name)) for i, name in enumerate(names)]
    pool = _Pool(2, 3.0, "en-GB", False, misbehave)
    answers = dict(pool.run(files))
    assert sorted(answers) == [0, 1, 2, 3, 4]
    assert [answers[i].row.status for i in range(5)] == ["failed", "read", "failed", "read", "read"]
    assert answers[0].crashed
    assert "longer than 3 seconds" in answers[2].row.problems[0]
    assert answers[1].row.problems == ("en-GB", "False")


def test_wrong_arguments_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="English"):
        read_contracts([tmp_path], locale="de")
    with pytest.raises(ValueError, match="workers"):
        read_contracts([tmp_path], workers=0)
    with pytest.raises(ValueError, match="timeout"):
        read_contracts([tmp_path], timeout=float("nan"))
    with pytest.raises(ValueError, match="timeout"):
        read_contracts([tmp_path], timeout=float("inf"))


def test_a_progress_file_cannot_be_one_of_the_files_being_read(tmp_path: Path) -> None:
    source = tmp_path / "contract.txt"
    source.touch()
    with pytest.raises(ValueError, match="input file"):
        read_contracts([tmp_path], journal=source, workers=1)
    assert source.read_bytes() == b""


def test_a_failed_duplicate_does_not_cancel_the_count_from_an_earlier_run() -> None:
    rows = (
        Row("a.txt", "read"),
        Row("b.txt", "failed"),
        Row("copy.txt", "failed", same_as="b.txt"),
    )
    text = _summary(Portfolio(rows, Listing(), read_now=0), [])
    assert "1 of 3 files read, 1 of them in an earlier run" in text
    assert "1 exactly the same as another file" in text
    assert "2 not read" in text


def test_the_command_writes_a_workbook_and_a_calendar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    box = tmp_path / "box"
    box.mkdir()
    (box / "a.txt").write_text(SUPPLY, encoding="utf-8")
    out = tmp_path / "deals.xlsx"
    order = [str(box), "-o", str(out), "-l", "en-GB", "-w", "1", "--today", "2026-12-24"]
    assert main(order) == 0
    assert capsys.readouterr().out.startswith("1 of 1 files read\n")
    assert out.read_bytes().startswith(b"PK")
    assert b"DTSTART;VALUE=DATE:20270630" in (tmp_path / "deals.ics").read_bytes()
    assert main(order) == 0
    assert "1 of them in an earlier run" in capsys.readouterr().out
    calendar = tmp_path / "deals.ics"
    calendar.write_bytes(b"another calendar")
    (box / "old.doc").write_bytes(b"x")
    assert main(order) == 1
    assert "not read: old.doc" in capsys.readouterr().err
    assert calendar.read_bytes() == b"another calendar"
    assert b"DTSTART;VALUE=DATE:20270630" in (tmp_path / "deals (2).ics").read_bytes()


def test_the_command_leaves_a_file_of_somebody_else_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "box").mkdir()
    notes = tmp_path / "out.progress.jsonl"
    notes.write_text("my notes\n")
    assert main([str(tmp_path / "box"), "-o", str(tmp_path / "out.xlsx")]) == 2
    assert "left alone" in capsys.readouterr().err
    assert notes.read_text() == "my notes\n"
