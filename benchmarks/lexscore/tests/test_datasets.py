import csv
import hashlib
import json
from collections import defaultdict
from importlib import resources

import pytest
from lexscore import datasets
from lexscore.cli import scored
from lexscore.datasets import (
    accepted_values,
    canonical,
    country,
    duration_values,
    is_full_date,
    join_tokens,
    label_tasks,
    written_date,
)


def test_changed_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXSCORE_DATA", str(tmp_path))
    monkeypatch.setitem(datasets.FILES, "x", ("https://example.invalid/x", hashlib.sha256(b"right").hexdigest()))
    (tmp_path / "x").write_bytes(b"right")
    assert datasets.fetch("x") == b"right"
    (tmp_path / "x").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        datasets.fetch("x")


def test_no_company_is_on_both_sides_of_the_contract_split():
    rows = csv.DictReader(resources.files("lexscore").joinpath("splits/cuad.csv").open(encoding="utf-8"))
    sides = defaultdict(set)
    count = 0
    for row in rows:
        sides[row["group"]].add(row["split"])
        count += 1
    assert count == 510
    assert all(len(split) == 1 for split in sides.values())


def test_tokens_become_readable_text_and_keep_their_places():
    tokens = ["Urteil", "vom", "8", ".", "Mai", "2018", "(", "C", "/", "D", ")"]
    text, places = join_tokens(tokens)
    assert text == "Urteil vom 8. Mai 2018 (C/D)"
    assert [text[a:b] for a, b in places] == tokens


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("8 May 2018", ("2018-05-08",)),
        ("8. März 2018", ("2018-03-08",)),
        ("22 de diciembre de 2010", ("2010-12-22",)),
        ("24/08/2001", ("2001-08-24",)),
        ("31/02/2001", ()),
        ("22.5.09", ()),
    ],
)
def test_written_dates(text, value):
    assert is_full_date(text)
    assert written_date(text) == value


@pytest.mark.parametrize("text", ["2018", "May 2018", "25 May", "segunda"])
def test_partial_dates_are_not_full(text):
    assert not is_full_date(text)


def test_values_are_compared_as_numbers():
    assert canonical("USD 1500.00", "money") == "USD 1500"
    assert canonical("2.50", "money") == "2.5"
    assert canonical("100", "money") == "100"
    assert canonical("66.6666666667", "percent") == canonical("66.66666666666666", "percent")
    assert canonical("2020-01-10", "money") == "2020-01-10"


def test_month_and_year_lengths():
    assert duration_values(30, "day") == ("30",)
    assert duration_values(12, "month") == ("360", "365")
    assert accepted_values("duration", "6 week") == ("42", "6 week")
    assert accepted_values("duration", "2 year") == ("720", "730", "2 year")
    assert accepted_values("duration", "5 business_day") == ("5 business_day",)


def label(**changes):
    text = "Pay $5.00 now."
    row = {
        "id": "1",
        "language": "en",
        "split": "dev",
        "text": text,
        "types": ["money", "date"],
        "labelled_by": "ai",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "spans": [{"start": 4, "end": 9, "type": "money", "value": "USD 5.00"}],
    }
    return row | changes


def test_label_file_makes_a_task_per_type_even_when_nothing_is_present(tmp_path):
    path = tmp_path / "mine.jsonl"
    path.write_text(json.dumps(label()) + "\n", encoding="utf-8")
    tasks = label_tasks(path)
    assert set(tasks) == {"mine-money-en", "mine-date-en"}
    money, date = tasks["mine-money-en"], tasks["mine-date-en"]
    assert money.ai_labels
    assert next(money.load()).answers[0].values == ("USD 5",)
    assert next(date.load()).answers == []


def test_types_labelled_in_part_are_scored_on_finds_only(tmp_path):
    path = tmp_path / "mine.jsonl"
    path.write_text(json.dumps(label(finds_only=["money"])), encoding="utf-8")
    tasks = label_tasks(path)
    assert not tasks["mine-money-en"].exhaustive
    assert tasks["mine-money-en"].headline == "exact_recall"
    assert tasks["mine-date-en"].exhaustive


def test_people_are_compared_without_case_or_article():
    assert accepted_values("obligation", "The Supplier") == accepted_values("obligation", "the supplier")
    assert canonical("Acme,  Inc.", "party_role") == "acme, inc"
    assert canonical("Theodore", "party_role") == "theodore"


def test_clause_numbers_keep_their_trailing_zero():
    assert accepted_values("clause", "4 > 4.10") == ("4 > 4.10",)
    assert canonical("4 > 4.10", "clause") == "4 > 4.10"


def test_a_long_region_is_scored_on_its_lines(tmp_path):
    text = "Contents\nPayment 1\n\nTerm 2\nThis agreement"
    end = text.index("\nThis")
    path = tmp_path / "mine.jsonl"
    row = label(text=text, types=["contents"], spans=[{"start": 0, "end": end, "type": "contents"}])
    del row["sha256"]
    path.write_text(json.dumps(row), encoding="utf-8")
    task = label_tasks(path)["mine-contents-en"]
    document = next(task.load())
    assert len(document.answers) == 3
    [counts] = scored(task, [document], {"predictions": [[[9, len(text), None]]]})
    assert (counts["gold"], counts["predicted"], counts["overlap"]) == (3, 3, 2)


def test_label_file_with_altered_text_is_refused(tmp_path):
    path = tmp_path / "mine.jsonl"
    path.write_text(json.dumps(label(text="Pay $6.00 now.")), encoding="utf-8")
    with pytest.raises(ValueError, match="not the text"):
        label_tasks(path)


def test_country_comes_from_the_jurisdiction():
    assert [country(j) for j in ("MX", "GB-SCT", "UK", "EU", None)] == ["MX", "GB", "GB", None, None]
