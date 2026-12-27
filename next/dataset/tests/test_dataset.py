# SPDX-License-Identifier: MIT
"""Checks for the tools, and for every file in the set."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

from .. import __main__ as commands
from .. import compare, export, quick, records, review, spans, store, texts

TEXT = (
    "This Agreement is between Acme Ltd (“Supplier”) and Bolt plc (“Buyer”).\n\n"
    "1. Delivery\n\n"
    "1.1 The Supplier shall deliver the Goods within thirty  (30)\ndays of the order.\n\n"
    "1.2 If the Supplier fails to deliver, the Buyer may end this Agreement. The Buyer’s Group Buyer Ltd is not a party.\n\n"
    "Signed"
)
DRAFT = {
    "clauses": [
        {"id": "c1", "label": "1", "heading": "Delivery", "at": "2|1. Delivery"},
        {"id": "c1.1", "label": "1.1", "parent": "c1", "at": "3|1.1"},
        {"id": "c1.2", "label": "1.2", "parent": "c1", "at": "4|1.2"},
    ],
    "parties": [
        {
            "id": "p1",
            "name": "Acme Ltd",
            "kind": "company",
            "aliases": ["Supplier"],
            "at": "1|Acme Ltd",
        },
        {
            "id": "p2",
            "name": "Bolt plc",
            "kind": "company",
            "aliases": ["Buyer"],
            "not_in": ["Group Buyer Ltd"],
            "at": "1|Bolt plc",
        },
    ],
    "conditions": [{"id": "x1", "kind": "condition", "at": "4|If the Supplier fails to deliver"}],
    "times": [
        {
            "id": "t1",
            "kind": "duration",
            "value": "30",
            "unit": "day",
            "at": "3|thirty (30) days",
        }
    ],
    "deadlines": [
        {
            "id": "l1",
            "relation": "within",
            "times": ["t1"],
            "anchor": "3|the order",
            "at": "3|within >> the order",
        }
    ],
    "norms": [
        {
            "id": "n1",
            "type": "obligation",
            "trigger": "3|shall",
            "action": "3|deliver the Goods",
            "bearers": ["p1"],
            "counterparties": ["p2"],
            "deadlines": ["l1"],
        },
        {
            "id": "n2",
            "type": "right",
            "trigger": "4|may",
            "action": "4|end this Agreement",
            "bearers": ["p2"],
            "counterparties": ["p1"],
            "conditions": ["x1"],
        },
    ],
    "consequences": [
        {
            "id": "q1",
            "scope": "duty",
            "duty": "n1",
            "norm": "n2",
            "at": "4|If the Supplier fails to deliver",
        }
    ],
}
DRAFT["end"] = "5|Signed"


@pytest.fixture
def built() -> dict:
    out, problems = records.build(copy.deepcopy(DRAFT), TEXT)
    assert problems == []
    return out


@pytest.fixture
def labels(built: dict) -> dict:
    return {
        "id": "demo",
        "title": "Demo",
        "sha256": records.digest(TEXT),
        "labelled_by": "ai",
        "review": None,
        **built,
    }


def test_units_cover_every_word() -> None:
    for name in store.names():
        text = store.text(name)
        kept = "".join(text[a:b] for a, b in spans.units(text))
        assert "".join(kept.split()) == "".join(text.split()), name


def test_quotes_ignore_spacing_and_quote_style() -> None:
    quotes = spans.Quotes(TEXT)
    start, end = quotes.find("3|thirty (30) days")
    assert TEXT[start:end] == "thirty  (30)\ndays"
    start, end = quotes.find('1|("Buyer")')
    assert TEXT[start:end] == "(“Buyer”)"


@pytest.mark.parametrize(
    ("reference", "reason"),
    [
        ("4|the Buyer may not", "don't start"),
        ("4|Buyer", "found 3 times"),
        ("4#9|Buyer", "found only 3"),
        ("99|Buyer", "no unit 99"),
        ("Buyer", "unit|quote"),
        ("3|deliv", "don't start"),
        ("3|within >> the invoice", "after >>"),
    ],
)
def test_a_quote_that_is_not_one_place_is_refused(reference: str, reason: str) -> None:
    with pytest.raises(spans.QuoteError, match=reason.replace("|", r"\|")):
        spans.Quotes(TEXT).find(reference)


def test_clauses_end_where_the_next_one_begins(built: dict) -> None:
    ends = {c["id"]: c["at"]["quote"] for c in built["clauses"]}
    assert ends["c1"].endswith("not a party.")
    assert ends["c1.1"].endswith("of the order.")


def test_mentions_skip_longer_names(built: dict) -> None:
    buyer = next(p for p in built["parties"] if p["id"] == "p2")
    assert [m["quote"] for m in buyer["mentions"]] == [
        "Bolt plc",
        "Buyer",
        "Buyer",
        "Buyer",
    ]


@pytest.mark.parametrize(
    ("layer", "change", "reason"),
    [
        ("norms", {"bearers": ["p9"]}, "not found in parties"),
        ("norms", {"bearers": "p1"}, "must be a list"),
        ("norms", {"type": "duty"}, "not one of"),
        ("norms", {"colour": "red"}, "unknown field"),
        ("times", {"value": "thirty"}, "needs a number"),
        ("times", {"kind": "date", "value": "2026-13-01"}, "not YYYY-MM-DD"),
        ("consequences", {"duty": None}, "needs 'duty'"),
        ("clauses", {"parent": "c1.1"}, "inside itself"),
    ],
)
def test_mistakes_in_a_draft_are_reported(layer: str, change: dict, reason: str) -> None:
    draft = copy.deepcopy(DRAFT)
    draft[layer][0].update(change)
    _, problems = records.build(draft, TEXT)
    assert any(reason in p for p in problems), problems


def test_a_draft_compared_with_itself_agrees_fully(built: dict) -> None:
    counts = compare.compare(built, built)
    for name in (
        "norms",
        "norms.bearers",
        "norms.deadlines",
        "consequences.duty",
        "consequences.norm",
    ):
        assert compare.f1(counts, name) == 1.0


def test_a_link_to_the_wrong_party_costs_the_link_only(built: dict) -> None:
    other = copy.deepcopy(built)
    next(n for n in other["norms"] if n["id"] == "n1")["bearers"] = ["p2"]
    counts = compare.compare(built, other)
    assert compare.f1(counts, "norms") == 1.0
    assert counts["norms.bearers.both"] == 1
    assert counts["norms.bearers.a"] == counts["norms.bearers.b"] == 2


def test_ids_do_not_matter_when_comparing(built: dict) -> None:
    swap = {"p1": "p2", "p2": "p1"}
    other = json.loads(json.dumps(built))
    for party in other["parties"]:
        party["id"] = swap[party["id"]]
    for norm in other["norms"]:
        norm["bearers"] = [swap[i] for i in norm["bearers"]]
        norm["counterparties"] = [swap[i] for i in norm["counterparties"]]
    assert compare.f1(compare.compare(built, other), "norms.bearers") == 1.0


def _review(labels: dict, **changes: object) -> dict:
    prints = review.fingerprints(labels)
    answers = [{"record": i, "right": True, "print": p} for i, p in prints.items()]
    return {
        "id": "demo",
        "sha256": labels["sha256"],
        "by": "A Person",
        "on": "2026-12-23",
        "read_through": True,
        "missed": [],
        "answers": answers,
        **changes,
    }


def test_only_a_full_review_makes_a_file_human_checked(labels: dict) -> None:
    assert review.apply(labels, [_review(labels)]) == []
    assert labels["labelled_by"] == "ai+human"
    assert records.check(labels, TEXT) == []


@pytest.mark.parametrize("flaw", ["one wrong", "one missing", "not read", "missed something", "no reviews"])
def test_a_partial_review_leaves_the_file_marked_ai(labels: dict, flaw: str) -> None:
    given = _review(labels)
    if flaw == "one wrong":
        given["answers"][0]["right"] = False
    elif flaw == "one missing":
        given["answers"].pop()
    elif flaw == "not read":
        given["read_through"] = False
    elif flaw == "missed something":
        given["missed"] = [{"quote": "Signed", "note": "a date"}]
    assert review.apply(labels, [] if flaw == "no reviews" else [given])
    assert labels["labelled_by"] == "ai"


def test_an_answer_lapses_when_its_record_changes(labels: dict) -> None:
    given = _review(labels)
    next(n for n in labels["norms"] if n["id"] == "n1")["bearers"] = ["p2"]
    left = review.apply(labels, [given])
    # The deadline and consequence also show this duty and who bears it.
    unchecked = {r["id"] for layer in records.LAYERS for r in labels[layer] if not r.get("checked")}
    assert unchecked == {"n1", "l1", "q1"}
    assert left == [
        f"3 of {len(given['answers'])} records not checked yet",
        "nobody has confirmed reading the whole contract with nothing missed",
    ]


@pytest.mark.parametrize(
    ("layer", "change", "changed"),
    [
        ("times", {"value": "31"}, {"t1", "l1", "n1", "q1"}),
        ("parties", {"role": "Seller"}, {"p1", "l1", "n1", "n2", "q1"}),
        ("norms", {"deadlines": []}, {"n1", "l1", "q1"}),
        ("clauses", {"heading": "Other"}, {"c1", "c1.1", "c1.2"}),
    ],
)
def test_a_correction_changes_linked_claims_even_at_the_same_offsets(
    labels: dict, layer: str, change: dict, changed: set[str]
) -> None:
    before = review.fingerprints(labels)
    labels[layer][0].update(change)
    after = review.fingerprints(labels)
    assert {key for key in before if before[key] != after[key]} == changed


def test_review_fingerprints_ignore_id_changes_record_order_and_labeller_metadata(labels: dict) -> None:
    before = review.fingerprints(labels)
    labels["parties"][0].update(id="supplier", checked={"by": "A Person"}, disputed="A question", note="A note")
    for norm in labels["norms"]:
        for key in ("bearers", "counterparties"):
            norm[key] = ["supplier" if party == "p1" else party for party in norm[key]]
    labels["norms"].reverse()
    labels["clauses"].reverse()
    before["supplier"] = before.pop("p1")
    assert review.fingerprints(labels) == before


def test_review_fingerprints_cover_both_ends_of_each_mention(labels: dict) -> None:
    before = review.fingerprints(labels)
    mention = labels["parties"][0]["mentions"][0]
    mention["end"] -= 1
    mention["quote"] = mention["quote"][:-1]
    assert before["p1"] != review.fingerprints(labels)["p1"]


def test_a_review_needs_a_name_and_the_right_text(labels: dict) -> None:
    with pytest.raises(ValueError, match="name"):
        review.apply(labels, [_review(labels, by=" ")])
    with pytest.raises(ValueError, match="current text"):
        review.apply(labels, [_review(labels, sha256="0")])


@pytest.mark.parametrize(
    "change",
    [
        {"by": None},
        {"by": False},
        {"on": "2026-02-29"},
        {"on": "2026-12-32"},
        {"read_through": "false"},
        {"read_through": 1},
        {"answers": {}},
        {"missed": None},
        {"missed": [{"quote": "missing", "fixed": "false"}]},
        {"missed": [{"quote": "missing", "note": ["text"]}]},
        {"missed": [{"quote": "missing", "start": 4}]},
        {"missed": [{"quote": "missing", "start": True, "end": 8}]},
        {"missed": [{"quote": "missing", "start": 2, "end": 8}]},
        {"answers": [{"record": "n1", "print": "v1", "right": True, "note": {}}]},
        {"record_set": None},
    ],
)
def test_malformed_review_never_grants_or_discards_a_check(labels: dict, change: dict) -> None:
    before = copy.deepcopy(labels)
    with pytest.raises(ValueError):
        review.apply(labels, [_review(labels), _review(labels, **change)])
    assert labels == before


@pytest.mark.parametrize("right", ["false", "true", 1, 0, [], {}])
def test_only_literal_booleans_and_null_are_verdicts(labels: dict, right: object) -> None:
    given = _review(labels)
    given["answers"][-1]["right"] = right
    with pytest.raises(ValueError, match="true, false or null"):
        review.apply(labels, [given])
    assert not any(r.get("checked") for layer in records.LAYERS for r in labels[layer])


@pytest.mark.parametrize("right", [None, False])
@pytest.mark.parametrize("reversed_order", [True, False])
def test_disagreements_remain_available_to_check(labels: dict, right: bool | None, reversed_order: bool) -> None:
    answered = _review(labels)
    other = _review(labels, by="Another Person")
    answer = next(a for a in other["answers"] if a["record"] == "n1")
    answer["right"] = right
    other["answers"] = [answer]
    assert review.apply(labels, [other, answered] if reversed_order else [answered, other])
    assert labels["labelled_by"] == "ai"
    assert labels["review"]["checked"] == len(answered["answers"]) - 1
    assert [r["id"] for _, _, r, _ in quick.choose([labels], 10, 0)] == ["n1"]


def test_reapplying_the_review_history_drops_outdated_checks(labels: dict) -> None:
    given = _review(labels)
    assert review.apply(labels, [given]) == []
    labels["norms"][0]["type"] = "right"
    assert review.apply(labels, [given])
    assert labels["labelled_by"] == "ai"
    assert "checked" not in labels["norms"][0]
    assert review.apply(labels, [])
    assert labels["review"] is None
    assert not any(r.get("checked") for layer in records.LAYERS for r in labels[layer])


def test_a_deleted_label_invalidates_an_earlier_nothing_missed_claim(labels: dict) -> None:
    data, _ = json.JSONDecoder().raw_decode(review.page(labels, TEXT).split("const data = ", 1)[1])
    # Separate reviewers can read the text and check individual records.
    read = _review(labels, answers=[], record_set=data["record_set"])
    individual = _review(labels, by="Another Person", read_through=False)
    assert review.apply(labels, [read, individual]) == []
    labels["consequences"].clear()
    individual = _review(labels, by="Another Person", read_through=False)
    assert review.apply(labels, [read, individual]) == [
        "nobody has confirmed reading the whole contract with nothing missed"
    ]
    assert labels["labelled_by"] == "ai"


def test_a_file_cannot_claim_a_check_nobody_made(labels: dict) -> None:
    labels["labelled_by"] = "ai+human"
    assert any("no person has checked" in p for p in records.check(labels, TEXT))


def test_legacy_partial_reviews_contribute_answers_without_certifying_an_unknown_edition(labels: dict) -> None:
    given = _review(labels)
    remainder = _review(labels, by="Another Person", read_through=False, answers=given["answers"][-1:])
    given["answers"].pop()
    assert review.apply(labels, [given, remainder]) == [
        "nobody has confirmed reading the whole contract with nothing missed"
    ]
    assert labels["review"]["checked"] == labels["review"]["of"]
    assert labels["labelled_by"] == "ai"


def test_contract_text_cannot_break_out_of_the_page(labels: dict) -> None:
    html = review.page(labels, TEXT + "</script><script>alert(1)</script>/*REVISION*/null/*RESUME*/")
    assert "<script>alert" not in html
    assert "/*REVISION*/null/*RESUME*/" in html


def test_review_pages_carry_their_own_file_reader(labels: dict) -> None:
    for html in (review.page(labels, TEXT), quick.page({"demo": (labels, TEXT)})):
        assert "/*RESUME*/" not in html
        assert html.count("function offerResume(") == 1
        assert '<input id="file" type="file"' in html
        assert "<script src" not in html


def _revision(html: str) -> str:
    match = re.search(r'const revision = "([0-9a-f]{64})";', html)
    assert match
    return match.group(1)


def test_quick_progress_belongs_to_one_complete_set_of_questions(labels: dict) -> None:
    # The first 13 records are identical, which used to select the same saved answers.
    files = {str(i): (dict(labels, id=str(i)), TEXT) for i in range(15)}
    named = {(name, "n1"): "" for name in files}

    def revision() -> str:
        return _revision(quick.page(files, first=named, at_random=0))

    versions = [revision()]
    assert revision() == versions[0]
    named["14", "n1"] = "Who bears the duty?"
    versions.append(revision())
    files["14"][0]["sha256"] = records.digest(TEXT + " ")
    versions.append(revision())
    files["14"] = (dict(labels, id="14", norms=copy.deepcopy(labels["norms"])), TEXT)
    files["14"][0]["norms"][0]["bearers"] = ["p2"]
    versions.append(revision())
    assert len(set(versions)) == len(versions)


def test_a_changed_label_requires_a_fresh_read_through_confirmation(labels: dict) -> None:
    before = _revision(review.page(labels, TEXT))
    labels["norms"][0]["bearers"] = ["p2"]
    assert _revision(review.page(labels, TEXT)) != before


def test_every_label_file_is_sound() -> None:
    assert store.names()
    for name in store.names():
        assert records.check(store.labels(name), store.text(name)) == [], name


def test_label_files_match_their_settled_drafts() -> None:
    for name in store.names():
        out, problems = records.build(store.draft(name, "final"), store.text(name))
        assert problems == [], name
        data = store.labels(name)
        for layer in records.LAYERS:
            kept = [{k: v for k, v in r.items() if k not in {"found_by", "checked", "disputed"}} for r in data[layer]]
            assert kept == out[layer], f"{name} {layer}"


def test_human_checked_files_have_a_review_behind_them() -> None:
    for name in store.names():
        if store.labels(name)["labelled_by"] != "ai":
            assert store.reviews(name), name


def test_related_contracts_share_a_split() -> None:
    splits: dict[str, set[str]] = {}
    for name in store.names():
        data = store.labels(name)
        splits.setdefault(data["group"], set()).add(data["split"])
    assert all(len(found) == 1 for found in splits.values())


def test_scoreboard_spans_quote_the_text() -> None:
    for name in store.names():
        row = export.flat(store.labels(name), store.text(name))
        for span in row["spans"]:
            assert row["text"][span["start"] : span["end"]] == span["quote"]
            assert "value" in span or span.get("ignore") or span["type"] in {"party", "definition"}


@pytest.mark.parametrize("name", store.names())
def test_no_direct_contact_details(name):
    """Contracts name officers and officials, but nobody's own email or a source we may not reuse."""
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", store.text(name))
    source = texts.sources()[name]
    assert source["licence"] in {*("OGL-UK-3.0", "OGL-CA-2.0", "CC-BY-4.0", "CC0-1.0", "EU-2011-833", "US-PD", "PD")}
    for start, end in source.get("mask", []):
        assert set(store.text(name)[start:end]) <= {"X", " "}
    if saved := source.get("saved"):  # the copy we keep must be masked as well, not only the text made from it
        assert not re.search(r"\w@", (texts.HERE / "saved" / saved).read_text("utf-8"))


def test_a_term_defined_twice_shares_its_uses_by_clause() -> None:
    text = "This is Acme (Seller).\n\n1 Seller sells.\n\nSchedule 1\n\nSeller means Beta. Seller pays."
    draft = {
        "clauses": [{"id": "c1", "label": "1", "at": "2|1"}, {"id": "s1", "label": "Schedule 1", "at": "3|Schedule 1"}],
        "definitions": [
            {"id": "d1", "term": "1|Seller", "meaning": "1|Acme"},
            {"id": "d2", "term": "4#1|Seller", "meaning": "4|Beta"},
        ],
    }
    built, problems = records.build(draft, text)
    assert not problems
    starts = {d["id"]: [u["start"] for u in d["uses"]] for d in built["definitions"]}
    every = [i for i in range(len(text)) if text.startswith("Seller", i)]
    assert starts == {"d1": every[:2], "d2": every[2:]}


def test_quick_check_puts_disputed_labels_first_then_random_ones(labels: dict) -> None:
    norm = labels["norms"][0]
    norm["disputed"] = "The bearer looks wrong."
    picked = quick.choose([labels], doubtful=1, at_random=3)
    assert [p[3] for p in picked] == ["doubtful", "random", "random", "random"]
    assert picked[0][2] is norm
    assert len({p[2]["id"] for p in picked}) == 4
    assert "clauses" not in {p[1] for p in picked}
    norm["checked"] = {"by": "A Person", "on": "2026-12-23"}
    assert norm["id"] not in {p[2]["id"] for p in quick.choose([labels], 1, 100)}


def test_quick_check_can_start_with_named_labels(labels: dict) -> None:
    norm, party = labels["norms"][0], labels["parties"][0]
    norm["disputed"] = "The bearer looks wrong."
    picked = quick.choose([labels], doubtful=20, at_random=2, first=[("demo", party["id"])])
    assert [(p[2]["id"], p[3]) for p in picked][0] == (party["id"], "doubtful")
    assert [p[3] for p in picked] == ["doubtful", "random", "random"]


def test_full_context_travels_once_per_contract_and_only_for_selected_cards(labels: dict) -> None:
    files = {"demo": (labels, TEXT), "unused": (dict(labels, id="unused"), "Unselected text")}
    questions = {("demo", "n1"): "", ("demo", "n2"): ""}
    for context in (True, False):
        html = quick.page(files, first=questions, at_random=0, context=context)
        cards, _ = json.JSONDecoder().raw_decode(html.split("const cards = ", 1)[1])
        assert "Unselected text" not in html
        assert [c.get("source") for c in cards] == [TEXT if context else None, None]
        for c in cards:
            if context:
                assert TEXT.startswith(c["text"][1], c["start"])
            else:
                assert "start" not in c


def test_quick_reads_only_selected_contracts_and_reports_stale_questions(
    labels: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(texts, "sources", lambda: {"demo": {"split": "dev"}, "other": {"split": "test"}})
    # Reading either the text or the labels of the other file would raise KeyError.
    monkeypatch.setattr(store, "labels", {"demo": labels}.__getitem__)
    monkeypatch.setattr(store, "text", {"demo": TEXT}.__getitem__)
    first = tmp_path / "questions.txt"
    first.write_text("  # Pick two\nother n1 An unrelated question\ndemo old\ndemo p1 Who signs?\ndemo n2\n")
    out = tmp_path / "quick.html"
    argv = ["dataset", "quick", str(out), "--split", "dev", "--first", str(first), "--random", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    assert commands.main() == 0
    assert "skipping demo old" in capsys.readouterr().err
    cards, _ = json.JSONDecoder().raw_decode(out.read_text(encoding="utf-8").split("const cards = ", 1)[1])
    assert [(c["file"], c["record"], c["ask"]) for c in cards] == [("demo", "p1", "Who signs?"), ("demo", "n2", "")]


def test_disputed_queue_has_no_random_fill_or_checked_items(
    labels: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(texts, "sources", lambda: {"demo": {"split": "dev"}, "other": {"split": "test"}})
    monkeypatch.setattr(store, "labels", {"demo": labels}.__getitem__)
    monkeypatch.setattr(store, "text", {"demo": TEXT}.__getitem__)
    out = tmp_path / "queue.html"
    args = ["dataset", "quick", str(out), "--split", "dev", "--disputed"]
    monkeypatch.setattr(sys, "argv", args)
    for norm in labels["norms"][:2]:
        norm["disputed"] = "The claim is ambiguous."
    checked = {"by": "Reviewer", "on": "2026-12-26"}
    labels["norms"][0]["checked"] = checked
    assert commands.main() == 0
    page = out.read_text(encoding="utf-8")
    cards, _ = json.JSONDecoder().raw_decode(page.split("const cards = ", 1)[1])
    assert [(c["file"], c["record"], c["ask"]) for c in cards] == [("demo", "n2", "")]
    labels["norms"][1]["checked"] = checked
    with pytest.raises(SystemExit, match="No disputed labels left"):
        commands.main()
    assert out.read_text(encoding="utf-8") == page


@pytest.mark.parametrize(
    ("args", "questions", "problem"),
    [
        (["other"], "", "outside the selected set"),
        (["--doubtful", "-1"], "", "negative"),
        (["--random", "-1"], "", "negative"),
        (["--random", "0", "--doubtful", "0"], "", "No unchecked labels"),
        ([], "demo", "expected a contract and a label"),
        ([], "missing n1", "unknown contract"),
        ([], "demo n1\ndemo n1", "duplicate question"),
        ([], "demo old", "no matching questions"),
        ([], "other n1", "no matching questions"),
    ],
)
def test_quick_refuses_invalid_selections_before_overwriting_a_page(
    labels: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], questions: str, problem: str
) -> None:
    monkeypatch.setattr(texts, "sources", lambda: {"demo": {"split": "dev"}, "other": {"split": "test"}})
    monkeypatch.setattr(store, "labels", {"demo": labels}.__getitem__)
    monkeypatch.setattr(store, "text", {"demo": TEXT}.__getitem__)
    out = tmp_path / "quick.html"
    out.write_text("previous page")
    argv = ["dataset", "quick", str(out), *args, "--split", "dev"]
    if questions:
        first = tmp_path / "questions.txt"
        first.write_text(questions)
        argv.extend(["--first", str(first)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match=problem):
        commands.main()
    assert out.read_text() == "previous page"


@pytest.mark.parametrize("command", ["quick", "review"])
def test_review_commands_refuse_labels_for_another_text(
    labels: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr(texts, "sources", lambda: {"demo": {"split": "dev"}})
    monkeypatch.setattr(store, "labels", {"demo": labels}.__getitem__)
    monkeypatch.setattr(store, "text", {"demo": TEXT + " changed"}.__getitem__)
    out = tmp_path / "check.html"
    args = ["demo", str(out)] if command == "review" else [str(out)]
    monkeypatch.setattr(sys, "argv", ["dataset", command, *args])
    with pytest.raises(SystemExit, match="current text of demo"):
        commands.main()
    assert not out.exists()


def test_quick_answers_mark_only_what_was_confirmed(labels: dict) -> None:
    prints = review.fingerprints(labels)
    n1, n2, x1 = labels["norms"][0]["id"], labels["norms"][1]["id"], labels["conditions"][0]["id"]
    given = {
        "by": "A Person",
        "on": "2026-12-23",
        "quick": [
            {
                "file": "demo",
                "sha256": labels["sha256"],
                "record": i,
                "print": prints[i],
                "picked": p,
                "right": r,
                "note": "",
            }
            for i, p, r in ((n1, "random", True), (n2, "doubtful", False), (x1, "random", None))
        ],
    }
    left = review.apply(labels, quick.split(given))
    assert [n.get("checked") for n in labels["norms"][:2]] == [{"by": "A Person", "on": "2026-12-23"}, None]
    assert f"{n2} marked wrong:" in left and f"{x1} not sure:" in left
    assert labels["labelled_by"] == "ai"
    assert quick.tally([given]) == (
        "Picked at random: 1 right, 0 wrong, 1 not sure\nMost doubtful: 0 right, 1 wrong, 0 not sure"
    )


def test_repeat_downloads_count_one_verdict_per_reviewer_and_claim() -> None:
    answer = {"file": "demo", "sha256": "a", "record": "n1", "print": "v1", "picked": "random", "right": True}
    first = {"by": "A", "on": "2026-12-23", "quick": [answer]}
    other = dict(first, by="B")
    targeted = dict(first, by=" A ", quick=[dict(answer, picked="doubtful", right=False)])
    stale = dict(first, quick=[dict(answer, print="v0", right=False)])
    pages = [first, other, first, targeted, first, stale]
    for downloads in (pages, pages[::-1]):
        assert quick.tally(downloads, current={"demo": {"n1": "v1"}}) == (
            "Picked at random: 1 right, 0 wrong, 0 not sure\nMost doubtful: 0 right, 0 wrong, 1 not sure"
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sha256": "different"}, "mix different texts"),
        ({"record": "n1"}, "duplicate answer"),
        ({"right": "false"}, "true, false or null"),
        ({"picked": "other"}, "doubtful or random"),
        ({"file": None}, "file id"),
    ],
)
def test_quick_rejects_ambiguous_or_malformed_answers(labels: dict, change: dict, message: str) -> None:
    prints = review.fingerprints(labels)
    answers = [
        dict(file="demo", sha256=labels["sha256"], record=i, print=prints[i], right=True, picked="random")
        for i in ("n1", "n2")
    ]
    answers[1].update(change)
    with pytest.raises(ValueError, match=message):
        quick.split({"by": "A Person", "on": "2026-12-23", "quick": answers})


def test_every_label_can_be_said_in_plain_words() -> None:
    for name in store.names():
        plain = quick.Plain(data := store.labels(name))
        for layer in records.LAYERS:
            if layer != "clauses":
                assert all(plain.claim(layer, record)[0] for record in data[layer])


def test_a_longer_party_name_keeps_its_mentions_when_a_shorter_one_excludes_it():
    text = "Eastern Board and South Eastern Board agree. Eastern Board Ltd is not a party.\n"
    draft = {
        "parties": [
            {
                "id": "p1",
                "name": "Eastern Board",
                "kind": "company",
                "at": "1#1|Eastern Board",
                "not_in": ["South Eastern Board", "Eastern Board Ltd"],
            },
            {"id": "p2", "name": "South Eastern Board", "kind": "company", "at": "1|South Eastern Board"},
        ]
    }
    out, problems = records.build(draft, text)
    assert not problems
    assert [len(p["mentions"]) for p in out["parties"]] == [1, 1]


@pytest.mark.parametrize("name", store.names())
def test_every_party_says_whether_it_makes_the_contract(name: str) -> None:
    standings = [party.get("standing") for party in store.labels(name)["parties"]]
    assert set(standings) <= {"contracting", "other"}
    assert "contracting" in standings
