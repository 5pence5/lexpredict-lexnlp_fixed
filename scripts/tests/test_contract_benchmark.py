"""Tests for the contract model benchmark and the training script, on tiny made-up archives."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from lexnlp.extract.en.contracts import runtime_model
from lexnlp.ml.catalog import download
from scripts import contract_benchmark as benchmark
from scripts import train_bundled_contract_models as training

FILLER = "The parties agree to the terms and conditions set out in this document, and each party shall perform them. "


def write_tar(path: Path, files: dict[str, str]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        folder = tarfile.TarInfo("root")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for name, text in files.items():
            data = text.encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def corpus(tmp_path, monkeypatch) -> dict[str, str]:
    """A small held-out set. Returns the raw public documents by URL."""
    held_out = tmp_path / "held_out"
    held_out.mkdir()
    contracts, cuad, samples = [], {}, {}
    for split in ("dev", "test"):
        for number in range(6):
            kind = ("LEASE AGREEMENT", "LICENSE AGREEMENT")[number % 2]
            text = f"{kind}\n\nThis {kind.title()} number {number} is made between A and B. " + FILLER * 5
            name = f"{split} Co. {number}, {kind}"
            cuad[f"root/{name}.txt"] = text
            contracts.append(("cuad", name, kind, f"{split}{number}", split))
            path = f"samples/{split}{number}.txt"
            samples[f"root-commit/{path}"] = text
            contracts.append(("contraxsuite-samples", benchmark._sample_key(path), kind, f"s{split}{number}", split))
        path = f"samples/{split}-plan.txt"
        samples[f"root-commit/{path}"] = "Retirement plan. " + FILLER
        contracts.append(
            ("contraxsuite-samples", benchmark._sample_key(path), "retirement-plan", f"plan{split}", split)
        )
    fields = ("source", "name", "contract_type", "group", "split")
    write_rows(held_out / "contracts.csv", [dict(zip(fields, row, strict=True)) for row in contracts])

    raw, not_contracts = {}, []
    for split in ("dev", "test"):
        for number in range(4):
            url = f"https://example.test/{split}/{number}"
            source = ("case-law", "federal-register")[number % 2]
            body = f"Opinion {number}. The court affirms the judgment of the district court in this appeal. " * 6
            if source == "case-law":
                raw[url] = json.dumps({"casebody": {"head_matter": None, "opinions": [{"text": body}]}})
            else:
                raw[url] = f"<html>[Notice]\n{'-' * 60}\n<b>Agency</b> &amp; rule. {body}</html>"
            text = benchmark.clean_public_document(source, raw[url])
            digest = hashlib.sha256(text.encode()).hexdigest()
            not_contracts.append({"source": source, "id": url[-6:], "split": split, "url": url, "sha256": digest})
    write_rows(held_out / "not_contracts.csv", not_contracts)

    cuad["root/unlabelled.txt"] = "Not in the list"
    cuad["root/readme.md"] = "Not a text file"
    archives = {
        benchmark.CUAD_TAG: write_tar(tmp_path / "cuad.tar.gz", cuad),
        benchmark.SAMPLES_URL: write_tar(tmp_path / "samples.tar.gz", samples),
    }

    def fetch(url: str, destination: Path) -> Path:
        if url in archives:
            return archives[url]
        if url not in raw:
            raise OSError("gone")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(raw[url], encoding="utf-8")
        return destination

    monkeypatch.setattr(benchmark, "HELD_OUT", held_out)
    monkeypatch.setattr(benchmark, "_download", fetch)
    monkeypatch.setattr(runtime_model, "ensure_tag_downloaded", archives.__getitem__)
    return raw


class TestLabels:
    """The committed label files keep their promises."""

    @pytest.mark.parametrize("name", ["contracts.csv", "not_contracts.csv"])
    def test_no_group_is_in_both_halves(self, name: str) -> None:
        halves = {}
        for split in ("dev", "test"):
            rows = benchmark._read_rows(name, split)
            assert len(rows) > 200
            halves[split] = {(row["source"], row.get("group") or row["id"]) for row in rows}
        assert not halves["dev"] & halves["test"]

    def test_sample_names_are_hashed(self) -> None:
        rows = [*benchmark._read_rows("contracts.csv", "dev"), *benchmark._read_rows("contracts.csv", "test")]
        names = [row["name"] for row in rows if row["source"] == "contraxsuite-samples"]
        assert names
        assert all(len(name) == 20 and set(name) <= set("0123456789abcdef") for name in names)


class TestLoading:
    def test_contracts(self, corpus, tmp_path) -> None:
        documents = benchmark.load_contracts("test", tmp_path)
        assert Counter(document.source for document in documents) == {"cuad": 6, "contraxsuite-samples": 7}
        assert {document.split for document in documents} == {"test"}
        assert all(document.text.startswith(document.label) for document in documents if document.label.isupper())

    def test_public_documents_are_cleaned(self, corpus, tmp_path) -> None:
        documents = benchmark.load_not_contracts("dev", tmp_path)
        assert len(documents) == 4
        notice = next(document for document in documents if document.source == "federal-register")
        assert notice.text.startswith("Agency & rule. Opinion 1.")

    @pytest.mark.parametrize("change", ["removed", "edited"])
    def test_too_many_missing_documents_stop_the_run(self, corpus, tmp_path, capsys, change: str) -> None:
        url = "https://example.test/dev/1"
        if change == "removed":
            del corpus[url]
        else:
            corpus[url] = "different"
        with pytest.raises(RuntimeError, match="Only 3 of 4 documents that are not contracts"):
            benchmark.load_not_contracts("dev", tmp_path)
        assert url in capsys.readouterr().err

    def test_download_is_cached(self, tmp_path, monkeypatch) -> None:
        calls = []

        class Session:
            content = b"text"

            def get(self, url, **_):
                calls.append(url)
                return self

            def raise_for_status(self) -> None:
                pass

        monkeypatch.setattr(download, "build_retry_session", Session)
        target = tmp_path / "folder" / "file"
        for _ in range(2):
            assert benchmark._download("https://example.test/a", target).read_bytes() == b"text"
        assert calls == ["https://example.test/a"]
        assert list(target.parent.iterdir()) == [target]


class TestScores:
    def test_contract_type(self) -> None:
        probabilities = np.array([[0.9, 0.1, 0.0], [0.6, 0.4, 0.0], [0.2, 0.3, 0.5], [0.4, 0.3, 0.3]])
        scores = benchmark.score_contract_type(probabilities, ["A", "B", "C"], ["A", "A", "C", ""], list("ABCB"))
        assert scores["documents"] == 4
        assert scores["accuracy_top1"] == 0.5
        assert scores["accuracy_top3"] == 1.0
        assert scores["answered"] == 0.75
        assert scores["accuracy_when_answered"] == pytest.approx(2 / 3)

    def test_no_answers_at_all(self) -> None:
        scores = benchmark.score_contract_type(np.array([[1.0, 0.0]]), ["A", "B"], [""], ["A"])
        assert (scores["answered"], scores["accuracy_when_answered"]) == (0.0, 0.0)

    def test_is_contract(self) -> None:
        scores = benchmark.score_is_contract([0.9, 0.4, 0.6, 0.1], [True, True, False, False])
        assert (scores["accuracy"], scores["precision"], scores["recall"], scores["roc_auc"]) == (0.5, 0.5, 0.5, 0.75)

    def test_interval_treats_a_company_as_one_observation(self) -> None:
        correct = [True] * 50 + [False] * 50
        low, high = benchmark.accuracy_interval(correct, [str(number) for number in range(100)])
        assert 0.38 < low < 0.5 < high < 0.62
        assert benchmark.accuracy_interval(correct, ["a"] * 50 + ["b"] * 50) == [0.0, 1.0]

    def test_floors(self) -> None:
        scores = {"task": {"accuracy": 0.8, "calibration_error": 0.2}}
        assert benchmark.check_floors(scores, {"task": {"accuracy": 0.8, "calibration_error": 0.2}}) == []
        assert benchmark.check_floors(
            scores, {"task": {"accuracy": 0.9, "calibration_error": 0.1, "f1": 0.5}, "other": {"f1": 0.5}}
        ) == [
            "task.accuracy is 0.800, limit 0.900",
            "task.calibration_error is 0.200, limit 0.100",
            "task.f1 was not measured",
            "other.f1 was not measured",
        ]


class TestCommand:
    def test_writes_scores_and_outcomes(self, corpus, tmp_path, capsys) -> None:
        floors = tmp_path / "floors.json"
        floors.write_text(json.dumps({"is-contract": {"accuracy": 0.0}}))
        report, outcomes = tmp_path / "out" / "report.json", tmp_path / "out" / "outcomes.json"
        options = ["--split", "test", "--cache", str(tmp_path / "cache"), "--floors", str(floors)]
        assert benchmark.main([*options, "--output-json", str(report), "--outcomes-json", str(outcomes)]) == 0
        written = json.loads(report.read_text())
        assert written == json.loads(capsys.readouterr().out)
        assert written["scores"]["contract-type/cuad"]["documents"] == 6
        # The retirement plan is left out of both tasks.
        assert written["scores"]["is-contract"]["documents"] == 12 + 4
        assert Counter(record["task"] for record in json.loads(outcomes.read_text())) == {
            "contract-type/cuad": 6,
            "contract-type/contraxsuite-samples": 6,
            "is-contract": 16,
        }

    def test_a_missed_floor_fails_the_command(self, corpus, tmp_path, capsys) -> None:
        floors = tmp_path / "floors.json"
        floors.write_text(json.dumps({"contract-type/cuad": {"accuracy_top1": 1.01}}))
        options = ["--tasks", "contract-type", "--cache", str(tmp_path), "--floors", str(floors)]
        assert benchmark.main(options) == 1
        assert "FAILED: contract-type/cuad.accuracy_top1" in capsys.readouterr().err


class TestTraining:
    @pytest.fixture
    def training_archives(self, tmp_path, monkeypatch) -> None:
        types = {}
        for number in range(12):
            for kind in ("LEASE AGREEMENT", "LICENSE AGREEMENT", "LOAN AGREEMENT"):
                words = random.Random(f"{kind}{number}").sample(FILLER.split(), 12)
                text = f"{kind}\n{kind.lower()} {' '.join(words)} " + f"{kind.split()[0].lower()} terms {number}. " * 20
                types[f"root/{kind}/{number}.txt"] = text
        types["root/RARE AGREEMENT/1.txt"] = "RARE AGREEMENT " + FILLER * 3
        types["root/NOT A CONTRACT/1.txt"] = "Letter about something else entirely. " * 10
        types["root/LEASE AGREEMENT/short.txt"] = "too short"
        archives = {runtime_model.CONTRACT_TYPE_CORPUS_TAG: write_tar(tmp_path / "types.tar.gz", types)}
        for tag in training.NEGATIVE_TAGS:
            filings = {f"root/{n}.txt": f"Filing {n} of {tag}. Net revenue increased. " * 300 for n in range(4)}
            archives[tag] = write_tar(tmp_path / f"{tag.replace('/', '_')}.tar.gz", filings)
        monkeypatch.setattr(training, "ensure_tag_downloaded", archives.__getitem__)

    def test_trains_models_the_package_can_load(self, corpus, training_archives, tmp_path) -> None:
        from lexnlp.ml.linear_text_model import load_linear_text_model

        output = tmp_path / "models"
        assert training.main(["--output", str(output), "--cache", str(tmp_path / "cache")]) == 0
        report = json.loads((output / "training_report.json").read_text())
        assert report["is_contract"] == {"contracts": 37 + 6, "not_contracts": 16 + 4}
        assert report["contract_type"]["documents"] == 37 + 6
        types = load_linear_text_model(output / "contract_type.npz")
        assert set(types.classes_) == {"LEASE AGREEMENT", "LICENSE AGREEMENT", "LOAN AGREEMENT", "OTHER CONTRACT"}
        assert types.predict(["LOAN AGREEMENT\nloan agreement loan terms"]).tolist() == ["LOAN AGREEMENT"]
        assert load_linear_text_model(output / "is_contract.npz").classes_.tolist() == [False, True]

    def test_a_limit_takes_a_repeatable_sample(self, training_archives) -> None:
        first = training.read_corpus(training.NEGATIVE_TAGS[0], limit=2, characters=300)
        assert first == training.read_corpus(training.NEGATIVE_TAGS[0], limit=2, characters=300)
        assert [len(text) for _, text in first] == [300, 300]

    def test_near_duplicates_share_a_group(self) -> None:
        texts = [
            "the lease of the shop in town",
            "the lease of the shop in town.",
            "loan of money by bank",
            "bank loan",
        ]
        groups = training.near_duplicate_groups(texts)
        assert groups[0] == groups[1] != groups[2]

    def test_renaming_keeps_the_case(self) -> None:
        text = "AGREEMENT. This Agreement is an agreement about disagreements."
        first, second = training.rename_agreement(text, random.Random(1)).split(". ")
        assert first.isupper()
        assert "greement " not in second
        assert second.endswith("disagreements.")
        assert second.split()[1].istitle()
        assert second.split()[4].islower()
