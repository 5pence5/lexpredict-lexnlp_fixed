"""Tests for the contract model benchmark and the training script, on tiny made-up archives."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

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


def office_file(text: str, *, word: bool = True) -> bytes:
    """Return a minimal Word or OpenDocument file."""
    tag, name = ("w:p", "word/document.xml") if word else ("text:p", "content.xml")
    body = "".join(f"<{tag}><b>{line.replace('&', '&amp;')}</b></{tag}>" for line in text.split("\n"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, f"<doc>{body}</doc>")
    return buffer.getvalue()


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def corpus(tmp_path, monkeypatch) -> dict[str, bytes]:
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
                page = json.dumps({"casebody": {"head_matter": None, "opinions": [{"text": body}]}})
            else:
                page = f"<html>[Notice]\n{'-' * 60}\n<b>Agency</b> &amp; rule. {body}</html>"
            raw[url] = page.encode()
            text = benchmark.clean_public_document(source, page)
            digest = hashlib.sha256(text.encode()).hexdigest()
            not_contracts.append({"source": source, "id": url[-6:], "split": split, "url": url, "sha256": digest})
    write_rows(held_out / "not_contracts.csv", not_contracts)

    uk_documents = []
    for split in ("dev", "test"):
        for number in range(6):
            kind = ("LEASE AGREEMENT", "")[number % 2]
            url = f"https://example.test/uk/{split}/{number}"
            opening = f"{kind}\nThis {kind.title()} number {number} & more. {FILLER}" if kind else f"Report {number}. "
            raw[url] = office_file(opening + "Findings of the department. " * 9, word=number < 3)
            digest = hashlib.sha256(raw[url]).hexdigest()
            row = {"source": "gov.uk", "url": url, "contract_type": kind, "group": f"{split}{number}", "split": split}
            uk_documents.append(row | {"sha256": digest})
    write_rows(held_out / "uk_documents.csv", uk_documents)

    cuad["root/unlabelled.txt"] = "Not in the list"
    cuad["root/readme.md"] = "Not a text file"
    with zipfile.ZipFile(tmp_path / "cuad.zip", "w") as archive:
        for name, text in cuad.items():
            archive.writestr(name, text)
    archives = {
        benchmark.CUAD_URL: tmp_path / "cuad.zip",
        benchmark.SAMPLES_URL: write_tar(tmp_path / "samples.tar.gz", samples),
    }

    def fetch(url: str, destination: Path) -> Path:
        if url in archives:
            return archives[url]
        if url not in raw:
            raise OSError("gone")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw[url])
        return destination

    monkeypatch.setattr(benchmark, "HELD_OUT", held_out)
    monkeypatch.setattr(benchmark, "_download", fetch)
    return raw


class TestLabels:
    """The committed label files keep their promises."""

    @pytest.mark.parametrize("name", ["contracts.csv", "not_contracts.csv", "uk_documents.csv"])
    def test_no_group_is_in_both_halves(self, name: str) -> None:
        halves = {}
        for split in ("dev", "test"):
            rows = benchmark._read_rows(name, split)
            assert len(rows) > 150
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
            corpus[url] = b"different"
        with pytest.raises(RuntimeError, match="Only 3 of 4 documents that are not contracts"):
            benchmark.load_not_contracts("dev", tmp_path)
        assert url in capsys.readouterr().err

    def test_uk_documents(self, corpus, tmp_path) -> None:
        documents = benchmark.load_uk_documents("test", tmp_path)
        assert [document.label for document in documents] == ["LEASE AGREEMENT", ""] * 3
        assert documents[0].text.startswith("LEASE AGREEMENT\nThis Lease Agreement number 0 & more.")
        assert documents[4].text.startswith("LEASE AGREEMENT\nThis Lease Agreement number 4 & more.")

    @pytest.mark.parametrize("change", ["removed", "edited"])
    def test_missing_uk_documents_stop_the_run(self, corpus, tmp_path, capsys, change: str) -> None:
        url = "https://example.test/uk/dev/1"
        if change == "removed":
            del corpus[url]
        else:
            corpus[url] = b"different"
        with pytest.raises(RuntimeError, match="Only 5 of 6 UK documents"):
            benchmark.load_uk_documents("dev", tmp_path)
        assert url in capsys.readouterr().err

    def test_pdf_files_go_through_pdftotext(self, tmp_path, monkeypatch) -> None:
        program = tmp_path / "pdftotext"
        program.write_text("#!/bin/sh\necho 'Tenancy text'\n")
        program.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}:{Path(shutil.which('sh')).parent}")
        path = tmp_path / "file"
        path.write_bytes(b"%PDF-1.7 ...")
        assert benchmark.read_office_file(path) == "Tenancy text"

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

    def test_other_contract_is_an_answer_but_not_a_type(self) -> None:
        probabilities = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]])
        classes = ["A", "B", "OTHER CONTRACT"]
        scores = benchmark.score_contract_type(probabilities, classes, ["OTHER CONTRACT", "A"], ["B", "A"])
        assert (scores["accuracy_top1"], scores["answered"], scores["said_other"]) == (1.0, 0.5, 0.5)
        assert scores["calibration_error"] == pytest.approx(0.5)

    def test_narrower_types_count_as_right(self) -> None:
        answers = ["SEVERANCE AGREEMENT", "BENEFIT PLAN", "LEASE AGREEMENT", "SEVERANCE AGREEMENT"]
        labels = ["EMPLOYMENT AGREEMENT", "retirement-plan", "LEASE AGREEMENT", "LEASE AGREEMENT"]
        assert benchmark.is_right(answers, labels).tolist() == [True, True, True, False]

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
        assert written["scores"]["is-contract/gov.uk"]["documents"] == 6
        assert Counter(record["task"] for record in json.loads(outcomes.read_text())) == {
            "contract-type/cuad": 6,
            "contract-type/contraxsuite-samples": 7,
            "contract-type/gov.uk": 3,
            "is-contract": 16,
            "is-contract/gov.uk": 6,
        }

    def test_a_missed_floor_fails_the_command(self, corpus, tmp_path, capsys) -> None:
        floors = tmp_path / "floors.json"
        floors.write_text(json.dumps({"contract-type/cuad": {"accuracy_top1": 1.01}}))
        options = ["--tasks", "contract-type", "--cache", str(tmp_path), "--floors", str(floors)]
        assert benchmark.main(options) == 1
        assert "FAILED: contract-type/cuad.accuracy_top1" in capsys.readouterr().err


class TestTraining:
    TYPES = (
        "LEASE AGREEMENT",
        "LICENSE AGREEMENT",
        "LOAN AGREEMENT",
        "SUPPLY AGREEMENT",
        "ESCROW AGREEMENT",
        "INDENTURE",
    )

    @pytest.fixture
    def filings(self, corpus, tmp_path, monkeypatch) -> list[str]:
        """Write small KL3M files. Returns the texts of the agreements."""
        from pyarrow import parquet, table

        texts = []
        for number in range(20):
            for kind in self.TYPES:
                words = random.Random(f"{kind}{number}").sample(FILLER.split(), 12)
                topic = kind.split()[0].lower()
                texts.append(f"{kind}\n{' '.join(words)} " + f"{topic} terms {' '.join(words)} {topic}. " * 20)
        texts += ["RESTRUCTURING AGREEMENT\n" + FILLER * 5, "no title here at all " * 40, "too short"]
        texts += ["FRANCHISE AGREEMENT\n" + "franchise fees and territory " * 30, texts[0]]
        reports = [f"Form 10-K annual report {number}. Revenue increased again. " * 200 for number in range(5)]
        reports.append("Annual report on an agreement. " * 40)

        files = {}
        for name in training.AGREEMENT_FILES[:1]:
            files[name] = texts
        for name in training.OTHER_FILES:
            files[name] = reports
        for name, content in files.items():
            rows = {
                "mime_type": ["text/plain"] * len(content) + ["application/xml", "text/plain"],
                "tokens": [[character + 300 for character in text.encode()] for text in content] + [[301], []],
            }
            buffer = io.BytesIO()
            parquet.write_table(table(rows), buffer)
            corpus[f"{training.KL3M}/{name}"] = buffer.getvalue()
        letters = {letter: number + 300 for letter, number in training.byte_alphabet().items()}
        added = [{"id": 1, "special": True, "content": "<|end|>"}, {"id": 2, "special": False, "content": "   "}]
        tokenizer = {"model": {"vocab": letters | {"語": 7}}, "added_tokens": added}
        corpus[f"{training.KL3M}/{training.TOKENIZER}"] = json.dumps(tokenizer).encode()
        monkeypatch.setattr(training, "_download", benchmark._download)
        monkeypatch.setattr(training, "AGREEMENT_FILES", training.AGREEMENT_FILES[:1])
        return texts

    def test_trains_models_the_package_can_load(self, filings, tmp_path) -> None:
        from lexnlp.ml.linear_text_model import load_linear_text_model

        output = tmp_path / "models"
        assert training.main(["--output", str(output), "--cache", str(tmp_path / "cache")]) == 0
        report = json.loads((output / "training_report.json").read_text())
        types = load_linear_text_model(output / "contract_type.npz")
        # Too few franchise agreements to learn from, and "restructuring" is not a listed type.
        assert set(types.classes_) == {*self.TYPES, "OTHER CONTRACT"}
        assert report["contract_type"]["types"] == len(self.TYPES)
        assert report["contract_type"]["examples"]["LOAN AGREEMENT"] == 20
        assert report["is_contract"]["not_contracts"] == 2 * 6 - 1 + 3 * training.UK_COPIES + 4
        assert types.predict(["LOAN AGREEMENT\nloan terms loan loan"]).tolist() == ["LOAN AGREEMENT"]
        assert types.predict(["zebra crossing quagga"]).tolist() == ["OTHER CONTRACT"]
        assert load_linear_text_model(output / "is_contract.npz").classes_.tolist() == [False, True]

    def test_tokens_become_text(self, filings, tmp_path) -> None:
        tokens = training.load_tokens(
            training._download(f"{training.KL3M}/{training.TOKENIZER}", tmp_path / "tokenizer.json")
        )
        assert (tokens[1], tokens[2], tokens[300 + ord("A")]) == (b"", b"   ", b"A")
        assert 7 not in tokens
        path = training._download(f"{training.KL3M}/{training.AGREEMENT_FILES[0]}", tmp_path / "file")
        read = list(training.read_filings(path, tokens))
        assert read == [*(text.strip()[:2200].strip() for text in filings), ""]

    def test_held_out_and_repeated_texts_are_rejected(self) -> None:
        def text(seed: int) -> str:
            return " ".join(
                random.Random(seed).choices(["".join(p) for p in ("ab", "cd", "ef", "gh", "ij", "kl")], k=400)
            )

        held_out = training.HeldOutFilter([text(1)])
        assert held_out.rejects("A cover page. " + text(1))
        assert not held_out.rejects(text(2))
        assert held_out.rejects(text(2))


class TestTitles:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Exhibit 10.1\n\nAMENDED AND RESTATED\nCREDIT AGREEMENT\namong A, B and C", "LOAN AGREEMENT"),
            ("MORTGAGE LOAN PURCHASE AGREEMENT between A and B", "RECEIVABLES PURCHASE AGREEMENT"),
            ("<PAGE> 1 Registration Rights Agreement", "REGISTRATION RIGHTS AGREEMENT"),
            ("INVESTORS’ RIGHTS AGREEMENT", "SHAREHOLDERS AGREEMENT"),
            ("Stockholder Rights Plan", "SHAREHOLDER RIGHTS PLAN"),
            ("GRANT FUNDING AGREEMENT between the Authority and the Recipient", "GRANT AGREEMENT"),
            ("SHIP MORTGAGE SURVEY AGREEMENT", training.UNLISTED),
            ("FIRST AMENDMENT TO AGREEMENT", ""),
            ("the parties signed an agreement about the weather", ""),
        ],
    )
    def test_reads_the_type(self, text: str, expected: str) -> None:
        assert training.type_from_title(text) == expected


class TestAugmentation:
    def test_long_documents_also_give_a_later_passage(self) -> None:
        text = " ".join(str(number) for number in range(3000))
        examples = training.augment([text, "short"], contracts=False, chooser=random.Random(1))
        assert len(examples) == 5
        assert examples[0] == text[: training.HEAD]
        assert examples[2] in text
        assert len(examples[2]) == training.HEAD
        assert not text.startswith(examples[2])

    def test_renaming_keeps_the_case(self) -> None:
        text = "AGREEMENT. This Agreement is an agreement about disagreements."
        first, second = training.rename_agreement(text, random.Random(1)).split(". ")
        assert first.isupper()
        assert "greement " not in second
        assert second.endswith("disagreements.")
        assert second.split()[1].istitle()
        assert second.split()[4].islower()
