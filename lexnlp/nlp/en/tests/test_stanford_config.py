"""Tests for the Stanford configuration module."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import importlib
from pathlib import Path

import nltk.data
import pytest

import lexnlp.config.stanford as stanford_config


def test_installed_folders_are_authorized_for_nltk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tagger = tmp_path / "stanford_nlp" / f"stanford-postagger-full-{stanford_config.STANFORD_VERSION}"
    tagger.mkdir(parents=True)
    with monkeypatch.context() as patched:
        patched.setattr("lexnlp.get_lib_path", lambda: str(tmp_path))
        patched.setattr(nltk.data, "path", [])
        importlib.reload(stanford_config)
        # The recognizer is not installed here, so only the tagger is added.
        assert nltk.data.path == [str(tagger)]
        importlib.reload(stanford_config)
        assert nltk.data.path == [str(tagger)]
    importlib.reload(stanford_config)
