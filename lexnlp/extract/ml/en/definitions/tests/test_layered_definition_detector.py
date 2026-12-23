__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os

import pytest

from lexnlp.extract.common.base_path import lexnlp_test_path
from lexnlp.extract.ml.en.definitions.layered_definition_detector import LayeredDefinitionDetector

TRAINING_SENTENCES = 150


@pytest.fixture(scope="module")
def detector(tmp_path_factory) -> LayeredDefinitionDetector:
    """No layered model is bundled, so train one on part of the data and load it back."""
    folder = tmp_path_factory.mktemp("layered")
    source = os.path.join(lexnlp_test_path, "lexnlp/ml/en/layered_definitions_train_data.jsonl")
    sample = folder / "sample.jsonl"
    with open(source, encoding="utf-8") as stream:
        sample.write_text("".join(stream.readlines()[:TRAINING_SENTENCES]), encoding="utf-8")
    archive = str(folder / "model.zip")
    LayeredDefinitionDetector().train_on_doccano_jsonl(archive, str(sample))
    trained = LayeredDefinitionDetector()
    trained.load_compressed(archive)
    return trained


TEXT = (
    "This employment agreement (the “Agreement”), is entered by and among Example Switzerland GmbH "
    "(the “Company” and Robert Sample (the “Executive”)."
)


def test_parse_trivial(detector):
    annotations = detector.get_annotations(TEXT)
    assert annotations
    for annotation in annotations:
        start, end = annotation.coords
        assert annotation.text == TEXT[start:end]
        assert annotation.name in annotation.text


def test_texts_over_127_tokens_do_not_overflow(detector):
    assert detector.get_annotations("The Company shall pay the Executive as agreed. " * 30 + TEXT)
