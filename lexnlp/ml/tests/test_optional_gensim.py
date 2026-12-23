"""Without gensim (Python 3.14) everything but Doc2Vec must stay importable."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import subprocess
import sys

SCRIPT = """
import sys
sys.modules["gensim"] = None
import lexnlp.ml.vectorizers
import lexnlp.extract.en.contracts.contract_type_detector
import lexnlp.extract.en.contracts.predictors
"""


def test_import_without_gensim() -> None:
    result = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
