"""gensim is needed to train Doc2Vec models and for nothing else, so nothing may import it."""

from __future__ import annotations

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

import subprocess
import sys

WITHOUT_GENSIM = """
import sys
sys.modules["gensim"] = None
import lexnlp.ml.gensim_utils
import lexnlp.ml.vectorizers
import lexnlp.extract.en.contracts.contract_type_detector
import lexnlp.extract.en.contracts.predictors
assert lexnlp.ml.gensim_utils.version_gensim == "not installed"
"""

WITH_GENSIM = """
import sys, types
gensim, models, callbacks = (types.ModuleType(n) for n in ("gensim", "gensim.models", "gensim.models.callbacks"))
gensim.__version__ = "4.4.0"
callbacks.CallbackAny2Vec = type("CallbackAny2Vec", (), {})
models.callbacks = callbacks
sys.modules.update({"gensim": gensim, "gensim.models": models, "gensim.models.callbacks": callbacks})
from lexnlp.ml.gensim_utils import TrainingCallback, version_gensim
assert version_gensim == "4.4.0"
assert issubclass(TrainingCallback, callbacks.CallbackAny2Vec)
"""


def _run(script: str) -> None:
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_import_without_gensim() -> None:
    _run(WITHOUT_GENSIM)


def test_training_callback_with_gensim() -> None:
    _run(WITH_GENSIM)
