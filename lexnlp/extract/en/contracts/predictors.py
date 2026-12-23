""" """

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# standard library
import logging
import pickle
from pathlib import Path
from types import MappingProxyType

# third-party imports
from numpy import ndarray
from pandas import Series
from sklearn.pipeline import Pipeline

# LexNLP
from lexnlp.extract.en.contracts.runtime_model import RUNTIME_CONTRACT_TYPE_TAG, correct_released_pipeline
from lexnlp.ml.document_windows import text_windows
from lexnlp.ml.predictor import ProbabilityPredictor

LOGGER = logging.getLogger(__name__)

#: Chosen on development documents: below this, most answers for types the model
#: was never taught are wrong. Raise it for fewer, surer answers.
MIN_CONTRACT_TYPE_PROBABILITY = 0.4
#: What the contract-type model answers when a contract fits none of its types.
OTHER_CONTRACT = "OTHER CONTRACT"

BUNDLED_MODELS = Path(__file__).with_name("data")


class ProbabilityPredictorIsContract(ProbabilityPredictor):
    """
    Uses a Scikit-Learn Pipeline to classify textual input as is/is-not a contract.
    """

    _DEFAULT_PIPELINE: str = "pipeline/is-contract/0.3"
    _DEFAULT_PIPELINE_ENV_VAR: str = "LEXNLP_IS_CONTRACT_MODEL_TAG"
    _BUNDLED_PIPELINES = MappingProxyType({_DEFAULT_PIPELINE: BUNDLED_MODELS / "is_contract.npz"})
    _LEGACY_FALLBACK_PIPELINE: str = "pipeline/is-contract/0.1"

    @classmethod
    def get_default_pipeline(cls):
        try:
            return super().get_default_pipeline()
        except (
            FileNotFoundError,
            EOFError,
            ImportError,
            AttributeError,
            TypeError,
            ValueError,
            pickle.UnpicklingError,
        ) as exc:
            # Respect explicit env override failures and only auto-fallback for
            # the default model tag.
            if cls.get_default_pipeline_tag() != cls._DEFAULT_PIPELINE:
                raise

            LOGGER.warning(
                "Failed to load default contract model tag=%s; falling back to legacy tag=%s. error=%s",
                cls._DEFAULT_PIPELINE,
                cls._LEGACY_FALLBACK_PIPELINE,
                exc,
                exc_info=True,
            )

            try:
                from lexnlp.ml.catalog import get_path_from_catalog
                from lexnlp.ml.doc2vec import load_pickle

                legacy_path = get_path_from_catalog(cls._LEGACY_FALLBACK_PIPELINE)
                with legacy_path.open("rb") as legacy_file:
                    return load_pickle(legacy_file)
            except Exception as fallback_error:
                raise RuntimeError(
                    "Failed to load default contract model and legacy fallback model. "
                    "Run `python scripts/bootstrap_assets.py --contract-model` and retry."
                ) from fallback_error

    def _sanity_check(self) -> None:
        """
        Ensures that the classifier makes binary predictions.
        """
        if len(self.pipeline.classes_) != 2:
            raise ValueError

    def is_contract(
        self,
        text: str,
        min_probability: float = 0.5,
        return_probability: bool = False,
        scan_whole_document: bool = False,
    ) -> bool | tuple[bool, float]:
        """
        Determines whether text is a contract.

        Args:
            text (str):
                The text to classify as a contract.

            min_probability (float=0.5):
                The minimum predicted probability required to be considered a
                positive sample (a contract).

            return_probability (bool=False):
                Whether to return the predicted probability alongside the
                classification.

            scan_whole_document (bool=False):
                The model normally reads the start of the text only, so it
                answers "is this document a contract?". Set this to answer
                "does this document contain a contract?" instead, for example
                behind a cover letter. It reads the whole text and flags more
                documents that only quote or attach a contract.

        Returns:
            Whether the text is a contract; optionally with a probability score.
        """
        if text.strip():
            windows: list[str] = text_windows(text) if scan_whole_document else [text]
            predicted_probability = float(max(self.pipeline.predict_proba(X=windows)[:, 1]))
        else:
            predicted_probability = 0.0
        classification: bool = predicted_probability >= min_probability

        if return_probability:
            return classification, predicted_probability
        return classification


class ProbabilityPredictorContractType(ProbabilityPredictor):
    """
    Uses a Scikit-Learn Pipeline to classify textual input as a type of contract.

    The default model ships inside the package. Its probabilities are
    calibrated: of the answers given with a probability near 0.8, about 80% are
    right. It reads the start of the document only, however long the text is.

    "OTHER CONTRACT" means that the text fits none of the types the model knows.
    That differs from an empty answer, which means the model cannot decide.
    """

    _DEFAULT_PIPELINE: str = "pipeline/contract-type/0.3"
    _DEFAULT_PIPELINE_ENV_VAR: str = "LEXNLP_CONTRACT_TYPE_MODEL_TAG"
    _BUNDLED_PIPELINES = MappingProxyType({_DEFAULT_PIPELINE: BUNDLED_MODELS / "contract_type.npz"})

    def _sanity_check(self) -> None:
        """
        Does nothing. No sanity check required.
        """

    @classmethod
    def get_default_pipeline(cls) -> Pipeline:
        """
        Loads the bundled model, or the one named by LEXNLP_CONTRACT_TYPE_MODEL_TAG.
        """
        pipeline = super().get_default_pipeline()
        if cls.get_default_pipeline_tag() == RUNTIME_CONTRACT_TYPE_TAG:
            return correct_released_pipeline(pipeline)
        return pipeline

    def make_predictions(
        self,
        text: str,
        top_n: int = 2,
    ) -> Series:
        """
        Args:
            text (str):
                The contract text to classify.

            top_n (int=2):
                The number of predictions to return.

        Returns:
            A descendingly-sorted Pandas Series containing with contract classes
            and the predicted probability for each respective class.

            Example:
                [('MERGER & ACQUISITION AGREEMENT', 0.46), ('UNKNOWN', 0.15), ...]
        """
        predicted_probabilities: ndarray = self.pipeline.predict_proba(X=(text,))[0]
        predictions: Series = Series(
            data=predicted_probabilities,
            index=self.pipeline.classes_,
        )
        predictions.sort_values(ascending=False, inplace=True)
        return predictions.head(n=top_n)

    @staticmethod
    def infer_classification(
        predictions: Series,
        min_probability: float = MIN_CONTRACT_TYPE_PROBABILITY,
        max_closest_probability: float = 0.75,
        unknown_classification: str = "",
    ) -> str:
        """
        Args:
            predictions (Series[str, float]):
                A descendingly-sorted Pandas Series containing with contract
                classes and the predicted probability for each respective class.

            min_probability (float=0.4):
                The minimum predicted probability required to be considered a
                positive sample.

            max_closest_probability (float=0.75):
                The second-highest prediction probability must be this less than
                the highest prediction probability multiplied by this value.

                That is, if `predictions[1] > (predictions[0] * max_closest_probability)`,
                then the `unknown_classification` will be returned.

            unknown_classification (str=''):
                The string to return when the contract type classification is
                unknown.

        Returns:
            The string name of a contract type classification.
        """
        if predictions.empty:
            return unknown_classification

        if predictions.iloc[0] < min_probability:
            return unknown_classification

        next_closest_probability: float = 0.0 if len(predictions) < 2 else predictions.iloc[1]
        if next_closest_probability > (predictions.iloc[0] * max_closest_probability):
            return unknown_classification

        return predictions.index[0]

    def detect_contract_type(
        self,
        text: str,
        min_probability: float = MIN_CONTRACT_TYPE_PROBABILITY,
        max_closest_probability: float = 0.75,
        unknown_classification: str = "",
    ) -> str:
        """
        Assigns text a contract type classification.

        The answer is "OTHER CONTRACT" for a contract that fits none of the types
        the model knows, and `unknown_classification` when the model is unsure.

        Args:
            text (str):
                The contract text to classify.

            min_probability (float=0.4):
                The minimum predicted probability required to be considered a
                positive sample.

            max_closest_probability (float=0.75):
                The second-highest prediction probability must be this less than
                the highest prediction probability multiplied by this value.

                That is, if `predictions[1] > (predictions[0] * max_closest_probability)`,
                then the `unknown_classification` will be returned.

            unknown_classification (str=''):
                The string to return when the contract type classification is
                unknown.

        Returns:
            The string name of a contract type classification.
        """
        if not text.strip():
            return unknown_classification
        predictions: Series = self.make_predictions(text, top_n=2)
        prediction: str = self.infer_classification(
            predictions=predictions,
            min_probability=min_probability,
            max_closest_probability=max_closest_probability,
            unknown_classification=unknown_classification,
        )
        return prediction
