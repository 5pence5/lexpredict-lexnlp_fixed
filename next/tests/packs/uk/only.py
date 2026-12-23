"""``extract`` with the UK pack alone, so that other packs cannot change these tests."""

from functools import partial

from lexnext import extract as _extract

extract = partial(
    _extract,
    extractors=["uk.legislation", "uk.rulebooks", "uk.cases", "uk.courts", "uk.numbers"],
)
