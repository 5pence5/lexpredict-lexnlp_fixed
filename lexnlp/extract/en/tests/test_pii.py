#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""PII unit tests for English.

This module implements unit tests for the PII extraction functionality in English.

Todo:
    * Better testing for exact test in return sources
    * Add more PII examples
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os

from lexnlp.extract.common.base_path import lexnlp_test_path
from lexnlp.extract.en.pii import get_pii, get_ssns, get_us_phones
from lexnlp.tests import lexnlp_tests

SSN_EXAMPLE_LIST = [
    ("Employee ID: 123-45-6789", ["123-45-6789"]),
    ("There is no 12-34-45 SSN here.", []),
    ("Some poor soul had 078-05-1120 once upon a time.", ["078-05-1120"]),
]

US_PHONE_EXAMPLE_LIST = [
    ("Home Phone: (212) 212-2121", ["(212) 212-2121"]),
]

PII_EXAMPLE_LIST = [
    ("Employee ID: 078-05-1120", [("ssn", "078-05-1120")]),
    (
        "My ID is 078-05-1120 and my phone number is 212-212-2121",
        [("ssn", "078-05-1120"), ("us_phone", "(212) 212-2121")],
    ),
]


class TestPII:
    test_path = os.path.join(lexnlp_test_path, "lexnlp/extract/en/tests/test_pii/")

    def test_ssn_list(self):
        """
        Run the SSN extraction tests defined in test_ssn_list.csv.

        Executes the shared test harness to validate get_ssns against the CSV test data at the test path, verifying extracted values only (no source information).
        """
        lexnlp_tests.test_extraction_func_on_test_data(
            get_ssns, test_data_path=self.test_path + "test_ssn_list.csv", return_sources=False
        )

    def test_ssn_list_source(self):
        """
        Run SSN extraction test that verifies extracted SSNs along with their source information.

        This test reads test_ssn_list_source.csv from the test data path on the test class and invokes the SSN extractor with source information requested.
        """
        lexnlp_tests.test_extraction_func_on_test_data(
            get_ssns, return_sources=True, test_data_path=self.test_path + "test_ssn_list_source.csv"
        )

    def test_us_phone_list(self):
        """
        Test US phone number detection.
        :return:
        """
        lexnlp_tests.test_extraction_func_on_test_data(
            get_us_phones, return_sources=False, test_data_path=self.test_path + "test_us_phone_list.csv"
        )

    def test_us_phone_list_source(self):
        """
        Verify that US phone number extraction returns source information for each match using the test CSV data.
        """
        lexnlp_tests.test_extraction_func_on_test_data(
            get_us_phones, return_sources=True, test_data_path=self.test_path + "test_us_phone_list_source.csv"
        )

    def test_pii_list(self):
        """
        Run a test that verifies PII extraction produces the expected values for inputs in test_pii_list.csv.

        Uses the test data file located at test_pii_list.csv under the test path to compare get_pii's extracted values against expected results.
        """
        lexnlp_tests.test_extraction_func_on_test_data(
            get_pii, return_sources=False, test_data_path=self.test_path + "test_pii_list.csv"
        )

    def test_pii_list_source(self):
        lexnlp_tests.test_extraction_func_on_test_data(
            get_pii, return_sources=True, test_data_path=self.test_path + "test_pii_list_source.csv"
        )


def test_phones_after_zip_codes_and_before_notes():
    cases = {
        "Denver, CO80206 (303) 555-0135 (Name of agent)": ["(303) 555-0135"],
        "Austin, Texas 78746 (512) 555-0135 Telephone (512) 555-0136 FAX": ["(512) 555-0135", "(512) 555-0136"],
        "New York, NY 10118\n1-415-555-0155 (US)": ["(415) 555-0155"],
        "Fax: +1 412 555-0190": ["(412) 555-0190"],
        "Tel: 412 555 0190": ["(412) 555-0190"],
    }
    for text, phones in cases.items():
        assert list(get_us_phones(text)) == phones, text


def test_rows_of_numbers_are_not_phones():
    for text in ("this lease;\n\n253\n254 1968, No. 15]", "Category D | 460 840 1300 | 460"):
        assert list(get_us_phones(text)) == [], text
