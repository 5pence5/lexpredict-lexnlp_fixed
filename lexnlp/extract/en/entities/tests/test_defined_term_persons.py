"""A single word quoted as a defined term is not a person.

Contracts introduce parties as ``and GERALD GREENWALD (the "Employee")``. The
quoted word defines a role; it does not name a second human.
"""

from unittest import TestCase

from lexnlp.extract.en.entities.nltk_maxent import get_persons


class TestQuotedDefinedTermsAreNotPersons(TestCase):
    def test_role_words_are_not_returned_as_people(self):
        for opening, closing in (('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")):
            with self.subTest(quotes=f"{opening}{closing}"):
                text = (
                    f"a Delaware corporation (the {opening}Employer{closing}), "
                    f"and GERALD GREENWALD (the {opening}Employee{closing})."
                )
                self.assertEqual(["GERALD GREENWALD"], list(get_persons(text)))

    def test_a_surname_as_a_defined_term_is_found_where_it_is_used(self):
        text = 'by Orla Quimbleton ("Quimbleton"), and Quimbleton shall serve.'
        self.assertEqual("Orla Quimbleton", next(iter(get_persons(text))))
        self.assertIn("Quimbleton", list(get_persons(text)))
