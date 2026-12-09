import copy
import unittest

from bharat_legal_ai.answer_checks import check_answer


def source(identifier, text, *, section=None, statute=False, excerpt=None):
    result = {"citation": identifier, "text": text,
              "document": {"kind": "statute" if statute else "judgment"},
              "region": "statute" if statute else "judgment"}
    if section is not None:
        result["section_number"] = section
    if excerpt is not None:
        result["context_excerpt"] = excerpt
    return result


class AnswerChecksTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            source("S1", "Limitation period.—(1) A complaint has a filing period.\n(2) Delay may be considered.\n70. Administrative control.", section="69", statute=True),
            source("S2", "The court discussed Section 17 of the 1988 Act."),
            source("S3", "Findings.—(1) The Commission may order replacement.", section=39, statute=True),
        ]

    def test_combined_citations_are_all_checked(self):
        result = check_answer("The court discussed the dispute [S1, S2, S3].", self.sources)
        self.assertTrue(result["mechanical_checks_passed"])
        self.assertEqual(result["cited_identifiers"], ["S1", "S2", "S3"])
        result = check_answer("The court discussed the dispute [S1, S99].", self.sources)
        self.assertFalse(result["identifiers_valid"])
        self.assertEqual(result["invalid_identifiers"], ["S99"])

    def test_adjacent_citations_and_semicolon_lists(self):
        result = check_answer("The court discussed the dispute [S2][S1; S3].", self.sources)
        self.assertTrue(result["identifiers_valid"])
        self.assertEqual(result["cited_identifiers"], ["S1", "S2", "S3"])

    def test_malformed_and_unclosed_citations_fail_closed(self):
        for citation in ["[S1, invented]", "[S1 S2]", "[S1-S3]", "[s1]", "[S1"]:
            with self.subTest(citation=citation):
                result = check_answer("The court held this. " + citation, self.sources)
                self.assertFalse(result["identifiers_valid"])
                self.assertTrue(result["malformed_citations"])

    def test_incidental_next_section_cannot_support_wrong_number(self):
        result = check_answer("Section 70 provides a filing period [S1].", self.sources)
        self.assertFalse(result["mechanical_checks_passed"])
        self.assertEqual(result["section_issues"][0]["section"], "70")
        self.assertNotIn("70", result["section_issues"][0]["allowed_sections"])

    def test_governing_section_and_present_subsections(self):
        result = check_answer("Sections 69(1) and 69(2) concern filing [S1].", self.sources)
        self.assertTrue(result["section_numbers_anchored"])
        self.assertTrue(result["mechanical_checks_passed"])
        result = check_answer("Section 69(3) concerns filing [S1].", self.sources)
        self.assertFalse(result["section_numbers_anchored"])

    def test_later_heading_subsections_cannot_leak_into_governing_section(self):
        excerpt = "\n69. Limitation.—(1) Filing rule.\n70. Administrative control.\n(3) Other provision."
        result = check_answer("Section 69(3) provides this rule [S1].",
                              [source("S1", excerpt, section=69, statute=True)])
        self.assertFalse(result["section_numbers_anchored"])

    def test_list_of_sections_can_use_correct_locally_cited_sources(self):
        result = check_answer("Sections 39 and 69 are shown in the supplied Act excerpts [S1, S3].", self.sources)
        self.assertTrue(result["mechanical_checks_passed"])

    def test_another_paragraph_or_unrelated_source_does_not_rescue_number(self):
        other = source("S4", "Administrative control.—(1) Standards.", section=70, statute=True)
        text = "Section 70 provides a filing period [S1].\n\nAdministrative control is separately shown [S4]."
        result = check_answer(text, self.sources + [other])
        self.assertFalse(result["section_numbers_anchored"])
        self.assertEqual(result["section_issues"][0]["checked_identifiers"], ["S1"])

    def test_case_quoted_number_cannot_rescue_wrong_direct_statute_reference(self):
        case = source("S4", "The earlier case mentioned Section 70 of a different Act.")
        result = check_answer("Section 70 gives the consumer filing period [S1, S4].", self.sources + [case])
        self.assertFalse(result["section_numbers_anchored"])
        self.assertEqual(result["section_issues"][0]["checked_identifiers"], ["S1"])

    def test_case_reported_section_is_allowed_when_literal_is_supplied(self):
        result = check_answer("The case discussed Section 17 of the 1988 Act [S2].", self.sources)
        self.assertTrue(result["mechanical_checks_passed"])
        result = check_answer("The case discussed Section 18 of the 1988 Act [S2].", self.sources)
        self.assertFalse(result["section_numbers_anchored"])

    def test_wrong_definition_subclause_is_rejected(self):
        definitions = source("S4", "Definitions.—\n(7) consumer means a person...", section=2, statute=True)
        result = check_answer("Section 2(d) defines consumer [S4].", [definitions])
        self.assertFalse(result["section_numbers_anchored"])
        self.assertTrue(check_answer("Section 2(7) defines consumer [S4].", [definitions])["mechanical_checks_passed"])

    def test_only_excerpt_seen_by_model_is_eligible(self):
        short = source("S4", "Section 17 discusses a remedy.", excerpt="The parties bought goods.")
        result = check_answer("Section 17 is discussed [S4].", [short])
        self.assertFalse(result["section_numbers_anchored"])

    def test_ordinary_numbers_do_not_become_section_anchors(self):
        result = check_answer("Section 69 applies [S4].", [source("S4", "The document has 69 pages.", statute=True)])
        self.assertFalse(result["section_numbers_anchored"])

    def test_uncited_legal_list_item_requires_review(self):
        text = ("Your kettle stopped after five months.\n\n"
                "1. The court considered repair [S2].\n"
                "2. A manufacturer must be the seller or the claim is barred.")
        result = check_answer(text, self.sources)
        self.assertTrue(result["identifiers_valid"])
        self.assertFalse(result["mechanical_checks_passed"])
        self.assertEqual(len(result["uncited_legal_paragraphs"]), 1)
        self.assertIn("manufacturer", result["uncited_legal_paragraphs"][0]["text_excerpt"])

    def test_no_citations_duplicate_ids_and_invalid_metadata_do_not_pass(self):
        self.assertFalse(check_answer("The Act requires this.", self.sources)["identifiers_valid"])
        duplicate = check_answer("The court held this [S1].", self.sources + [self.sources[0]])
        self.assertFalse(duplicate["identifiers_valid"])
        bad = source("S4", "Some text.", section="69;70", statute=True)
        self.assertFalse(check_answer("The Act applies [S4].", [bad])["mechanical_checks_passed"])

    def test_range_is_conservatively_reviewed(self):
        result = check_answer("Sections 39–69 are relevant [S1, S3].", self.sources)
        self.assertFalse(result["section_numbers_anchored"])

    def test_mechanical_pass_never_claims_entailment_and_does_not_mutate(self):
        before = copy.deepcopy(self.sources)
        result = check_answer("The court held an intentionally unverified proposition [S2].", self.sources)
        self.assertTrue(result["mechanical_checks_passed"])
        self.assertFalse(result["semantic_support_verified"])
        self.assertFalse(result["legal_correctness_verified"])
        self.assertIn("Does not verify claim support", result["scope"])
        self.assertEqual(self.sources, before)


if __name__ == "__main__":
    unittest.main()
