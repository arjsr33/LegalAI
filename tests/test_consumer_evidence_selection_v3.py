import json
import unittest

from bharat_legal_ai.consumer_evidence_selection_v3 import (
    PROTOCOL,
    prepare_selection_v3,
    render_selection_v3,
)
from bharat_legal_ai.consumer_structured_evidence import EXCERPT


class ConsumerEvidenceSelectionV3Tests(unittest.TestCase):
    def test_abbreviation_does_not_split_holding_mid_sentence(self):
        # Pure invented housing fixture testing military/legal abbreviations.
        source_input = {
            "scenario": "Did the court reject the automatic bar mentioned in Wg. Cdr. Alpha Estates?",
            "documents": {"doc_inv_1": {"title": "Beta Homes v. Kiran", "kind": "judgment"}},
            "evidence": [{
                "citation": "S1",
                "document": "doc_inv_1",
                "kind": "judgment",
                "pdf_page": 7,
                EXCERPT: (
                    "12. In our opinion, the automatic bar applied in Wg. Cdr. Alpha Estates (supra) "
                    "cannot be treated as an inflexible rule. The relief must depend on the facts proved."
                ),
            }],
        }
        _, passages, inventory = prepare_selection_v3(source_input)
        self.assertGreaterEqual(len(passages), 1)
        self.assertIn("Wg. Cdr. Alpha Estates (supra) cannot be treated as an inflexible rule.", inventory[0]["text"])
        self.assertFalse(inventory[0]["text"].rstrip().endswith(("Wg.", "Cdr.")))
        rendered = render_selection_v3(
            json.dumps({"status": "draft", "passages": ["S1.1"], "review_topics": []}),
            source_input,
        )
        self.assertEqual(rendered["protocol"], PROTOCOL)
        self.assertEqual(len(rendered["answer"]["observations"]), 1)

    def test_cross_page_mid_sentence_continuation_is_auto_completed_from_exact_bytes(self):
        # Pure invented two-page fixture where page 5 ends mid-sentence and page 6 continues lowercase.
        source_input = {
            "scenario": "What remand direction and deadline did the court issue?",
            "documents": {"doc_inv_2": {"title": "North Society v. Metro Builders", "kind": "judgment"}},
            "evidence": [
                {
                    "citation": "S1",
                    "document": "doc_inv_2",
                    "kind": "judgment",
                    "pdf_page": 5,
                    EXCERPT: "18. We direct the Commission to decide the merits having regard to the",
                },
                {
                    "citation": "S2",
                    "document": "doc_inv_2",
                    "kind": "judgment",
                    "pdf_page": 6,
                    EXCERPT: "observations made above and dispose of the complaint within ninety days. 19. No costs.",
                },
            ],
        }
        rendered = render_selection_v3(
            json.dumps({"status": "draft", "passages": ["S1.1"], "review_topics": ["order"]}),
            source_input,
        )
        quotes = [obs["quote"] for obs in rendered["answer"]["observations"]]
        self.assertEqual(len(quotes), 2)
        self.assertTrue(quotes[0].endswith("having regard to the"))
        self.assertIn("within ninety days.", quotes[1])
        self.assertEqual(rendered["verified_spans"][1]["auto_completed"], "cross_page_continuation")
        # Exact UTF-8 byte-offset replay verification
        src_map = {e["citation"]: e[EXCERPT] for e in source_input["evidence"]}
        for obs, sp in zip(rendered["answer"]["observations"], rendered["verified_spans"]):
            raw_bytes = src_map[sp["source_id"]].encode("utf-8")
            self.assertEqual(raw_bytes[sp["start_byte"]:sp["end_byte"]].decode("utf-8"), obs["quote"])

    def test_dangling_back_reference_auto_includes_preceding_operative_passage(self):
        # Pure invented two-paragraph remand order where only the closing 'in the above terms' span was chosen.
        source_input = {
            "scenario": "What operative order did the court pass?",
            "documents": {"doc_inv_3": {"title": "Delta Cargo v. Zenith Insurance", "kind": "judgment"}},
            "evidence": [{
                "citation": "S1",
                "document": "doc_inv_3",
                "kind": "judgment",
                "pdf_page": 9,
                EXCERPT: (
                    "14. The insurer argued before the Commission that an unpleaded exclusion applied. "
                    "We reject that contention and remand the complaint to the State Commission to determine "
                    "coverage balance solely on the repudiation letter dated 10.02.2021. "
                    "15. The appeal stands allowed in the above terms. 16. Parties shall bear their own costs."
                ),
            }],
        }
        _, passages, _ = prepare_selection_v3(source_input)
        pids = list(passages)
        self.assertGreaterEqual(len(pids), 2)
        last_pid = pids[-1]
        rendered = render_selection_v3(
            json.dumps({"status": "draft", "passages": [last_pid], "review_topics": []}),
            source_input,
        )
        quotes = [obs["quote"] for obs in rendered["answer"]["observations"]]
        self.assertGreaterEqual(len(quotes), 2)
        self.assertTrue(any("remand the complaint to the State Commission" in q for q in quotes))
        self.assertTrue(any("in the above terms" in q for q in quotes))
        self.assertEqual(rendered["verified_spans"][0]["auto_completed"], "back_reference_antecedent")


if __name__ == "__main__":
    unittest.main()
