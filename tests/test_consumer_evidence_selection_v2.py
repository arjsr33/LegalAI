import json
import unittest

from bharat_legal_ai.consumer_evidence_selection import SelectionError
from bharat_legal_ai.consumer_evidence_selection_v2 import (
    HISTORICAL_CONTEXT_SCOPE,
    MAX_EXCERPT,
    SelectionPlanJSON,
    derive_quote_passage_ids,
    prepare_selection_v2,
    render_selection_v2,
    selection_messages_v2,
    selection_schema_v2,
    serialize_selection_request_v2,
)
from bharat_legal_ai.consumer_structured_decode import StructuredDecodeError
from bharat_legal_ai.consumer_structured_evidence import EXCERPT


def source(citation, text, *, page=None, document="decision", kind="judgment"):
    return {
        "citation": citation,
        "document": document,
        "pdf_page": int(citation[1:]) if page is None else page,
        "kind": kind,
        EXCERPT: text,
    }


class EvidenceSelectionV2Tests(unittest.TestCase):
    def setUp(self):
        self.submission = "4. Learned counsel for the appellant submitted that the buyer caused the delay."
        self.reasoning = "5. In our view, the builder delayed possession without justification."
        self.order = (
            "6. Accordingly, we direct the builder to refund ₹12,50,000 within 45 days. "
            "In default, interest shall run at 12% per annum from expiry of that period."
        )
        self.input = {
            "scenario": "What did the court decide and order on refund and default interest?",
            "documents": {"decision": {"title": "Invented Purchaser v. Builder", "kind": "judgment"}},
            "evidence": [
                source("S1", f"{self.submission} {self.reasoning} {self.order}", page=10),
            ],
        }

    def test_sticky_reported_resets_at_numbered_court_and_operative_paragraphs(self):
        _, passages, inventory = prepare_selection_v2(self.input)
        roles = [(item["id"], item["role"]) for item in inventory]
        self.assertEqual(roles, [("S1.1", "submission"), ("S1.2", "court"), ("S1.3", "operative")])
        answer, anchors = render_selection_v2(
            json.dumps({"status": "draft", "passages": ["S1.2", "S1.3"], "review_topics": ["dates"]}),
            self.input,
        )
        self.assertEqual([obs["role"] for obs in answer["observations"]],
                         ["Deciding court’s reasoning", "Operative order"])
        self.assertEqual(answer["observations"][1]["quote"], self.order)
        raw_excerpt = self.input["evidence"][0][EXCERPT].encode("utf-8")
        for obs, anchor in zip(answer["observations"], anchors, strict=True):
            self.assertEqual(raw_excerpt[anchor["start_byte"]:anchor["end_byte"]].decode("utf-8"), obs["quote"])
            self.assertEqual(anchor["kind"], "observation")

    def test_quoted_lower_order_stays_suppressed_until_direct_court_voice(self):
        fixture = {
            "scenario": "What did the Supreme Court order?",
            "documents": {"decision": {"title": "Invented Case", "kind": "judgment"}},
            "evidence": [
                source(
                    "S1",
                    "The State Commission order reads as follows: We direct payment of Rs. 50,000 immediately. "
                    "We direct costs of Rs. 5,000.",
                    page=4,
                ),
            ],
        }
        _, passages, _ = prepare_selection_v2(fixture)
        self.assertFalse(any(item.role == "operative" for item in passages.values()))

    def test_out_of_page_order_sources_are_ordered_chronologically_for_cross_page_attribution(self):
        fixture = {
            "scenario": "Did the court adopt the builder's grace-period argument?",
            "documents": {"decision": {"title": "Invented Case", "kind": "judgment"}},
            "evidence": [
                source("S1", "The six-month grace period must be excluded from delay computation.", page=7),
                source("S2", "5. In light of the aforesaid discussion, we direct interest from 1 May 2014.", page=8),
                source("S3", "4. The Appellant - Builder inter alia submitted that -", page=6),
            ],
        }
        _, _, inventory = prepare_selection_v2(fixture)
        self.assertEqual([item["id"] for item in inventory], ["S3.1", "S1.1", "S2.1"])
        self.assertEqual([item["role"] for item in inventory], ["submission", "submission", "court"])
        self.assertEqual(inventory[1]["speaker"], "The Appellant - Builder")

    def test_long_excerpt_up_to_6000_chars_is_accepted_and_over_limit_rejected(self):
        long_text = "5. In our view, " + ("the court examined the warranty record carefully. " * 68)
        self.assertGreater(len(long_text), 2400)
        self.assertLessEqual(len(long_text), MAX_EXCERPT)
        fixture = {
            "scenario": "What did the court examine?",
            "documents": {"decision": {"title": "Long Excerpt Case", "kind": "judgment"}},
            "evidence": [source("S1", long_text, page=3)],
        }
        _, passages, _ = prepare_selection_v2(fixture)
        self.assertTrue(passages)

        too_long = {**fixture, "evidence": [source("S1", "x" * (MAX_EXCERPT + 1), page=3)]}
        with self.assertRaises(SelectionError):
            prepare_selection_v2(too_long)

    def test_rejects_unknown_ids_duplicates_paraphrases_cross_source_and_route_mismatches(self):
        bad_payloads = [
            # Unknown passage ID
            {"status": "draft", "passages": ["S99.1"], "review_topics": []},
            # Duplicate passage ID
            {"status": "draft", "passages": ["S1.2", "S1.2"], "review_topics": []},
            # Duplicate review topic (V4 primary failure mode)
            {"status": "draft", "passages": ["S1.2"], "review_topics": ["dates", "dates"]},
            # Paraphrase / free prose masquerading as a passage ID
            {"status": "draft", "passages": ["The builder must refund Rs 12.5 lakh."], "review_topics": []},
            # Extra ungrounded field / invented amount
            {"status": "draft", "passages": ["S1.2"], "review_topics": [], "amount": "Rs. 12,50,000"},
            # Route-passage mismatch (V4 secondary failure mode)
            {"status": "insufficient_evidence", "passages": ["S1.3"], "context_passages": [], "review_topics": ["dates"]},
            # Missing required review_topics on insufficient_evidence
            {"status": "insufficient_evidence", "passages": [], "context_passages": ["S1.3"], "review_topics": []},
            # Duplicate context_passages
            {"status": "insufficient_evidence", "passages": [], "context_passages": ["S1.2", "S1.2"], "review_topics": ["dates"]},
            # Context passages smuggled into draft
            {"status": "draft", "passages": ["S1.2"], "context_passages": ["S1.3"], "review_topics": []},
            # Out-of-scope carrying passages or topics
            {"status": "outside_collection", "passages": ["S1.2"], "review_topics": []},
            {"status": "outside_collection", "passages": [], "review_topics": ["dates"]},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload), self.assertRaises(SelectionError):
                render_selection_v2(json.dumps(payload), self.input)

    def test_insufficient_evidence_supports_bounded_historical_context_with_empty_observations(self):
        raw = json.dumps({
            "status": "insufficient_evidence",
            "passages": [],
            "context_passages": ["S1.3"],
            "review_topics": ["contract", "payments"],
        })
        answer, anchors = render_selection_v2(raw, self.input)
        self.assertEqual(answer["status"], "insufficient_evidence")
        self.assertEqual(answer["observations"], [])
        self.assertEqual(len(answer["historical_context"]), 1)
        self.assertEqual(answer["historical_context"][0]["quote"], self.order)
        self.assertEqual(answer["historical_context"][0]["role"], "Operative order")
        self.assertEqual(answer["historical_context"][0]["scope"], HISTORICAL_CONTEXT_SCOPE)
        self.assertEqual(anchors[0]["kind"], "historical_context")
        self.assertEqual(len(answer["review_topics"]), 2)

    def test_outside_collection_produces_empty_observations_and_no_historical_context(self):
        raw = json.dumps({"status": "outside_collection", "passages": [], "review_topics": []})
        answer, anchors = render_selection_v2(raw, self.input)
        self.assertEqual(answer["status"], "outside_collection")
        self.assertEqual(answer["observations"], [])
        self.assertNotIn("historical_context", answer)
        self.assertEqual(anchors, [])

    def test_schema_couples_status_and_omits_draft_when_passages_empty(self):
        _, passages, _ = prepare_selection_v2(self.input)
        schema = selection_schema_v2(passages)
        self.assertEqual(len(schema["oneOf"]), 3)
        self.assertEqual(schema["oneOf"][0]["properties"]["status"], {"const": "draft"})
        self.assertEqual(schema["oneOf"][0]["properties"]["passages"]["minItems"], 1)
        self.assertEqual(schema["oneOf"][1]["properties"]["passages"]["maxItems"], 0)
        self.assertEqual(schema["oneOf"][2]["properties"]["review_topics"]["maxItems"], 0)

        empty_schema = selection_schema_v2({})
        self.assertEqual([branch["properties"]["status"]["const"] for branch in empty_schema["oneOf"]],
                         ["insufficient_evidence", "outside_collection"])
        wire = serialize_selection_request_v2({"response_format": {"type": "json_schema", "schema": schema}}).decode()
        self.assertLess(wire.index('"status":{"const":"draft"}'), wire.index('"passages":{"type":"array"'))
        self.assertLess(wire.index('"status":{"const":"insufficient_evidence"}'), wire.index('"context_passages":{'))

    def test_pytorch_dfa_accepts_valid_plans_and_rejects_duplicates_and_route_mismatches(self):
        _, passages, _ = prepare_selection_v2(self.input)
        grammar = SelectionPlanJSON(None, tuple(passages), 0, 0)
        valid_plans = [
            '{"status":"draft","passages":["S1.3","S1.2"],"review_topics":["payments","dates"]}',
            '{"status":"insufficient_evidence","passages":[],"context_passages":["S1.3"],"review_topics":["dates"]}',
            '{"status":"outside_collection","passages":[],"review_topics":[]}',
        ]
        for plan in valid_plans:
            with self.subTest(plan=plan):
                self.assertEqual(grammar.advance(grammar.initial_state, plan), ())
                render_selection_v2(plan, self.input)

        invalid_plans = [
            '{"status":"draft","passages":[],"review_topics":[]}',
            '{"status":"draft","passages":["S1.2","S1.2"],"review_topics":[]}',
            '{"status":"draft","passages":["S1.2"],"review_topics":["dates","dates"]}',
            '{"status":"draft","passages":["S9.1"],"review_topics":[]}',
            '{"status":"insufficient_evidence","passages":["S1.2"],"context_passages":[],"review_topics":["dates"]}',
            '{"status":"insufficient_evidence","passages":[],"context_passages":["S1.2","S1.2"],"review_topics":["dates"]}',
            '{"status":"insufficient_evidence","passages":[],"context_passages":[],"review_topics":[]}',
            '{"status":"outside_collection","passages":["S1.2"],"review_topics":[]}',
            '{"status":"outside_collection","passages":[],"review_topics":["dates"]}',
        ]
        for plan in invalid_plans:
            with self.subTest(invalid=plan):
                self.assertIsNone(grammar.advance(grammar.initial_state, plan))

        with self.assertRaises(StructuredDecodeError):
            SelectionPlanJSON(None, ("S1.1", "S1.1"), 0, 0)

    def test_derive_quote_passage_ids_and_shared_messages(self):
        approved_row = {
            "id": "syn-row-1",
            "messages": [
                {"role": "system", "content": "x"},
                {"role": "user", "content": json.dumps(self.input)},
                {"role": "assistant", "content": json.dumps({
                    "status": "draft",
                    "observations": [
                        {"source_id": "S1", "quote": "direct the builder to refund ₹12,50,000 within 45 days.",
                         "source_point": "Directed refund.", "comparison": "Historical case."},
                    ],
                })},
            ],
        }
        derived = derive_quote_passage_ids(approved_row)
        self.assertEqual(derived, {"status": "draft", "passages": ["S1.3"]})
        _, _, _, messages = selection_messages_v2(self.input)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])


if __name__ == "__main__":
    unittest.main()
