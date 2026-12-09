import json
import unittest

from bharat_legal_ai.consumer_evidence_selection import SelectionError, prepare_selection, render_selection
from bharat_legal_ai.consumer_structured_evidence import EXCERPT


def source(citation, text):
    return {"citation": citation, "document": "decision", "pdf_page": int(citation[1:]),
            "kind": "judgment", EXCERPT: text}


class EvidenceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.order = "We direct the supplier to refund ₹8,400 in 30 days. In default, interest shall run from the expiry of that period."
        self.input = {"scenario": "What did the court order and when does interest start?",
                      "documents": {"decision": {"title": "Invented proceeding", "kind": "judgment"}},
                      "evidence": [
                          source("S1", "The respondent submitted that the supplier had already paid. The Commission below was quoted as follows: We direct payment immediately."),
                          source("S2", self.order),
                      ]}

    def test_order_conditions_replay_from_same_utf8_source(self):
        _, menu, _ = prepare_selection(self.input)
        self.assertFalse(any(v.role == "operative" for v in menu.values() if v.source_id == "S1"))
        key, = (k for k, v in menu.items() if v.role == "operative")
        answer, (trace,) = render_selection(json.dumps(
            {"status": "draft", "passages": [key], "review_topics": []}), self.input)
        self.assertEqual(answer["observations"], [{"source_id": "S2", "role": "Operative order", "quote": self.order}])
        self.assertEqual(self.order.encode()[trace["start_byte"]:trace["end_byte"]].decode(), self.order)

    def test_plan_cannot_add_a_role_amount_or_unbound_source(self):
        for passages in (["S987.1"], ["S2.1", "S2.1"], [{"id": "S2.1", "role": "court"}]):
            with self.subTest(passages=passages), self.assertRaises(SelectionError):
                render_selection(json.dumps({"status": "draft", "passages": passages, "review_topics": []}), self.input)
        with self.assertRaises(SelectionError):
            render_selection(json.dumps(
                {"status": "draft", "passages": ["S2.1"], "review_topics": [], "amount": 1}), self.input)

    def test_insufficient_evidence_cannot_carry_a_decision(self):
        with self.assertRaises(SelectionError):
            render_selection(json.dumps(
                {"status": "insufficient_evidence", "passages": ["S2.1"], "review_topics": []}), self.input)
        answer, anchors = render_selection(json.dumps(
            {"status": "insufficient_evidence", "passages": [], "review_topics": ["payments"]}), self.input)
        self.assertEqual(anchors, [])
        self.assertEqual(answer["observations"], [])
        self.assertEqual(len(answer["review_topics"]), 1)


if __name__ == "__main__":
    unittest.main()
