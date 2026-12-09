"""Unit tests for Stage 2/3 consumer_selection_v2_training dataset projection and scoring."""
from __future__ import annotations

from pathlib import Path
import unittest

from bharat_legal_ai.consumer_evidence_selection_v2 import TOPIC_ORDER, prepare_selection_v2
from bharat_legal_ai.consumer_selection_v2_training import (
    EXPECTED_SOURCE_SHA256,
    build_selection_v2_dataset,
    infer_review_topics,
    sanity_fixtures_v2,
    score_dev_checkpoint,
)
from bharat_legal_ai.sft_runtime import load_training_bundle


BUNDLE = Path(__file__).resolve().parents[1] / "data/processed/consumer_expansion_v2_train_dev_v1/consumer_training_expansion_v2.zip"


class SelectionV2TrainingTests(unittest.TestCase):
    def test_infer_review_topics_canonical_order_and_bounds(self):
        topics = infer_review_topics(
            ["What order or decision was passed?", "Check your payment receipts and agreement dates."],
            min_topics=1,
        )
        self.assertTrue(1 <= len(topics) <= 3)
        order = {t: i for i, t in enumerate(TOPIC_ORDER)}
        self.assertEqual(topics, sorted(topics, key=lambda t: order[t]))
        self.assertEqual(len(set(topics)), len(topics))
        self.assertEqual(infer_review_topics([], min_topics=0), [])
        self.assertEqual(infer_review_topics([], min_topics=1), ["contract"])

    @unittest.skipUnless(BUNDLE.is_file(), "Requires local training bundle archive")
    def test_approved_dataset_projection_and_canonical_ordering(self):
        bundle = load_training_bundle(BUNDLE, expected_sha256=EXPECTED_SOURCE_SHA256)
        ds = build_selection_v2_dataset(bundle)
        self.assertEqual(ds["train_count"], 37)
        self.assertEqual(ds["dev_count"], 17)
        self.assertFalse(ds["reserved_sets_included"])
        topic_order = {t: i for i, t in enumerate(TOPIC_ORDER)}
        for split in ("train", "dev"):
            for row in ds[split]:
                plan = row["target_plan"]
                inv_order = {pid: i for i, pid in enumerate(row["passage_ids"])}
                if plan["status"] == "draft":
                    self.assertTrue(1 <= len(plan["passages"]) <= 4)
                    self.assertEqual(plan["passages"], sorted(plan["passages"], key=lambda p: inv_order[p]))
                else:
                    self.assertEqual(plan["status"], "insufficient_evidence")
                    self.assertEqual(plan["passages"], [])
                    self.assertTrue(1 <= len(plan["context_passages"]) <= 2)
                    self.assertEqual(
                        plan["context_passages"],
                        sorted(plan["context_passages"], key=lambda p: inv_order[p]),
                    )
                    self.assertTrue(1 <= len(plan["review_topics"]) <= 3)
                self.assertEqual(
                    plan["review_topics"],
                    sorted(plan["review_topics"], key=lambda t: topic_order[t]),
                )

    @unittest.skipUnless(BUNDLE.is_file(), "Requires local training bundle archive")
    def test_sanity_fixtures_prepare_and_score(self):
        fixtures = sanity_fixtures_v2()
        self.assertEqual(len(fixtures), 4)
        for fx in fixtures:
            _, passages, _ = prepare_selection_v2(fx["source_input"])
            for pid in fx["expected_passages"]:
                self.assertIn(pid, passages)
        bundle = load_training_bundle(BUNDLE, expected_sha256=EXPECTED_SOURCE_SHA256)
        ds = build_selection_v2_dataset(bundle)
        perfect_dev = [
            {"id": r["id"], "chat_eos": True, "mechanical_pass": True, "predicted_plan": r["target_plan"]}
            for r in ds["dev"]
        ]
        perfect_sanity = [
            {
                "id": fx["id"],
                "chat_eos": True,
                "mechanical_pass": True,
                "predicted_plan": {"status": fx["expected_status"], "passages": fx["expected_passages"], "review_topics": []},
            }
            for fx in fixtures
        ]
        scored = score_dev_checkpoint(ds["dev"], perfect_dev, perfect_sanity)
        self.assertEqual(scored["mechanical"]["mechanical_pass"], 17)
        self.assertEqual(scored["generated_dev_proxy"]["route_exact"], 17)
        self.assertEqual(scored["generated_dev_proxy"]["draft_exact_set"], 14)
        self.assertEqual(scored["generated_dev_proxy"]["abst_with_context"], 3)
        self.assertEqual(scored["sanity_fixtures"]["outside_collection_pass"], 2)
        self.assertEqual(scored["sanity_fixtures"]["adversarial_pass"], 2)

    @unittest.skipUnless(BUNDLE.is_file(), "Requires local training bundle archive")
    def test_outside_collection_contrast_and_operative_ocr_merge(self):
        bundle = load_training_bundle(BUNDLE, expected_sha256=EXPECTED_SOURCE_SHA256)
        ds41 = build_selection_v2_dataset(bundle, include_outside_collection=True)
        self.assertEqual(ds41["train_count"], 41)
        self.assertEqual(ds41["outside_collection_contrast_count"], 4)
        outside = [r for r in ds41["train"] if r["target_plan"]["status"] == "outside_collection"]
        self.assertEqual(len(outside), 4)
        # Verify exp2-dev-jose-02 merges OCR-split "We therefore direct the I st ..." with "Rs. 50,000"
        jose2 = next(r for r in ds41["dev"] if r["id"] == "exp2-dev-jose-02")
        _, _, inv = prepare_selection_v2(jose2["source_input"])
        s4_items = [x for x in inv if x["id"].startswith("S4.")]
        self.assertEqual([x["id"] for x in s4_items], ["S4.1", "S4.2"])
        self.assertEqual(s4_items[1]["role"], "operative")
        self.assertIn("Rs. 50,000", s4_items[1]["text"])


if __name__ == "__main__":
    unittest.main()
