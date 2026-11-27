import copy
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

from bharat_legal_ai.features import PROFILE_NAMES, StructureFeatures, build_records, make_features


def row(identifier, start, text, document=0, annotation=0, label="FAC"):
    return {"id": identifier, "source_split": "dev", "source_document_index": document,
            "annotation_index": annotation, "start": start, "end": start + len(text),
            "text": text, "label": label, "gold_previous_role": "ANALYSIS"}


class RoleFeatureTests(unittest.TestCase):
    def setUp(self):
        self.parts = ["First body sentence.", "Second body sentence.", "Third body sentence."]
        self.source = "\n".join(self.parts)
        self.starts = [0, len(self.parts[0]) + 1, len(self.parts[0]) + len(self.parts[1]) + 2]
        self.rows = [row(str(index), self.starts[index], text) for index, text in enumerate(self.parts)]

    def test_original_order_and_sorted_context(self):
        rows = [self.rows[2], self.rows[0], self.rows[1]]
        records = build_records(rows, {0: self.source})
        self.assertEqual([record["id"] for record in records], ["2", "0", "1"])
        by_id = {record["id"]: record for record in records}
        self.assertEqual(by_id["0"]["prev_text"], "")
        self.assertEqual(by_id["0"]["next_text"], self.parts[1])
        self.assertEqual(by_id["2"]["next_text"], "")
        self.assertEqual(by_id["2"]["prev_text"], self.parts[1])

    def test_document_and_annotation_boundaries(self):
        different_document = row("other", 0, "Other document body.", document=1)
        alternative = row("alternative", self.starts[1], self.parts[1], annotation=1)
        records = build_records(self.rows + [different_document, alternative], {0: self.source, 1: "Other document body."})
        for record in records[-2:]:
            self.assertEqual(record["prev_text"], "")
            self.assertEqual(record["next_text"], "")
            self.assertEqual(record["sequence_count"], 1)
        self.assertNotEqual(records[1]["sequence_key"], records[-1]["sequence_key"])
        self.assertNotEqual(records[0]["document_key"], records[-2]["document_key"])

    def test_conflicting_duplicate_interval_is_one_context_position(self):
        duplicate = {**self.rows[1], "id": "duplicate", "label": "STA"}
        records = build_records(self.rows + [duplicate], {0: self.source})
        self.assertEqual({k: v for k, v in records[1].items() if k != "id"},
                         {k: v for k, v in records[3].items() if k != "id"})
        self.assertEqual(records[1]["sequence_count"], 3)
        self.assertEqual(records[1]["prev_text"], self.parts[0])
        self.assertEqual(records[1]["next_text"], self.parts[2])
        features = make_features("words_char_context_structure").fit_transform(records)
        self.assertEqual((features[1] != features[3]).nnz, 0)

    def test_labels_never_affect_records_or_features(self):
        mutated = copy.deepcopy(self.rows)
        for index, item in enumerate(mutated):
            item["label"] = f"FORBIDDEN_GOLD_{index}"
            item["gold_previous_role"] = "FORBIDDEN_PREVIOUS"
        original = build_records(self.rows, {0: self.source})
        changed = build_records(mutated, {0: self.source})
        self.assertEqual(original, changed)
        self.assertTrue(all("label" not in record and "gold_previous_role" not in record for record in original))
        features = make_features("words_char_context_structure")
        first = features.fit_transform(original)
        self.assertEqual((first != features.transform(changed)).nnz, 0)

    def test_singleton_and_empty_training_context(self):
        records = build_records([self.rows[0]], {0: self.source})
        properties = StructureFeatures().transform(records)[0]
        self.assertEqual(properties["first_passage"], 1)
        self.assertEqual(properties["last_passage"], 1)
        features = make_features("words_char_context_structure").fit_transform(records)
        self.assertTrue(sparse.issparse(features))
        self.assertTrue(np.isfinite(features.data).all())

    def test_every_profile_sparse_finite_and_roundtrips(self):
        records = build_records(self.rows, {0: self.source})
        for profile in PROFILE_NAMES:
            with self.subTest(profile=profile):
                features = make_features(profile)
                matrix = features.fit_transform(records)
                self.assertTrue(sparse.issparse(matrix))
                self.assertEqual(matrix.dtype, np.float32)
                self.assertTrue(np.isfinite(matrix.data).all())
                self.assertEqual(len(features.get_feature_names_out()), matrix.shape[1])
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "features.joblib"
                    joblib.dump(features, path)
                    restored = joblib.load(path).transform(records)
                self.assertEqual((matrix != restored).nnz, 0)

    def test_context_character_limits(self):
        parts = ["a" * 800, "body", "b" * 800]
        source = " ".join(parts)
        rows = [row("first", 0, parts[0]), row("middle", 801, parts[1]), row("last", 806, parts[2])]
        middle = build_records(rows, {0: source})[1]
        self.assertEqual(middle["prev_text"], "a" * 600)
        self.assertEqual(middle["next_text"], "b" * 600)

    def test_conflicting_text_and_partial_overlap_are_rejected(self):
        duplicate = {**self.rows[0], "id": "different", "text": "Changed text"}
        with self.assertRaisesRegex(ValueError, "differing text"):
            build_records(self.rows + [duplicate], {0: self.source})
        overlapping = row("overlap", 1, "inside")
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_records(self.rows + [overlapping], {0: self.source})


if __name__ == "__main__":
    unittest.main()
