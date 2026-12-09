"""Verify that the deployable model uses the same inputs before/after saving."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import LinearSVC

from bharat_legal_ai.features import build_records, make_features
from bharat_legal_ai.model import RoleClassifier
from bharat_legal_ai.sequence import fit_transition_model


class RoleModelTests(unittest.TestCase):
    def test_saved_model_accepts_unlabelled_spans_in_original_order(self):
        texts = ["The buyer purchased an apartment and paid money. ",
                 "The purchaser paid the developer for the apartment. ",
                 "We examine the evidence and interpret the provision. ",
                 "We consider the provision and evaluate the evidence. ",
                 "The appeal is dismissed and a refund is ordered. ",
                 "The court orders a refund and dismisses the appeal. "]
        source = "".join(texts)
        rows, start = [], 0
        for index, text in enumerate(texts):
            rows.append({"id": str(index), "text": text, "start": start, "end": start + len(text),
                         "source_split": "train", "source_document_index": 0, "annotation_index": 0})
            start += len(text)
        records = build_records(rows, {0: source})
        y = np.array(["FAC", "FAC", "ANALYSIS", "ANALYSIS", "RPC", "RPC"])
        features = make_features("words_context_structure")
        classifier = LinearSVC(random_state=42).fit(features.fit_transform(records), y)
        transitions = fit_transition_model(records, y, list(classifier.classes_))
        model = RoleClassifier(features, classifier, transitions, {"profile": "words_context_structure"})
        expected = model.predict_records(records)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "role.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_array_equal(restored.predict_records(records), expected)
            spans = [{"id": row["id"], "start": row["start"], "end": row["end"]} for row in reversed(rows)]
            result = restored.predict_spans(source, spans)
            self.assertEqual([row["id"] for row in result], [row["id"] for row in reversed(rows)])
            self.assertEqual([row["predicted_role"] for row in result], list(expected[::-1]))
            self.assertEqual(restored.predict_spans("", []), [])


if __name__ == "__main__":
    unittest.main()
