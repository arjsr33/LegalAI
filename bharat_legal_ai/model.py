"""Persistable, CPU-only role model with explicit whole-document context input."""

from dataclasses import dataclass

import numpy as np

from .features import build_records
from .sequence import decode_sequences


@dataclass
class RoleClassifier:
    features: object
    classifier: object
    transitions: object
    configuration: dict
    transition_weight: float = 0.0
    temperature: float = 1.0

    def decision_function(self, records):
        return self.classifier.decision_function(self.features.transform(records))

    def predict_records(self, records):
        if not records:
            return np.array([], dtype=str)
        return decode_sequences(
            self.decision_function(records), records, self.transitions,
            transition_weight=self.transition_weight, temperature=self.temperature,
        )

    def predict_spans(self, document_text, spans):
        """Classify supplied spans; segmentation quality is a separate evaluation.

        Each span supplies start/end offsets and optionally text. Return predictions
        in supplied order. Decision scores are not calibrated probabilities.
        """
        rows = [{
            "id": str(span.get("id", index)), "source_split": "inference",
            "source_document_index": 0, "annotation_index": 0,
            "start": span["start"], "end": span["end"],
            "text": span.get("text", document_text[span["start"]:span["end"]]),
        } for index, span in enumerate(spans)]
        records = build_records(rows, {0: document_text})
        predictions = self.predict_records(records)
        return [{"id": row["id"], "start": row["start"], "end": row["end"],
                 "text": row["text"], "predicted_role": str(role)}
                for row, role in zip(rows, predictions, strict=True)]
