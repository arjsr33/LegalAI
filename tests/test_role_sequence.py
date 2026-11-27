import itertools
import pickle
import unittest
from types import SimpleNamespace

import numpy as np

from bharat_legal_ai.sequence import MarkovTransitions, decode_sequences, fit_transition_model


def record(key, index, **extra):
    return {"sequence_key": key, "sequence_index": index, **extra}


def priors():
    return MarkovTransitions(
        ["A", "B"], np.log([0.3, 0.7]),
        np.log([[0.8, 0.2], [0.1, 0.9]]), np.log([0.6, 0.4]), 2,
    )


class TransitionFitTests(unittest.TestCase):
    def test_smoothed_counts_normalized_and_duplicate_positions_count_once(self):
        rows = [record("a", 2), record("b", 0), record("a", 0), record("a", 1), record("a", 1)]
        model = fit_transition_model(rows, ["A", "B", "A", "B", "B"], ["A", "B", "C"])
        self.assertEqual(model.sequence_count, 2)
        self.assertEqual(model.classes, ["A", "B", "C"])
        np.testing.assert_allclose(np.exp(model.log_start), [0.4, 0.4, 0.2])
        np.testing.assert_allclose(np.exp(model.log_end), [0.4, 0.4, 0.2])
        np.testing.assert_allclose(np.exp(model.log_transition), [[0.25, 0.5, 0.25], [0.5, 0.25, 0.25], [1/3, 1/3, 1/3]])
        for values in (model.log_start, model.log_end, model.log_transition):
            self.assertTrue(np.isfinite(values).all())
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.log_transition, model.log_transition)
        self.assertEqual(restored.classes, model.classes)

    def test_conflicting_training_duplicates_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting gold"):
            fit_transition_model([record("a", 0), record("a", 0)], ["A", "B"], ["A", "B"])

    def test_training_provenance_and_invalid_inputs_rejected(self):
        for split in ("dev", "test"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "training-only"):
                fit_transition_model([record("a", 0, source_split=split)], ["A"], ["A"])
        for smoothing in (0, -1, np.nan, np.inf):
            with self.subTest(smoothing=smoothing), self.assertRaises(ValueError):
                fit_transition_model([record("a", 0)], ["A"], ["A"], smoothing=smoothing)
        with self.assertRaises(ValueError):
            fit_transition_model([], [], ["A"])
        with self.assertRaises(ValueError):
            fit_transition_model([record("a", 0)], ["B"], ["A"])


class SequenceDecodeTests(unittest.TestCase):
    def test_viterbi_matches_exhaustive_search_with_temperature(self):
        model = priors()
        scores = np.array([[1.2, 0.1], [0.8, 0.9], [1.0, 0.7]])
        weight, temperature = 0.8, 0.7
        paths = list(itertools.product(range(2), repeat=3))
        def objective(path):
            return (sum(scores[t, label] / temperature for t, label in enumerate(path))
                    + weight * (model.log_start[path[0]] + model.log_end[path[-1]]
                                + sum(model.log_transition[a, b] for a, b in zip(path, path[1:]))))
        expected = max(paths, key=objective)
        # Input order is deliberately different from chronological order.
        order = [2, 0, 1]
        actual = decode_sequences(scores[order], [record("doc", index) for index in order], model, weight, temperature)
        self.assertEqual(actual.tolist(), [model.classes[expected[index]] for index in order])

    def test_zero_weight_is_exact_argmax_with_ties_and_duplicate_broadcast(self):
        scores = np.array([[1, 3], [2, 2], [4, 1], [1, 3]], dtype=float)
        rows = [record("a", 1), record("b", 0), record("a", 0), record("a", 1)]
        actual = decode_sequences(scores, rows, priors(), transition_weight=0, temperature=0.5)
        self.assertEqual(actual.tolist(), np.asarray(priors().classes)[scores.argmax(axis=1)].tolist())

    def test_duplicate_prediction_matches_single_interval_sequence(self):
        scores = np.array([[0, 2], [1.8, 0.1], [0, 2]], dtype=float)
        actual = decode_sequences(scores, [record("a", 1), record("a", 0), record("a", 1)], priors(), 0.9)
        unique = decode_sequences(scores[[1, 0]], [record("a", 0), record("a", 1)], priors(), 0.9)
        self.assertEqual(actual.tolist(), [unique[1], unique[0], unique[1]])
        with self.assertRaisesRegex(ValueError, "equal score"):
            decode_sequences([[1, 2], [2, 1]], [record("a", 0), record("a", 0)], priors(), 0.9)

    def test_sequences_do_not_link_documents_or_annotation_versions(self):
        model = MarkovTransitions(["A", "B"], np.log([0.5, 0.5]),
                                  np.log([[0.999, 0.001], [0.001, 0.999]]), np.log([0.5, 0.5]), 1)
        rows = [record(("train", 0, 0), 0), record(("train", 0, 1), 0), record(("train", 1, 0), 0)]
        self.assertEqual(decode_sequences([[8, 0], [0, 1], [0, 1]], rows, model, 10).tolist(), ["A", "B", "B"])

    def test_singleton_uses_both_boundaries_and_empty_input_is_supported(self):
        model = MarkovTransitions(["A", "B"], np.log([0.05, 0.95]),
                                  np.log([[0.9, 0.1], [0.1, 0.9]]), np.log([0.05, 0.95]), 1)
        self.assertEqual(decode_sequences([[0.5, 0]], [record("a", 0)], model, 1).tolist(), ["B"])
        self.assertEqual(decode_sequences(np.empty((0, 2)), [], model, 1).tolist(), [])

    def test_inference_never_reads_gold_label_attributes(self):
        rows = [SimpleNamespace(sequence_key="a", sequence_index=0, label="A"),
                SimpleNamespace(sequence_key="a", sequence_index=1, label="A")]
        before = decode_sequences([[1, 2], [2, 1]], rows, priors(), 1)
        for row in rows:
            row.label = "B"
        np.testing.assert_array_equal(before, decode_sequences([[1, 2], [2, 1]], rows, priors(), 1))

    def test_invalid_scores_parameters_and_positions_rejected(self):
        for scores in ([[np.nan, 1]], [[np.inf, 1]], [[1]], [1, 2]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                decode_sequences(scores, [record("a", 0)], priors())
        for temperature in (0, -1, np.nan, np.inf):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                decode_sequences([[1, 2]], [record("a", 0)], priors(), temperature=temperature)
        for weight in (-1, np.nan, np.inf):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                decode_sequences([[1, 2]], [record("a", 0)], priors(), transition_weight=weight)
        for index in (-1, 0.5, True, None):
            with self.subTest(index=index), self.assertRaises(ValueError):
                decode_sequences([[1, 2]], [record("a", index)], priors())


if __name__ == "__main__":
    unittest.main()
