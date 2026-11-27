"""Train-only Markov role priors and inference without neighboring gold labels."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class MarkovTransitions:
    """Picklable log distributions; score columns follow ``classes`` order."""

    classes: list
    log_start: np.ndarray
    log_transition: np.ndarray
    log_end: np.ndarray
    sequence_count: int


def _value(record, name, default=None):
    return record.get(name, default) if isinstance(record, Mapping) else getattr(record, name, default)


def _classes(classes):
    classes = list(classes)
    if not classes or not all(isinstance(label, str) for label in classes):
        raise ValueError("classes must be a nonempty sequence of string labels")
    if len(classes) != len(set(classes)):
        raise ValueError("classes must not contain duplicates")
    return classes


def _positions(records):
    """Keep sequences independent and collect duplicate interval rows together."""
    groups = defaultdict(lambda: defaultdict(list))
    for row_index, record in enumerate(records):
        key, index = _value(record, "sequence_key"), _value(record, "sequence_index")
        if key is None or not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
            raise ValueError("Each record needs a sequence_key and nonnegative integer sequence_index")
        try:
            groups[key][int(index)].append(row_index)
        except TypeError as error:
            raise ValueError("sequence_key must be hashable") from error
    return [[rows for _, rows in sorted(positions.items())] for positions in groups.values()]


def fit_transition_model(records, y, classes, smoothing=1.0):
    """Estimate smoothed priors from caller-supplied TRAINING records/labels only.

    ``sequence_key`` must distinguish judgments and annotation versions, while
    ``sequence_index`` identifies each unique ordered interval. Equal-index gold
    labels must agree. Known dev/test provenance is rejected; callers must also
    enforce training-only provenance when records lack a ``source_split`` field.
    """
    records, y, classes = list(records), list(y), _classes(classes)
    if not records or len(records) != len(y):
        raise ValueError("Training records and labels must be nonempty and have equal lengths")
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    if any(_value(record, "source_split") in ("dev", "test") for record in records):
        raise ValueError("Transition fitting requires training-only records; dev/test labels are forbidden")
    lookup = {label: index for index, label in enumerate(classes)}
    try:
        targets = [lookup[label] for label in y]
    except (KeyError, TypeError) as error:
        raise ValueError("Every training label must occur in classes") from error
    k = len(classes)
    starts, ends = np.full(k, smoothing, dtype=float), np.full(k, smoothing, dtype=float)
    transitions = np.full((k, k), smoothing, dtype=float)
    sequences = _positions(records)
    for positions in sequences:
        labels = []
        for rows in positions:
            choices = {targets[row] for row in rows}
            if len(choices) != 1:
                raise ValueError("Conflicting gold labels at a duplicate sequence index")
            labels.append(choices.pop())
        starts[labels[0]] += 1
        ends[labels[-1]] += 1
        for left, right in zip(labels, labels[1:]):
            transitions[left, right] += 1
    return MarkovTransitions(classes, np.log(starts / starts.sum()),
                             np.log(transitions / transitions.sum(axis=1, keepdims=True)),
                             np.log(ends / ends.sum()), len(sequences))


def decode_sequences(scores, records, transitions, transition_weight=0.0, temperature=1.0):
    """Viterbi-decode score rows and return labels in their original row order.

    No gold labels are read. Duplicate indices must have numerically equal score
    rows; their mean is decoded once and its prediction is broadcast to all
    copies. Zero transition weight gives independent argmax predictions.
    """
    records, classes = list(records), _classes(transitions.classes)
    scores = np.asarray(scores, dtype=float)
    n, k = len(records), len(classes)
    if scores.shape != (n, k) or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite (number of records, number of classes) matrix")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not np.isfinite(transition_weight) or transition_weight < 0:
        raise ValueError("transition_weight must be finite and nonnegative")
    start, matrix, end = (np.asarray(values, dtype=float) for values in
                          (transitions.log_start, transitions.log_transition, transitions.log_end))
    if start.shape != (k,) or matrix.shape != (k, k) or end.shape != (k,) or not all(
            np.isfinite(values).all() for values in (start, matrix, end)):
        raise ValueError("Transition log distributions have invalid shapes or nonfinite values")
    with np.errstate(over="ignore"):
        start, matrix, end = [transition_weight * values for values in (start, matrix, end)]
    if not all(np.isfinite(values).all() for values in (start, matrix, end)):
        raise ValueError("transition_weight is too large for finite sequence potentials")
    output = np.empty(n, dtype=object)
    for positions in _positions(records):
        collapsed = []
        for rows in positions:
            values = scores[rows]
            if not np.allclose(values, values[0]):
                raise ValueError("Duplicate sequence indices must have equal score rows")
            collapsed.append(values[0] + (values - values[0]).mean(axis=0))
        collapsed = np.asarray(collapsed)
        if transition_weight == 0:
            path = collapsed.argmax(axis=1)
        else:
            # A centered log-softmax is stable even for very large finite scores.
            with np.errstate(over="ignore", under="ignore"):
                centered = (collapsed - collapsed.max(axis=1, keepdims=True)) / temperature
                emissions = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
            previous = emissions[0] + start
            back = np.zeros((len(positions), k), dtype=np.intp)
            for index in range(1, len(positions)):
                candidates = previous[:, None] + matrix
                back[index] = candidates.argmax(axis=0)
                previous = candidates[back[index], np.arange(k)] + emissions[index]
            path = np.empty(len(positions), dtype=np.intp)
            path[-1] = (previous + end).argmax()
            for index in range(len(positions) - 1, 0, -1):
                path[index - 1] = back[index, path[index]]
        for rows, label_index in zip(positions, path):
            output[rows] = classes[label_index]
    return output
