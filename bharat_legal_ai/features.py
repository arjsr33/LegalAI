"""Text-only neighbour context and bounded structural features for role models."""

import math
import re
from collections import defaultdict

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.validation import check_is_fitted


PROFILE_NAMES = [
    "words", "words_structure", "words_context", "words_context_structure",
    "words_char_structure", "words_char_context_structure",
]
CONTEXT_CHARACTERS = 600


def build_records(rows, doc_texts):
    """Return unlabelled records in input order; contexts never cross versions.

    Identical source intervals are one physical context position, even when the
    original evaluation rows disagree about its label. Both original rows remain.
    """
    sequences = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        key = (row["source_split"], row["source_document_index"], row["annotation_index"])
        sequences[key][(row["start"], row["end"])].append((index, row))
    result = [None] * len(rows)
    for (split, doc_index, annotation_index), grouped in sequences.items():
        if doc_index not in doc_texts:
            raise ValueError(f"Raw text is missing for document {doc_index}")
        doc_chars = len(doc_texts[doc_index])
        positions = sorted(grouped)
        texts = []
        previous_end = 0
        for start, end in positions:
            if not 0 <= start < end <= doc_chars:
                raise ValueError(f"Invalid offsets in {split}:{doc_index}:{annotation_index}")
            if start < previous_end:
                raise ValueError(f"Nonidentical intervals overlap in {split}:{doc_index}:{annotation_index}")
            previous_end = end
            alternatives = {row["text"] for _, row in grouped[(start, end)]}
            if len(alternatives) != 1:
                raise ValueError(f"Identical interval {start}:{end} has differing text in {split}:{doc_index}:{annotation_index}")
            text = alternatives.pop()
            if not isinstance(text, str):
                raise ValueError("Passage text must be a string")
            texts.append(text)
        for order, (start, end) in enumerate(positions):
            common = {
                "text": texts[order],
                "prev_text": texts[order - 1][-CONTEXT_CHARACTERS:] if order else "",
                "next_text": texts[order + 1][:CONTEXT_CHARACTERS] if order + 1 < len(texts) else "",
                "start": start, "end": end, "doc_chars": doc_chars,
                "sequence_index": order, "sequence_count": len(positions),
                "sequence_key": f"{split}:{doc_index}:{annotation_index}",
                "document_key": f"{split}:{doc_index}",
                "source_split": split, "source_document_index": doc_index,
            }
            for original_index, row in grouped[(start, end)]:
                result[original_index] = {"id": row["id"], **common}
    return result


class TextChannel(TransformerMixin, BaseEstimator):
    """Fit one independent TF-IDF vocabulary; empty training channels stay zero."""

    def __init__(self, field="text", max_features=40000, analyzer="word", ngram_range=(1, 2), min_df=2):
        self.field = field
        self.max_features = max_features
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.min_df = min_df

    def fit(self, records, y=None):
        self.fit_transform(records, y)
        return self

    def fit_transform(self, records, y=None, **fit_params):
        texts = [record[self.field] for record in records]
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features, analyzer=self.analyzer,
            ngram_range=self.ngram_range, min_df=self.min_df,
            sublinear_tf=True, dtype=np.float32,
        )
        try:
            if len(texts) < self.min_df:
                raise ValueError("empty vocabulary")
            return self.vectorizer_.fit_transform(texts)
        except ValueError as error:
            if "empty vocabulary" not in str(error) and "After pruning, no terms remain" not in str(error):
                raise
            self.vectorizer_ = None
            return sparse.csr_matrix((len(texts), 1), dtype=np.float32)

    def transform(self, records):
        check_is_fitted(self, "vectorizer_")
        if self.vectorizer_ is None:
            return sparse.csr_matrix((len(records), 1), dtype=np.float32)
        return self.vectorizer_.transform([record[self.field] for record in records])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vectorizer_")
        return (self.vectorizer_.get_feature_names_out() if self.vectorizer_ is not None
                else np.array(["empty_training_vocabulary"], dtype=object))


class StructureFeatures(TransformerMixin, BaseEstimator):
    """Compute unlearned, bounded numerical and categorical passage properties."""

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "relative_start", "relative_end", "sequence_progress", "position_bucket",
            "log_characters", "log_words", "uppercase_fraction", "digit_fraction",
            "starts_number", "ends_colon", "first_passage", "last_passage",
        ], dtype=object)

    def fit(self, records, y=None):
        return self

    def transform(self, records):
        output = []
        for row in records:
            text = row["text"]
            chars = max(len(text), 1)
            letters = sum(character.isalpha() for character in text)
            position = row["start"] / max(row["doc_chars"], 1)
            output.append({
                "relative_start": position,
                "relative_end": row["end"] / max(row["doc_chars"], 1),
                "sequence_progress": row["sequence_index"] / max(row["sequence_count"] - 1, 1),
                "position_bucket": str(min(int(position * 20), 19)),
                "log_characters": min(math.log1p(len(text)) / math.log1p(10000), 1.0),
                "log_words": min(math.log1p(len(text.split())) / math.log1p(1000), 1.0),
                "uppercase_fraction": sum(character.isupper() for character in text) / max(letters, 1),
                "digit_fraction": sum(character.isdigit() for character in text) / chars,
                "starts_number": float(bool(re.match(r"\s*\d", text))),
                "ends_colon": float(text.rstrip().endswith(":")),
                "first_passage": float(row["sequence_index"] == 0),
                "last_passage": float(row["sequence_index"] == row["sequence_count"] - 1),
            })
        return output


def feature_spec(profile):
    if profile not in PROFILE_NAMES:
        raise ValueError(f"Unknown feature profile: {profile}")
    return {
        "profile": profile,
        "current_text": {"analyzer": "word", "ngram_range": [1, 2], "max_features": 40000, "min_df": 2},
        "context": {"enabled": "context" in profile, "characters_per_neighbour": CONTEXT_CHARACTERS,
                    "max_features_per_channel": 20000, "min_df": 2, "ngram_range": [1, 2]},
        "characters": {"enabled": "char" in profile, "analyzer": "char_wb", "ngram_range": [3, 5],
                       "max_features": 40000, "min_df": 3},
        "structure": {"enabled": "structure" in profile, "position_buckets": 20},
        "all_text_channels": {"sublinear_tf": True, "dtype": "float32"},
        "default_weights": {"words": 1.0, "previous": 0.35, "next": 0.35,
                            "structure": 0.5, "characters": 0.5},
        "boundary_policy": "Separate document and annotation version; collapse identical intervals for context only.",
        "label_features": False,
    }


def make_features(profile, context_weight=0.35, shape_weight=0.5, char_weight=0.5):
    feature_spec(profile)  # Validate the profile before constructing estimators.
    transformers = [("words", TextChannel())]
    weights = {"words": 1.0}
    if "context" in profile:
        transformers.extend([
            ("previous", TextChannel(field="prev_text", max_features=20000)),
            ("next", TextChannel(field="next_text", max_features=20000)),
        ])
        weights.update(previous=context_weight, next=context_weight)
    if "char" in profile:
        transformers.append(("characters", TextChannel(analyzer="char_wb", ngram_range=(3, 5), min_df=3)))
        weights["characters"] = char_weight
    if "structure" in profile:
        transformers.append(("structure", Pipeline([
            ("properties", StructureFeatures()),
            ("vectorize", DictVectorizer(dtype=np.float32, sparse=True)),
        ])))
        weights["structure"] = shape_weight
    return FeatureUnion(transformers, transformer_weights=weights, n_jobs=1)
