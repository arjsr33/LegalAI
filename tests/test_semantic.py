"""Semantic retrieval mechanics without substituting fake benchmark accuracy."""

import json
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from bharat_legal_ai.database import ResearchStore
from bharat_legal_ai.semantic import (DIMENSIONS, MATCHING_METHOD, MAX_TOKENS, MODEL_ID, MODEL_REVISION,
                                      POOLING_METHOD, WINDOW_STRIDE, SemanticSearch,
                                      SemanticUnavailable, corpus_fingerprint, digest,
                                      mean_pool_normalize, token_windows)


class WindowAndPoolingTests(unittest.TestCase):
    def test_long_text_windows_cover_every_token_without_gaps_or_truncation(self):
        body = list(range(1200))
        windows = token_windows(body, cls_id=-1, sep_id=-2)
        self.assertTrue(all(len(window) <= 256 for window in windows))
        self.assertEqual(set(value for window in windows for value in window[1:-1]), set(body))
        self.assertEqual(windows[0][-63:-1], windows[1][1:63])
        self.assertEqual(token_windows([], cls_id=-1, sep_id=-2), [[-1, -2]])

    def test_padding_does_not_affect_attention_mask_mean_pooling(self):
        hidden = np.array([[[1, 0], [0, 1], [1e9, -1e9]]])
        actual = mean_pool_normalize(hidden, np.array([[1, 1, 0]]))
        np.testing.assert_allclose(actual, [[1 / math.sqrt(2), 1 / math.sqrt(2)]], atol=1e-7)
        with self.assertRaises(SemanticUnavailable):
            mean_pool_normalize(np.zeros((1, 2, 2)), np.ones((1, 2)))


class SemanticRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        corpus = self.root / "data/processed/corpus"
        corpus.mkdir(parents=True)
        for name in ("documents.jsonl", "pages.jsonl", "passages.jsonl"):
            (corpus / name).write_text("[]\n")
        model = self.root / "models/semantic"
        model.mkdir(parents=True)
        for name in ("model_quint8_avx2.onnx", "tokenizer.json", "tokenizer_config.json"):
            (model / name).write_text("fixture")
        self.model_folder = model
        self.model_sha256 = digest(model / "model_quint8_avx2.onnx")
        # Fixtures use tiny fake model bytes; no ONNX/session/network is involved.
        model_pin = patch("bharat_legal_ai.semantic.MODEL_SHA256", self.model_sha256)
        model_pin.start()
        self.addCleanup(model_pin.stop)
        self.source_manifest = {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                                "files": [{"local_path": name, "sha256": digest(model / name)}
                                          for name in ("model_quint8_avx2.onnx", "tokenizer.json", "tokenizer_config.json")]}
        (model / "source_manifest.json").write_text(json.dumps(self.source_manifest))
        self.folder = self.root / "data/processed/semantic"
        self.folder.mkdir(parents=True)
        # One passage has two windows; its best window must determine its rank.
        self.ids = ["housing:a", "housing:a", "housing:b", "goods:c", "statute:d"]
        vectors = np.zeros((len(self.ids), DIMENSIONS), dtype=np.float32)
        for row, score in enumerate((0.1, 0.9, 0.7, 0.7, 1.0)):
            vectors[row, :2] = [score, math.sqrt(1 - score * score)]
        np.save(self.folder / "vectors.npy", vectors, allow_pickle=False)
        (self.folder / "windows.json").write_text(json.dumps(self.ids))
        self.manifest = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "model_sha256": self.model_sha256,
                         "model_source_manifest_sha256": digest(model / "source_manifest.json"),
                         "dimensions": DIMENSIONS, "maximum_tokens": MAX_TOKENS, "window_stride": WINDOW_STRIDE,
                         "window_special_tokens": 2, "pooling": POOLING_METHOD, "matching": MATCHING_METHOD,
                         "corpus_fingerprint": corpus_fingerprint(corpus), "passages": 4, "windows": 5}
        self.write_manifest()
        self.store = ResearchStore(self.root / "research.db")
        self.store.initialize()
        self.store.put_metadata("corpus_fingerprint", self.manifest["corpus_fingerprint"])
        with self.store.connection() as connection:
            for category, date in (("housing", "2020-01-01"), ("goods", "2022-01-01"), ("statute", "2019-01-01")):
                metadata = json.dumps({"id": category, "title": category, "category": category, "date": date})
                connection.execute("INSERT INTO documents VALUES(?,?,?,?,?,?)", (category, category, category, "judgment", date, metadata))
            for identifier in set(self.ids):
                category = identifier.split(":")[0]
                text = f"Exact original source for {identifier}."
                connection.execute("INSERT INTO passages VALUES(?,?,?,?,?,?,?,?,?,?,?)", (identifier, category, 1, 0, len(text), 0, len(text), text, text, "statute" if category == "statute" else "judgment", 0))
        self.search = SemanticSearch(self.root)
        self.search._load(self.store)
        self.install_fake_encoder()

    def write_manifest(self):
        self.manifest["artifacts"] = [{"path": name, "sha256": digest(self.folder / name)} for name in ("vectors.npy", "windows.json")]
        (self.folder / "index_manifest.json").write_text(json.dumps(self.manifest))

    def install_fake_encoder(self):
        class Encoder:
            def encode(self, text):
                vector = np.zeros((1, DIMENSIONS), dtype=np.float32)
                vector[0, 0] = 1
                return vector
        self.search._encoder = Encoder()

    def test_maximum_window_score_preserves_one_row_and_original_evidence(self):
        result = self.search.search(self.store, "A differently worded issue")
        self.assertEqual(result["total"], 3)
        self.assertEqual([p["passage_id"] for p in result["results"]], ["housing:a", "goods:c", "housing:b"])
        self.assertAlmostEqual(result["results"][0]["semantic_similarity"], 0.9)
        self.assertEqual(result["results"][0]["text"], "Exact original source for housing:a.")
        self.assertEqual(result["retrieval"]["score_kind"], "cosine_similarity")

    def test_filters_and_pagination_apply_before_result_slice(self):
        result = self.search.search(self.store, "issue", category="housing", limit=1, offset=1)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["results"][0]["passage_id"], "housing:b")
        dated = self.search.search(self.store, "issue", date_from="2021-01-01")
        self.assertEqual([p["passage_id"] for p in dated["results"]], ["goods:c"])
        statutes = self.search.search(self.store, "issue", category="statute")
        self.assertEqual([p["passage_id"] for p in statutes["results"]], ["statute:d"])
        self.assertEqual(self.search.search(self.store, "issue", limit=5000)["total"], 3)

    def test_changed_source_corpus_is_rejected(self):
        (self.root / "data/processed/corpus/passages.jsonl").write_text("changed")
        with self.assertRaisesRegex(SemanticUnavailable, "stale"):
            self.search.search(self.store, "issue")

    def test_different_database_corpus_is_rejected_even_with_cached_vectors(self):
        self.store.put_metadata("corpus_fingerprint", "another corpus")
        with self.assertRaisesRegex(SemanticUnavailable, "different corpora"):
            self.search.search(self.store, "issue")

    def test_changed_vector_bytes_are_rejected(self):
        path = self.folder / "vectors.npy"
        path.write_bytes(path.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(SemanticUnavailable, "checksum"):
            self.search.search(self.store, "issue")

    def test_tokenizer_and_updated_source_manifest_cannot_reuse_old_vectors(self):
        # The encoder is already cached. A newly checksummed tokenizer still
        # cannot be paired with source vectors made with the previous tokenizer.
        path = self.model_folder / "tokenizer.json"
        path.write_text("different tokenization")
        for record in self.source_manifest["files"]:
            if record["local_path"] == "tokenizer.json":
                record["sha256"] = digest(path)
        (self.model_folder / "source_manifest.json").write_text(json.dumps(self.source_manifest))
        with self.assertRaisesRegex(SemanticUnavailable, "stale for the local model/tokenizer"):
            self.search.search(self.store, "issue")

    def test_auxiliary_source_changes_and_encoding_setting_changes_are_rejected(self):
        auxiliary = self.model_folder / "tokenizer_config.json"
        auxiliary.write_text("altered configuration")
        with self.assertRaisesRegex(SemanticUnavailable, "source file checksum"):
            self.search.search(self.store, "issue")
        auxiliary.write_text("fixture")
        self.manifest["maximum_tokens"] = 512
        self.write_manifest()
        with self.assertRaisesRegex(SemanticUnavailable, "encoding settings differ"):
            self.search.search(self.store, "issue")

    def test_invalid_inputs_are_explicit_instead_of_silent_truncation(self):
        for query in (" ", "x" * 2001):
            with self.assertRaises(ValueError):
                self.search.search(self.store, query)
        with self.assertRaises(ValueError):
            self.search.search(self.store, "issue", limit=0)
        with self.assertRaises(ValueError):
            self.search.search(self.store, "issue", limit=5001)
        (self.folder / "index_manifest.json").write_text("{broken")
        with self.assertRaisesRegex(SemanticUnavailable, "artifacts are invalid"):
            self.search.search(self.store, "issue")

    def test_missing_preparation_has_actionable_status(self):
        missing = SemanticSearch(self.root / "missing")
        info = missing.info()
        self.assertFalse(info["available"])
        self.assertIn("prepare_semantic.py", info["reason"])


if __name__ == "__main__":
    unittest.main()
