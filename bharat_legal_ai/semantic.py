"""Offline pretrained semantic retrieval, separate from frozen BM25 and role models.

The encoder is a generic sentence model, not a legal-answer model. Scores are
cosine similarities, not probabilities, legal confidence, or outcome estimates.
"""

import hashlib
import importlib.util
import json
import threading
from pathlib import Path

import numpy as np

from .database import PASSAGE_COLUMNS, PASSAGE_JOINS, ROOT, passage_json


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_SHA256 = "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"
MAX_TOKENS = 256
WINDOW_STRIDE = 192
DIMENSIONS = 384
CORPUS_FILES = ("documents.jsonl", "pages.jsonl", "passages.jsonl")
POOLING_METHOD = "attention-mask mean then L2 normalization"
MATCHING_METHOD = "maximum cosine across query and source windows per original passage"


class SemanticUnavailable(RuntimeError):
    """A missing, changed, or incompatible local semantic artifact."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corpus_fingerprint(folder):
    return hashlib.sha256("".join(digest(Path(folder) / name) for name in CORPUS_FILES).encode()).hexdigest()


def token_windows(ids, maximum=MAX_TOKENS, stride=WINDOW_STRIDE, cls_id=101, sep_id=102):
    """Cover every body token without truncation; two positions are special tokens."""
    capacity = maximum - 2
    if capacity < 1 or not 1 <= stride <= capacity:
        raise ValueError("Window stride must cover the token sequence without gaps")
    if not ids:
        return [[cls_id, sep_id]]
    windows = []
    for start in range(0, len(ids), stride):
        windows.append([cls_id, *ids[start:start + capacity], sep_id])
        if start + capacity >= len(ids):
            break
    return windows


def mean_pool_normalize(hidden, attention_mask):
    """Match the model card's attention-mask mean pooling and L2 normalization."""
    hidden = np.asarray(hidden, dtype=np.float32)
    mask = np.asarray(attention_mask, dtype=np.float32)[..., None]
    pooled = np.sum(hidden * mask, axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(pooled).all() or (norms <= 1e-12).any():
        raise SemanticUnavailable("Encoder produced invalid sentence vectors")
    return (pooled / norms).astype(np.float32)


class SemanticEncoder:
    """Local ONNX + tokenizer; no model hub/network calls during inference."""
    def __init__(self, folder, threads=2):
        folder = Path(folder)
        manifest_path = folder / "source_manifest.json"
        if not manifest_path.exists():
            raise SemanticUnavailable("Semantic model not prepared. Run .venv/bin/python scripts/prepare_semantic.py")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("revision") != MODEL_REVISION or manifest.get("model_id") != MODEL_ID:
            raise SemanticUnavailable("Semantic model revision differs from the pinned configuration")
        for record in manifest["files"]:
            path = folder / record["local_path"]
            if not path.is_file() or digest(path) != record["sha256"]:
                raise SemanticUnavailable(f"Semantic model file changed or missing: {record['local_path']}")
        model = folder / "model_quint8_avx2.onnx"
        if digest(model) != MODEL_SHA256:
            raise SemanticUnavailable("The pinned semantic ONNX checksum does not match")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:
            raise SemanticUnavailable("Install requirements-semantic.txt in the project .venv") from error
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # The source tokenizer may contain defaults; windows below own all limits.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.cls_id = self.tokenizer.token_to_id("[CLS]")
        self.sep_id = self.tokenizer.token_to_id("[SEP]")
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {value.name for value in self.session.get_inputs()}
        self.lock = threading.Lock()

    def windows(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return token_windows(ids, cls_id=self.cls_id, sep_id=self.sep_id)

    def encode_windows(self, windows, batch_size=16):
        vectors = []
        # Serializing inference bounds concurrent requests on the small laptop.
        with self.lock:
            for position in range(0, len(windows), batch_size):
                batch = windows[position:position + batch_size]
                length = max(map(len, batch))
                ids = np.full((len(batch), length), self.pad_id, dtype=np.int64)
                mask = np.zeros(ids.shape, dtype=np.int64)
                for row, window in enumerate(batch):
                    ids[row, :len(window)] = window
                    mask[row, :len(window)] = 1
                inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
                output = self.session.run(None, {name: inputs[name] for name in self.input_names})[0]
                vectors.append(mean_pool_normalize(output, mask))
        return np.concatenate(vectors) if vectors else np.empty((0, DIMENSIONS), dtype=np.float32)

    def encode(self, text):
        return self.encode_windows(self.windows(text))


class SemanticSearch:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.model_folder = self.root / "models/semantic"
        self.index_folder = self.root / "data/processed/semantic"
        self._encoder = None
        self._vectors = None
        self._manifest = None
        self._signature = None
        self._lock = threading.RLock()

    def _load(self, store=None):
        files = [self.index_folder / name for name in ("index_manifest.json", "vectors.npy", "windows.json")]
        files += [self.root / "data/processed/corpus" / name for name in CORPUS_FILES]
        source_path = self.model_folder / "source_manifest.json"
        files.append(source_path)
        try:
            source_manifest = json.loads(source_path.read_text())
            if source_manifest.get("model_id") != MODEL_ID or source_manifest.get("revision") != MODEL_REVISION:
                raise SemanticUnavailable("Semantic source manifest differs from the pinned model revision")
            source_files = {}
            for record in source_manifest["files"]:
                path = (self.model_folder / record["local_path"]).resolve()
                if not path.is_relative_to(self.model_folder.resolve()):
                    raise SemanticUnavailable("Semantic source manifest has a path outside the model directory")
                source_files[record["local_path"]] = (path, record["sha256"])
                files.append(path)
            if not {"model_quint8_avx2.onnx", "tokenizer.json"}.issubset(source_files):
                raise SemanticUnavailable("Semantic source manifest omits an inference file")
            signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files)
        except FileNotFoundError as error:
            raise SemanticUnavailable("Semantic search is not prepared. Run .venv/bin/python scripts/prepare_semantic.py") from error
        with self._lock:
            if signature != self._signature:
                manifest = json.loads(files[0].read_text())
                if manifest.get("model_id") != MODEL_ID or manifest.get("model_revision") != MODEL_REVISION or manifest.get("model_sha256") != MODEL_SHA256:
                    raise SemanticUnavailable("Semantic index model differs from the pinned model; rebuild it")
                if manifest.get("model_source_manifest_sha256") != digest(source_path):
                    raise SemanticUnavailable("Semantic index is stale for the local model/tokenizer manifest; rebuild it")
                expected_settings = {"dimensions": DIMENSIONS, "maximum_tokens": MAX_TOKENS,
                                     "window_stride": WINDOW_STRIDE, "window_special_tokens": 2,
                                     "pooling": POOLING_METHOD, "matching": MATCHING_METHOD}
                if any(manifest.get(key) != value for key, value in expected_settings.items()):
                    raise SemanticUnavailable("Semantic index encoding settings differ from the current runtime; rebuild it")
                for path, checksum in source_files.values():
                    if digest(path) != checksum:
                        raise SemanticUnavailable(f"Semantic source file checksum mismatch: {path.name}; restore the pinned model")
                if digest(source_files["model_quint8_avx2.onnx"][0]) != MODEL_SHA256:
                    raise SemanticUnavailable("The pinned semantic ONNX checksum does not match")
                if manifest.get("corpus_fingerprint") != corpus_fingerprint(self.root / "data/processed/corpus"):
                    raise SemanticUnavailable("Semantic index is stale for the source corpus; rebuild it")
                for record in manifest["artifacts"]:
                    path = self.index_folder / record["path"]
                    if digest(path) != record["sha256"]:
                        raise SemanticUnavailable("Semantic index checksum mismatch; rebuild it")
                vectors = np.load(files[1], allow_pickle=False)
                identifiers = json.loads(files[2].read_text())
                if vectors.shape != (len(identifiers), DIMENSIONS) or not np.isfinite(vectors).all():
                    raise SemanticUnavailable("Semantic index vector shape or values are invalid")
                if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                    raise SemanticUnavailable("Semantic index vectors are not normalized")
                self._manifest, self._vectors, self._identifiers = manifest, vectors, identifiers
                self._signature = signature
                self._encoder = None
            if store and store.metadata("corpus_fingerprint") != self._manifest["corpus_fingerprint"]:
                raise SemanticUnavailable("Evidence database and semantic index use different corpora; rebuild both")

    def info(self):
        try:
            self._load()
            if not all(importlib.util.find_spec(name) for name in ("onnxruntime", "tokenizers")):
                raise SemanticUnavailable("Install requirements-semantic.txt in the project .venv")
            return {"available": True, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                    "model_sha256": MODEL_SHA256, "method": "semantic cosine, maximum source/query window",
                    "dimensions": DIMENSIONS, "maximum_tokens": MAX_TOKENS, "window_stride": WINDOW_STRIDE,
                    "corpus_fingerprint": self._manifest["corpus_fingerprint"],
                    "passages": self._manifest["passages"], "windows": self._manifest["windows"],
                    "fine_tuned_on_this_corpus": False,
                    "scope": "Pretrained generic English encoder; not fine-tuned on this legal corpus. Similarity is not legal confidence."}
        except (SemanticUnavailable, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            return {"available": False, "reason": str(error), "model_id": MODEL_ID}

    def search(self, store, query, category=None, date_from=None, date_to=None, limit=20, offset=0, *, document_ids=()):
        if not query.strip():
            raise ValueError("Describe a scenario before using semantic search")
        if len(query) > 2000:
            raise ValueError("Keep the scenario within 2,000 characters")
        # The loopback gateway may request the whole bounded corpus before
        # applying MongoDB role reviews, then slice to its public page limit.
        if not 1 <= limit <= 5000 or offset < 0:
            raise ValueError("Invalid semantic pagination")
        try:
            self._load(store)
        except SemanticUnavailable:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise SemanticUnavailable(f"Semantic artifacts are invalid; rerun scripts/prepare_semantic.py: {error}") from error
        with self._lock:
            if self._encoder is None:
                try:
                    self._encoder = SemanticEncoder(self.model_folder)
                except SemanticUnavailable:
                    raise
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    raise SemanticUnavailable(f"Local semantic model is invalid; rerun scripts/prepare_semantic.py: {error}") from error
            encoder = self._encoder
        query_vectors = encoder.encode(query)
        similarities = np.max(self._vectors @ query_vectors.T, axis=1)
        # Multiple windows of a source passage never occupy multiple result rows.
        best = {}
        for identifier, score in zip(self._identifiers, similarities):
            best[identifier] = max(best.get(identifier, -1.0), float(score))
        conditions, parameters = ["p.region=?"], ["statute" if category == "statute" else "judgment"]
        for condition, value in (("d.category=?", category), ("d.date>=?", date_from), ("d.date<=?", date_to)):
            if value:
                conditions.append(condition)
                parameters.append(value)
        if document_ids:
            conditions.append("d.id IN (" + ",".join("?" for _ in document_ids) + ")")
            parameters.extend(document_ids)
        with store.connection() as connection:
            rows = connection.execute(f"SELECT {PASSAGE_COLUMNS} {PASSAGE_JOINS} WHERE " + " AND ".join(conditions), parameters).fetchall()
        matches = [(best[row["id"]], row["id"], row) for row in rows if row["id"] in best]
        matches.sort(key=lambda value: (-value[0], value[1]))
        results = []
        for score, identifier, row in matches[offset:offset + limit]:
            result = passage_json(row)
            result.update(score=score, semantic_similarity=score)
            results.append(result)
        return {"query": query, "total": len(matches), "results": results,
                "retrieval": {"mode": "semantic", "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                              "score_kind": "cosine_similarity", "maximum_tokens": MAX_TOKENS,
                              "fine_tuned_on_this_corpus": False,
                              "query_windows": len(query_vectors), "passage_window_aggregation": "maximum",
                              "corpus_fingerprint": self._manifest["corpus_fingerprint"],
                              "note": "Candidate source evidence; similarity is not a probability or legal conclusion."}}
