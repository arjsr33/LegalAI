#!/usr/bin/env python3
"""Prepare BUILD and train a CPU rhetorical-role baseline; test only on request."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/build"
PROCESSED = ROOT / "data/processed/build"
MODEL = ROOT / "models/baseline/role_classifier.joblib"
REPORTS = ROOT / "reports/baseline"
LABELS = sorted("ANALYSIS ARG_PETITIONER ARG_RESPONDENT FAC ISSUE NONE PREAMBLE PRE_NOT_RELIED PRE_RELIED RATIO RLC RPC STA".split())
POLICY = (
    "Keep official raw splits unchanged. Within train, keep the first copy of "
    "identical judgment text with identical annotation values; quarantine all "
    "copies when annotation versions disagree. Use original annotation value.text "
    "consistently for classification; preserve offsets and flag slice mismatches. "
    "Never fit vocabulary, IDF, model parameters or model selection on test."
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def save_json(path, content, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def prepare():
    manifest = json.loads((RAW / "source_manifest.json").read_text(encoding="utf-8"))
    documents, hashes, text_sets, normalized_sets = {}, {}, {}, {}
    for split, expected in (("train", 247), ("dev", 30), ("test", 50)):
        content = (RAW / f"{split}.json").read_bytes()
        hashes[split] = digest(content)
        if hashes[split] != manifest["splits"][split]["sha256"]:
            raise ValueError(f"{split}: raw SHA-256 differs from source_manifest.json")
        documents[split] = json.loads(content)
        if len(documents[split]) != expected:
            raise ValueError(f"{split}: expected {expected} official judgments")
        texts = [doc["data"]["text"] for doc in documents[split]]
        text_sets[split] = {digest(text.encode()) for text in texts}
        normalized_sets[split] = {digest(re.sub(r"\s+", " ", text).strip().encode()) for text in texts}
    overlap = {}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap[f"{left}_{right}"] = {
            "exact": len(text_sets[left] & text_sets[right]),
            "whitespace_normalized": len(normalized_sets[left] & normalized_sets[right]),
        }
        if any(overlap[f"{left}_{right}"].values()):
            raise ValueError(f"Judgment leakage between {left} and {right}; preparation stopped")
    groups = defaultdict(list)
    for index, doc in enumerate(documents["train"]):
        groups[digest(doc["data"]["text"].encode())].append(index)
    exclusions, excluded = [], set()
    for fingerprint, indices in groups.items():
        if len(indices) < 2:
            continue
        signatures = {
            json.dumps([item.get("value") for ann in documents["train"][index]["annotations"]
                        for item in ann.get("result", [])], sort_keys=True, ensure_ascii=False)
            for index in indices
        }
        identical = len(signatures) == 1
        removed = indices[1:] if identical else indices
        excluded.update(removed)
        exclusions.append({"judgment_sha256": fingerprint, "source_document_indices": indices,
                           "excluded_indices": removed, "kept_index": indices[0] if identical else None,
                           "reason": "identical_annotation_duplicate" if identical else "conflicting_annotation_versions"})
    report = {"prepared_at_utc": datetime.now(timezone.utc).isoformat(), "policy": POLICY,
              "source_revision": manifest["revision"], "source_sha256": hashes,
              "indexing": "Source document, annotation and span indices are zero-based.",
              "raw_judgments": {split: len(rows) for split, rows in documents.items()},
              "cross_split_judgment_overlap": overlap, "training_exclusions": exclusions,
              "annotation_text_issues": [], "splits": {}}
    prepared = {}
    for split, docs in documents.items():
        rows, kept_documents = [], 0
        for index, doc in enumerate(docs):
            keep = split != "train" or index not in excluded
            kept_documents += int(keep)
            source = doc["data"]["text"]
            source_hash = digest(source.encode())
            for ann_index, annotation in enumerate(doc["annotations"]):
                for span_index, item in enumerate(annotation.get("result", [])):
                    value = item.get("value", {})
                    if "labels" not in value:
                        continue
                    start, end, text, labels = value.get("start"), value.get("end"), value.get("text"), value["labels"]
                    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(source):
                        raise ValueError(f"{split} document {index}: invalid span offsets")
                    if not isinstance(text, str) or not text or len(labels) != 1 or labels[0] not in LABELS:
                        raise ValueError(f"{split} document {index}: invalid text or role label")
                    matches = source[start:end] == text
                    row = {"id": f"{split}:{index}:{ann_index}:{span_index}", "text": text, "label": labels[0],
                           "source_split": split, "source_document_index": index,
                           "source_document_id": doc.get("id"), "source_document_sha256": source_hash,
                           "annotation_index": ann_index, "annotation_id": annotation.get("id"),
                           "span_index": span_index, "span_id": item.get("id"),
                           "start": start, "end": end, "offset_text_matches": matches}
                    if not matches:
                        report["annotation_text_issues"].append({key: row[key] for key in (
                            "id", "source_split", "source_document_index", "annotation_index", "span_index", "label", "start", "end")}
                            | {"source_slice_characters": end - start, "annotation_characters": len(text),
                               "annotation_is_source_slice_prefix": source[start:end].startswith(text)})
                    if keep:
                        rows.append(row)
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        prepared[split] = content
        report["splits"][split] = {"judgments": kept_documents, "spans": len(rows),
                                   "label_counts": dict(sorted(Counter(row["label"] for row in rows).items())),
                                   "jsonl_sha256": digest(content)}
    if (report["splits"]["train"]["judgments"], report["splits"]["train"]["spans"]) != (242, 28010):
        raise ValueError("Unexpected cleaned training counts; inspect the dataset before training")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for split, content in prepared.items():
        (PROCESSED / f"{split}.jsonl").write_bytes(content)
        stats = report["splits"][split]
        print(f"Prepared {split}: {stats['judgments']} judgments, {stats['spans']} spans", flush=True)
    save_json(PROCESSED / "preparation_report.json", report)
    print(f"Recorded {len(report['annotation_text_issues'])} source annotation/text mismatch(es); raw data unchanged.", flush=True)
    return report


def load_rows(split):
    return [json.loads(line) for line in (PROCESSED / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def dependencies():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    try:
        import joblib
        import numpy as np
        import sklearn
    except ImportError as error:
        raise RuntimeError("Training dependencies are missing. Activate the project venv, then run: "
                           "python -m pip install -r requirements-ml.txt") from error
    return joblib, np, sklearn


def metrics(actual, predicted):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    return {"accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0),
            "weighted_f1": f1_score(actual, predicted, labels=LABELS, average="weighted", zero_division=0),
            "classification_report": classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0),
            "confusion_matrix_labels": LABELS, "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist()}


def train(preparation, compare_logistic):
    joblib, np, _ = dependencies()
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    train_rows, dev_rows = load_rows("train"), load_rows("dev")
    train_labels, dev_labels = [r["label"] for r in train_rows], [r["label"] for r in dev_rows]
    vectorizer = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    print("Fitting TF-IDF on training spans only...", flush=True)
    feature_start = time.perf_counter()
    train_features = vectorizer.fit_transform([r["text"] for r in train_rows])
    dev_features = vectorizer.transform([r["text"] for r in dev_rows])
    feature_seconds = time.perf_counter() - feature_start
    majority = DummyClassifier(strategy="most_frequent").fit(train_features, train_labels)
    results = {"majority_baseline": metrics(dev_labels, majority.predict(dev_features))}
    candidates = [(f"linear_svc_{name}", LinearSVC(class_weight=weight, random_state=42, max_iter=5000))
                  for name, weight in (("ordinary", None), ("balanced", "balanced"))]
    if compare_logistic:
        candidates += [(f"logistic_{name}", LogisticRegression(solver="lbfgs", max_iter=500, class_weight=weight))
                       for name, weight in (("ordinary", None), ("balanced", "balanced"))]
    best_name, best_model, best_score = None, None, -1
    for name, estimator in candidates:
        print(f"Training {name}...", flush=True)
        fit_start = time.perf_counter()
        estimator.fit(train_features, train_labels)
        fit_seconds = time.perf_counter() - fit_start
        result = metrics(dev_labels, estimator.predict(dev_features))
        result["fit_seconds"] = fit_seconds
        result["parameters"] = estimator.get_params()
        results[name] = result
        print(f"  dev macro-F1={result['macro_f1']:.4f}; accuracy={result['accuracy']:.4f}", flush=True)
        if result["macro_f1"] > best_score:
            best_name, best_model, best_score = name, estimator, result["macro_f1"]
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(Pipeline([("tfidf", vectorizer), ("classifier", best_model)]), MODEL)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "selection_metric": "dev macro-F1",
              "selected_model": best_name, "model_sha256": digest(MODEL.read_bytes()),
              "package_versions": {name: importlib.metadata.version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")},
              "preparation": preparation, "vectorizer": {"max_features": 40000, "ngram_range": [1, 2],
              "min_df": 2, "sublinear_tf": True, "dtype": "float32", "vocabulary_size": len(vectorizer.vocabulary_)},
              "feature_extraction_seconds": feature_seconds,
              "candidates": results, "test_evaluated": False}
    save_json(REPORTS / "validation_results.json", report)
    print(f"Saved {best_name}: {MODEL}\nTest has not been evaluated.", flush=True)


def evaluate_test(preparation):
    joblib, _, _ = dependencies()
    validation = json.loads((REPORTS / "validation_results.json").read_text(encoding="utf-8"))
    if validation["model_sha256"] != digest(MODEL.read_bytes()) or validation["preparation"]["source_sha256"] != preparation["source_sha256"]:
        raise ValueError("Model or source data changed since validation; test evaluation refused")
    if validation["preparation"]["splits"] != preparation["splits"]:
        raise ValueError("Prepared data changed since model selection; test evaluation refused")
    rows = load_rows("test")
    model = joblib.load(MODEL)
    print("Evaluating the selected model on the held-out test split...", flush=True)
    report = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "selected_model": validation["selected_model"],
              "model_sha256": validation["model_sha256"], "source_sha256": preparation["source_sha256"],
              "judgments": preparation["splits"]["test"]["judgments"], "spans": len(rows),
              "metrics": metrics([r["label"] for r in rows], model.predict([r["text"] for r in rows]))}
    save_json(REPORTS / "test_results.json", report, exclusive=True)
    print(f"Test macro-F1={report['metrics']['macro_f1']:.4f}; saved {REPORTS / 'test_results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Validate and prepare data without ML dependencies")
    mode.add_argument("--evaluate-test", action="store_true", help="Evaluate the saved selected model once; do not train")
    parser.add_argument("--compare-logistic", action="store_true", help="Also compare ordinary/balanced Logistic Regression on dev")
    args = parser.parse_args()
    try:
        if (REPORTS / "test_results.json").exists() and not args.prepare_only:
            raise ValueError(f"A held-out test report already exists. Read {REPORTS / 'test_results.json'}; it will not be overwritten.")
        preparation = prepare()
        if not args.prepare_only:
            evaluate_test(preparation) if args.evaluate_test else train(preparation, args.compare_logistic)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
