#!/usr/bin/env python3
"""Describe correlations among the frozen model's structural training features.

Uses only the unchanged prepared/raw training split and an already-fitted
31-column transformer. Never fits an estimator or reads development/test rows.
Existing reports are provenance-verified and preserved, never overwritten.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = "2"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def provenance():
    registry_path = ROOT / "models/current_model.json"
    registry = read(registry_path)
    selection_path = ROOT / registry["selection_report"]
    selection = read(selection_path)
    preparation_path = ROOT / "data/processed/build/preparation_report.json"
    preparation = read(preparation_path)
    raw_path = ROOT / "data/raw/build/train.json"
    rows_path = ROOT / "data/processed/build/train.jsonl"
    raw_sha, rows_sha = digest(raw_path), digest(rows_path)
    if raw_sha != preparation["source_sha256"]["train"] or raw_sha != selection["source_sha256"]["train"]:
        raise ValueError("Raw training data differs from frozen provenance")
    if rows_sha != preparation["splits"]["train"]["jsonl_sha256"]:
        raise ValueError("Prepared training rows differ from frozen provenance")
    artifact = ROOT / registry["model_path"]
    if digest(artifact) != registry["sha256"]:
        raise ValueError("The registered model checksum differs")
    for relative, expected in selection["code_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    return {
        "script_sha256": digest(Path(__file__).resolve()),
        "registry_sha256": digest(registry_path),
        "selection_report_sha256": digest(selection_path),
        "preparation_report_sha256": digest(preparation_path),
        "raw_training_sha256": raw_sha,
        "prepared_training_sha256": rows_sha,
        "model_path": registry["model_path"], "model_sha256": registry["sha256"],
        "frozen_code_sha256": selection["code_sha256"],
        "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")},
    }


def audit(output):
    started = time.perf_counter()
    expected = provenance()
    if output.exists():
        previous = read(output)
        if previous.get("provenance") != expected or previous.get("audit_version") != "structural_feature_audit_v1":
            raise ValueError("Existing audit provenance differs; preserve it and use a separately documented version")
        print(json.dumps({"status": "existing_report_provenance_verified", "report": str(output)}, indent=2))
        return

    import numpy as np
    from threadpoolctl import threadpool_limits
    from bharat_legal_ai.app import ModelManager
    from bharat_legal_ai.features import build_records

    rows = [json.loads(line) for line in (ROOT / "data/processed/build/train.jsonl").read_text().splitlines() if line]
    raw = read(ROOT / "data/raw/build/train.json")
    if len(rows) != 28010 or any(row["source_split"] != "train" for row in rows):
        raise ValueError("Expected the unchanged 28,010 training rows only")
    documents = {index: document["data"]["text"] for index, document in enumerate(raw)}
    records = build_records(rows, documents)
    model = ModelManager(ROOT).load()  # Hash verification also precedes joblib deserialization here.
    transformer = dict(model.features.transformer_list).get("structure")
    if transformer is None:
        raise ValueError("The selected model does not contain a structural channel")
    with threadpool_limits(limits=2):
        sparse_matrix = transformer.transform(records)
        names = [str(name) for name in transformer.named_steps["vectorize"].get_feature_names_out()]
        if sparse_matrix.shape != (28010, 31) or len(names) != 31:
            raise ValueError("The frozen structural feature dimensions changed")
        matrix = sparse_matrix.toarray().astype(np.float64, copy=False)
        if not np.isfinite(matrix).all():
            raise ValueError("Structural features contain non-finite values")
        summaries, valid = [], []
        for index, name in enumerate(names):
            column = matrix[:, index]
            values, counts = np.unique(column, return_counts=True)
            modal_index = int(np.argmax(counts))
            constant = len(values) == 1
            modal_fraction = float(counts[modal_index] / len(column))
            summaries.append({"name": name, "minimum": float(column.min()), "maximum": float(column.max()),
                              "mean": float(column.mean()), "sample_variance_ddof_1": float(column.var(ddof=1)),
                              "unique_values": len(values), "modal_value": float(values[modal_index]),
                              "modal_count": int(counts[modal_index]), "modal_fraction": modal_fraction,
                              "constant": constant, "near_constant": not constant and modal_fraction >= 0.99})
            if not constant:
                valid.append(index)
        correlations = np.corrcoef(matrix[:, valid], rowvar=False)
        if not np.isfinite(correlations).all():
            raise ValueError("Nonconstant Pearson correlation calculation failed")
        correlations = np.clip(correlations, -1.0, 1.0)
        full = [[None for _ in names] for _ in names]
        pairs = []
        for left, original_left in enumerate(valid):
            for right, original_right in enumerate(valid):
                value = float(correlations[left, right])
                full[original_left][original_right] = value
                if left < right and abs(value) >= 0.9:
                    pairs.append({"left": names[original_left], "right": names[original_right], "pearson_r": value})
        pairs.sort(key=lambda item: -abs(item["pearson_r"]))
        centered = matrix - matrix.mean(axis=0, keepdims=True)
        singular_values = np.linalg.svd(centered, compute_uv=False)
        tolerance = float(max(centered.shape) * np.finfo(np.float64).eps * singular_values[0])
        rank = int(np.count_nonzero(singular_values > tolerance))
        bucket_columns = [index for index, name in enumerate(names) if name.startswith("position_bucket=")]
        buckets_sum_to_one = bool(np.all(matrix[:, bucket_columns].sum(axis=1) == 1))
    result = {
        "audit_version": "structural_feature_audit_v1", "status": "completed_descriptive_training_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "provenance": expected,
        "protocol": {
            "data_split": "train", "dev_or_test_rows_read": False, "estimator_or_transformer_fitted": False,
            "feature_selection_or_pruning_performed": False, "prediction_or_outcome_labels_analysed": False,
            "structural_channel_scaling": "Already-fitted structure pipeline before its FeatureUnion weight of 0.5; uniform positive scaling does not change Pearson r",
            "constant_definition": "Exactly one distinct transformed value among all supplied training rows",
            "near_constant_definition": "Not constant; one exactly represented transformed value occurs in at least 99% of supplied training rows",
            "pearson_definition": "Descriptive Pearson product-moment correlations across training rows for nonconstant columns; constant-column entries are null",
            "high_correlation_threshold": "Absolute Pearson r >= 0.90, distinct unordered column pairs only; no significance claim",
            "rank_tolerance_formula": "max(matrix.shape) * float64_machine_epsilon * largest_centered_singular_value",
            "vif_or_ols_performed": False, "normality_or_heteroscedasticity_test_performed": False,
            "cpu_threads": 2,
        },
        "sample_count": len(rows), "contributing_judgments": len({row["source_document_index"] for row in rows}),
        "annotation_sequences": len({record["sequence_key"] for record in records}),
        "structural_matrix_shape": list(matrix.shape), "dense_matrix_dtype": str(matrix.dtype),
        "dense_matrix_bytes": matrix.nbytes,
        "full_tfidf_design_or_full_feature_correlation_matrix_materialized": False,
        "features": summaries, "pearson_feature_order": names, "pearson_matrix": full,
        "constant_features": [item["name"] for item in summaries if item["constant"]],
        "near_constant_features": [item["name"] for item in summaries if item["near_constant"]],
        "high_absolute_correlation_pairs": pairs,
        "centered_matrix_rank": {"rank": rank, "column_count": len(names), "tolerance": tolerance,
                                  "singular_values": [float(value) for value in singular_values]},
        "position_bucket_check": {"columns": len(bucket_columns), "every_row_sums_exactly_to_one": buckets_sum_to_one},
        "seconds": time.perf_counter() - started,
        "limitations": [
            "Describes only 31 structural columns, not the 80,000 text columns or all 80,031 combined features.",
            "Rows within a judgment are dependent; these are pooled descriptive correlations without p-values or confidence intervals.",
            "Correlations and modal-frequency flags do not prove causality, harmful redundancy or unstable classifier predictions.",
            "All position buckets sum to one by construction, explaining at least one centered linear dependency; this is not an SVM assumption failure.",
            "No feature was removed and the frozen classifier, experiments and original evaluations are unchanged.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents a second run from replacing a completed report.
    with output.open("x", encoding="utf-8") as destination:
        json.dump(result, destination, ensure_ascii=False, indent=2, allow_nan=False)
        destination.write("\n")
    print(json.dumps({"status": result["status"], "report": str(output), "samples": len(rows),
                      "features": len(names), "high_correlation_pairs": len(pairs),
                      "constants": result["constant_features"], "near_constants": result["near_constant_features"],
                      "centered_rank": rank, "seconds": result["seconds"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/feature_audit_v1/structural_correlations.json")
    arguments = parser.parse_args()
    audit(arguments.output.resolve())


if __name__ == "__main__":
    main()
