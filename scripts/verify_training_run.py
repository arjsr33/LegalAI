#!/usr/bin/env python3
"""Verify frozen artifacts and real saved-model inference without training."""

import json
import resource
import statistics
import time

from train_iterations import (MODELS, PLAN, PREPARED, REPORTS, ROOT, inputs,
                              joblib, metrics, read, save, sha, verify_baseline)


def main():
    verify_baseline()
    selection = read(REPORTS / "selection.json")
    assert sha(PLAN.read_bytes()) == selection["plan_sha256"], "Experiment plan changed"
    for relative, expected in selection["code_sha256"].items():
        assert sha((ROOT / relative).read_bytes()) == expected, f"Frozen code changed: {relative}"
    preparation = read(PREPARED / "preparation_report.json")
    assert preparation["source_sha256"] == selection["source_sha256"], "Source manifest changed"
    for split, expected in selection["source_sha256"].items():
        assert sha((ROOT / f"data/raw/build/{split}.json").read_bytes()) == expected, f"Raw {split} changed"
    artifact = ROOT / selection["model_path"]
    assert sha(artifact.read_bytes()) == selection["model_sha256"], "Selected model changed"
    started = time.perf_counter()
    model = joblib.load(artifact)
    load_seconds = time.perf_counter() - started
    rows, records, labels = inputs("dev")
    predicted = model.predict_records(records)
    reproduced = metrics(labels, predicted)
    for key in ("macro_f1", "accuracy", "weighted_f1"):
        assert abs(reproduced[key] - selection["dev_metrics"][key]) < 1e-12, f"Saved model differs: {key}"
    mask = [index for index, row in enumerate(rows) if row["source_document_index"] == 0 and row["annotation_index"] == 0]
    representative = [records[index] for index in mask]
    raw = read(ROOT / "data/raw/build/dev.json")[0]["data"]["text"]
    spans = [{key: rows[index][key] for key in ("id", "text", "start", "end")} for index in mask]
    result = model.predict_spans(raw, spans)
    assert [item["predicted_role"] for item in result] == list(predicted[mask]), "Unlabelled span API differs"
    durations = []
    for _ in range(5):
        started = time.perf_counter()
        model.predict_spans(raw, spans)
        durations.append(time.perf_counter() - started)
    exploratory = read(REPORTS / "exploratory_test_results.json")
    assert exploratory["model_sha256"] == selection["model_sha256"]
    assert exploratory["selection_sha256"] == sha((REPORTS / "selection.json").read_bytes())
    events = [json.loads(line) for line in (ROOT / "experiments/role_v2/events.jsonl").read_text().splitlines()]
    fits = sum(event["action"] in ("candidate_fit", "cv_fit") for event in events)
    assert fits == 19, f"Unexpected number of completed fits: {fits}"
    cv = read(REPORTS / "grouped_cv.json")
    assert len(cv["folds"]) == 3
    fold_warnings = [warning for fold in cv["folds"] for item in fold["models"].values() for warning in item["warnings"]]
    assert not fold_warnings, f"Grouped-fold fitting warnings: {fold_warnings}"
    checks = {
        "status": "passed", "trained_new_models": False, "test_predictions_recomputed": False,
        "baseline_originals_and_snapshots_preserved": True,
        "frozen_code_plan_raw_data_and_model_hashes_verified": True,
        "saved_model_reproduces_selected_dev_scores": True,
        "unlabelled_document_span_api_matches_record_api": True,
        "completed_classifier_fits": fits, "grouped_cv_folds": len(cv["folds"]),
        "grouped_cv_convergence_warnings": fold_warnings,
        "model_load_seconds": load_seconds, "representative_document_spans": len(spans),
        "warm_document_inference_seconds_median_of_five": statistics.median(durations),
        "warm_document_inference_seconds_all_five": durations,
        "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "latency_scope": "Provided spans and whole-document text on this laptop, after model load; excludes PDF parsing, segmentation, retrieval, web serving and network time.",
        "validation_metrics": reproduced,
    }
    save(REPORTS / "artifact_checks.json", checks)
    print("Frozen artifacts, reproduced development scores and saved-model inference checks passed")
    print(f"{fits} completed classifier fits; no test predictions recomputed")
    print(f"Warm {len(spans)}-passage document: median {statistics.median(durations):.4f}s")


if __name__ == "__main__":
    main()
