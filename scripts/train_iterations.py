#!/usr/bin/env python3
"""Bounded, resumable CPU experiments. Selection uses dev; old test is exploratory.

Stages: screen -> refine -> decode -> cv -> freeze -> exploratory-test.
The predeclared plan is experiments/role_v2_plan.json. Never overwrites v1.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import resource
import shutil
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = os.environ.get("BHARAT_ML_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from bharat_legal_ai.features import PROFILE_NAMES, build_records, feature_spec, make_features
from bharat_legal_ai.model import RoleClassifier
from bharat_legal_ai.sequence import decode_sequences, fit_transition_model
from train_baseline import LABELS, metrics

REPORTS = ROOT / "reports/role_v2"
MODELS = ROOT / "models/role_v2"
CACHE = ROOT / "data/processed/role_v2"
PREPARED = ROOT / "data/processed/build"
PLAN = ROOT / "experiments/role_v2_plan.json"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def event(action, **values):
    path = ROOT / "experiments/role_v2/events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at_utc": datetime.now(timezone.utc).isoformat(),
                                 "action": action, **values}) + "\n")


def verify_baseline():
    snapshot = ROOT / "experiments/baseline_v1"
    for original, record in read(snapshot / "snapshot_manifest.json").items():
        if original.startswith(("models/baseline/", "reports/baseline/")) and sha((ROOT / original).read_bytes()) != record["sha256"]:
            raise ValueError(f"Frozen baseline original changed: {original}")
        if sha((ROOT / record["snapshot"]).read_bytes()) != record["sha256"]:
            raise ValueError(f"Baseline snapshot changed: {record['snapshot']}")
    original_preparation = read(snapshot / "data/processed/build/preparation_report.json")
    current_preparation = read(PREPARED / "preparation_report.json")
    for key in ("source_sha256", "splits"):
        if original_preparation[key] != current_preparation[key]:
            raise ValueError("The v2 experiment requires the frozen v1 raw and prepared dataset")
    for line in (snapshot / "requirements-ml.txt").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            package, version = line.split("==")
            if importlib.metadata.version(package) != version:
                raise ValueError(f"Training environment changed: {package}")


def inputs(split):
    preparation = read(PREPARED / "preparation_report.json")
    content = (PREPARED / f"{split}.jsonl").read_bytes()
    if sha(content) != preparation["splits"][split]["jsonl_sha256"]:
        raise ValueError(f"Prepared {split} changed")
    raw_content = (ROOT / f"data/raw/build/{split}.json").read_bytes()
    if sha(raw_content) != preparation["source_sha256"][split]:
        raise ValueError(f"Raw {split} changed")
    rows = [json.loads(line) for line in content.splitlines()]
    doc_texts = {index: doc["data"]["text"] for index, doc in enumerate(json.loads(raw_content))}
    records = build_records(rows, doc_texts)
    labels = np.array([row["label"] for row in rows])
    if any("label" in record or "labels" in record for record in records):
        raise ValueError("Gold label entered inference records")
    return rows, records, labels


def fingerprint(profile):
    preparation = read(PREPARED / "preparation_report.json")
    return sha(json.dumps({
        "profile": feature_spec(profile),
        "inputs": {split: preparation["splits"][split]["jsonl_sha256"] for split in ("train", "dev")},
        "features_code": sha((ROOT / "bharat_legal_ai/features.py").read_bytes()),
    }, sort_keys=True).encode())


def features(profile, train_records, dev_records):
    folder = CACHE / "features" / profile
    metadata = folder / "metadata.json"
    expected = fingerprint(profile)
    if metadata.exists():
        if read(metadata)["fingerprint"] != expected:
            raise ValueError(f"Stale feature cache: {folder}; use a new experiment version")
        return (joblib.load(folder / "transformer.joblib"), sparse.load_npz(folder / "train.npz"),
                sparse.load_npz(folder / "dev.npz"))
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Fitting training-only feature channels: {profile}", flush=True)
    start = time.perf_counter()
    transformer = make_features(profile)
    train_matrix = transformer.fit_transform(train_records).tocsr()
    dev_matrix = transformer.transform(dev_records).tocsr()
    if not np.isfinite(train_matrix.data).all() or not np.isfinite(dev_matrix.data).all():
        raise ValueError("Non-finite feature values")
    sparse.save_npz(folder / "train.npz", train_matrix)
    sparse.save_npz(folder / "dev.npz", dev_matrix)
    joblib.dump(transformer, folder / "transformer.joblib")
    save(metadata, {"fingerprint": expected, "specification": feature_spec(profile),
                    "seconds": time.perf_counter() - start,
                    "train_shape": list(train_matrix.shape), "train_nonzero": train_matrix.nnz,
                    "dev_shape": list(dev_matrix.shape)})
    return transformer, train_matrix, dev_matrix


def make_estimator(kind, c, weight):
    if kind == "svc":
        return LinearSVC(C=c, class_weight=weight, random_state=42, max_iter=5000)
    return LogisticRegression(C=c, class_weight=weight, solver="lbfgs", max_iter=500)


def candidate_id(profile, kind="svc", c=1.0, weight=None):
    return f"{kind}__{profile}__c{c:g}__{weight or 'ordinary'}"


def fit_candidate(profile, kind="svc", c=1.0, weight=None):
    identifier = candidate_id(profile, kind, c, weight)
    output = REPORTS / "candidates" / f"{identifier}.json"
    artifact = MODELS / "candidates" / f"{identifier}.joblib"
    if output.exists():
        result = read(output)
        if result["feature_fingerprint"] != fingerprint(profile) or sha(artifact.read_bytes()) != result["model_sha256"]:
            raise ValueError(f"Saved candidate changed: {identifier}")
        print(f"Reusing {identifier}: dev macro-F1={result['metrics']['macro_f1']:.4f}", flush=True)
        return result
    _, train_records, train_y = inputs("train")
    _, dev_records, dev_y = inputs("dev")
    transformer, train_matrix, dev_matrix = features(profile, train_records, dev_records)
    estimator = make_estimator(kind, c, weight)
    print(f"Training {identifier}", flush=True)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(train_matrix, train_y)
    fit_seconds = time.perf_counter() - started
    if list(estimator.classes_) != LABELS:
        raise ValueError("Unexpected classifier class ordering")
    scores = estimator.decision_function(dev_matrix)
    transitions = fit_transition_model(train_records, train_y, LABELS)
    config = {"profile": profile, "kind": kind, "C": c, "class_weight": weight}
    model = RoleClassifier(transformer, estimator, transitions, config)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact)
    cache = CACHE / "candidates"
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / f"{identifier}_dev_scores.npy", scores)
    result = {"id": identifier, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "configuration": config, "feature_fingerprint": fingerprint(profile),
              "metrics": metrics(dev_y, estimator.predict(dev_matrix)),
              "fit_seconds": fit_seconds, "model_bytes": artifact.stat().st_size,
              "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "model_path": str(artifact.relative_to(ROOT)), "model_sha256": sha(artifact.read_bytes()),
              "warnings": [str(warning.message) for warning in caught],
              "converged": not any(issubclass(warning.category, ConvergenceWarning) for warning in caught),
              "training_rows": len(train_y), "validation_rows": len(dev_y),
              "test_used": False}
    save(output, result)
    event("candidate_fit", candidate=identifier, dev_macro_f1=result["metrics"]["macro_f1"], fit_seconds=fit_seconds)
    print(f"  dev macro-F1={result['metrics']['macro_f1']:.4f}, accuracy={result['metrics']['accuracy']:.4f}; {fit_seconds:.1f}s", flush=True)
    del model, transformer, estimator, train_matrix, dev_matrix
    gc.collect()
    return result


def candidate_results():
    return sorted((read(path) for path in (REPORTS / "candidates").glob("*.json")),
                  key=lambda item: (-item["metrics"]["macro_f1"], item["model_bytes"]))


def screen():
    for profile in PROFILE_NAMES:
        result = fit_candidate(profile)
        if profile == "words" and abs(result["metrics"]["macro_f1"] - read(PLAN)["baseline_dev_macro_f1"]) > 1e-6:
            raise ValueError("Baseline reproduction differs; inspect before further experiments")
    event("screen_complete")


def refine():
    profiles = []
    for result in candidate_results():
        profile = result["configuration"]["profile"]
        if result["converged"] and profile not in profiles:
            profiles.append(profile)
        if len(profiles) == 2:
            break
    if len(profiles) < 2:
        raise ValueError("Run screening first")
    plan_path = REPORTS / "refinement_plan.json"
    if plan_path.exists():
        profiles = read(plan_path)["profiles"]
    else:
        save(plan_path, {"profiles": profiles, "selection_basis": "Two strongest screening feature families by dev macro-F1"})
    for profile in profiles:
        fit_candidate(profile, weight="balanced")
        for c in (0.25, 4.0):
            fit_candidate(profile, c=c)
    fit_candidate(profiles[0], kind="logistic")
    event("refinement_complete")


def decode():
    path = REPORTS / "decoder_selection.json"
    if path.exists():
        print("Decoder selection already frozen", flush=True)
        return read(path)
    candidates = [result for result in candidate_results() if result["converged"]]
    best = candidates[0]
    model = joblib.load(ROOT / best["model_path"])
    _, dev_records, dev_y = inputs("dev")
    scores = np.load(CACHE / "candidates" / f"{best['id']}_dev_scores.npy")
    comparisons = []
    for weight, temperature in [(0.0, 1.0)] + [(weight, temperature) for weight in (0.15, 0.35, 0.6) for temperature in (0.5, 1.0, 2.0)]:
        predicted = decode_sequences(scores, dev_records, model.transitions,
                                     transition_weight=weight, temperature=temperature)
        comparisons.append({"transition_weight": weight, "temperature": temperature,
                            "metrics": metrics(dev_y, predicted)})
    chosen = max(comparisons, key=lambda item: item["metrics"]["macro_f1"])
    result = {"candidate": best["id"], "configuration": best["configuration"],
              "selection_data": "development only", "comparisons": comparisons,
              "selected": chosen, "test_used": False}
    save(path, result)
    print(f"Selected {best['id']}, transition weight={chosen['transition_weight']}, temperature={chosen['temperature']}; dev macro-F1={chosen['metrics']['macro_f1']:.4f}", flush=True)
    event("decoder_selection_frozen", candidate=best["id"], transition_weight=chosen["transition_weight"], temperature=chosen["temperature"])
    return result


def cross_validate():
    output = REPORTS / "grouped_cv.json"
    if output.exists():
        print("Grouped CV already recorded", flush=True)
        return read(output)
    selection = read(REPORTS / "decoder_selection.json")
    _, records, labels = inputs("train")
    groups = np.array([record["document_key"] for record in records])
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    configurations = {
        "baseline": {"profile": "words", "kind": "svc", "C": 1.0, "class_weight": None},
        "selected": selection["configuration"],
    }
    predictions = {name: np.empty(len(labels), dtype=object) for name in configurations}
    coverage = np.zeros(len(labels), dtype=np.int32)
    folds = []
    for fold, (train_index, validation_index) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        if set(groups[train_index]) & set(groups[validation_index]):
            raise ValueError("Cross-validation judgment leakage")
        coverage[validation_index] += 1
        fold_train = [records[index] for index in train_index]
        fold_validation = [records[index] for index in validation_index]
        fold_result = {"fold": fold, "train_judgments": len(set(groups[train_index])),
                       "validation_judgments": len(set(groups[validation_index])), "models": {}}
        for name, config in configurations.items():
            fold_output = REPORTS / "cv_folds" / f"fold_{fold}_{name}.json"
            prediction_path = CACHE / "cv_folds" / f"fold_{fold}_{name}.npy"
            fold_fingerprint = sha(json.dumps({
                "fold": fold, "configuration": config,
                "feature_fingerprint": fingerprint(config["profile"]),
                "sequence_code_sha256": sha((ROOT / "bharat_legal_ai/sequence.py").read_bytes()),
                "decoder": selection["selected"] if name == "selected" else {"transition_weight": 0.0, "temperature": 1.0},
                "train_indices_sha256": sha(train_index.tobytes()),
                "validation_indices_sha256": sha(validation_index.tobytes()),
            }, sort_keys=True).encode())
            if fold_output.exists():
                saved = read(fold_output)
                if saved["fingerprint"] != fold_fingerprint or sha(prediction_path.read_bytes()) != saved["predictions_sha256"]:
                    raise ValueError("Saved CV fold changed")
                predictions[name][validation_index] = np.load(prediction_path, allow_pickle=False)
                fold_result["models"][name] = saved["result"]
                print(f"Reusing completed CV fold {fold + 1}: {name}", flush=True)
                continue
            print(f"Grouped CV fold {fold + 1}/3: {name}", flush=True)
            started = time.perf_counter()
            transformer = make_features(config["profile"])
            matrix = transformer.fit_transform(fold_train)
            validation_matrix = transformer.transform(fold_validation)
            estimator = make_estimator(config["kind"], config["C"], config["class_weight"])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                estimator.fit(matrix, labels[train_index])
            transitions = fit_transition_model(fold_train, labels[train_index], LABELS)
            settings = selection["selected"] if name == "selected" else {"transition_weight": 0.0, "temperature": 1.0}
            predicted = decode_sequences(estimator.decision_function(validation_matrix), fold_validation, transitions,
                                         transition_weight=settings["transition_weight"], temperature=settings["temperature"])
            predictions[name][validation_index] = predicted
            fold_result["models"][name] = {"metrics": metrics(labels[validation_index], predicted),
                                            "seconds": time.perf_counter() - started,
                                            "warnings": [str(warning.message) for warning in caught]}
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(prediction_path, np.asarray(predicted, dtype=str), allow_pickle=False)
            save(fold_output, {"fingerprint": fold_fingerprint, "predictions_sha256": sha(prediction_path.read_bytes()),
                               "result": fold_result["models"][name]})
            event("cv_fit", fold=fold, model=name, macro_f1=fold_result["models"][name]["metrics"]["macro_f1"])
            del matrix, validation_matrix, transformer, estimator
            gc.collect()
        folds.append(fold_result)
        save(REPORTS / "grouped_cv_progress.json", {"folds": folds})
    if not np.all(coverage == 1):
        raise ValueError("Each training row must receive exactly one out-of-fold prediction")
    result = {"protocol": "Fixed 3-fold StratifiedGroupKFold on cleaned training judgments; settings selected on official dev, no CV retuning",
              "interpretation": "Internal robustness check; not an independent fresh final test",
              "random_state": 42, "selection": selection["candidate"], "folds": folds,
              "out_of_fold": {name: metrics(labels, predicted) for name, predicted in predictions.items()},
              "mean_fold_macro_f1": {name: float(np.mean([fold["models"][name]["metrics"]["macro_f1"] for fold in folds])) for name in configurations}}
    save(output, result)
    print("Grouped CV mean macro-F1:", result["mean_fold_macro_f1"], flush=True)
    return result


def freeze():
    output = REPORTS / "selection.json"
    if output.exists():
        print("Final selection already frozen", flush=True)
        return read(output)
    selection = read(REPORTS / "decoder_selection.json")
    cv = read(REPORTS / "grouped_cv.json")
    baseline_dev = read(PLAN)["baseline_dev_macro_f1"]
    dev_gain = selection["selected"]["metrics"]["macro_f1"] - baseline_dev
    improvements = [fold["models"]["selected"]["metrics"]["macro_f1"] - fold["models"]["baseline"]["metrics"]["macro_f1"] for fold in cv["folds"]]
    regressions = []
    for role in ("FAC", "ANALYSIS", "ARG_PETITIONER", "ARG_RESPONDENT", "RATIO", "RPC"):
        old = cv["out_of_fold"]["baseline"]["classification_report"][role]
        new = cv["out_of_fold"]["selected"]["classification_report"][role]
        if old["support"] >= 100 and new["f1-score"] < old["f1-score"] - 0.10:
            regressions.append(role)
    promote = dev_gain >= 0.01 and sum(gain > 0 for gain in improvements) >= 2 and np.mean(improvements) > 0 and not regressions
    identifier = selection["candidate"] if promote else candidate_id("words")
    source = MODELS / "candidates" / f"{identifier}.joblib"
    model = joblib.load(source)
    if promote:
        model.transition_weight = selection["selected"]["transition_weight"]
        model.temperature = selection["selected"]["temperature"]
    final_path = MODELS / "role_classifier.joblib"
    joblib.dump(model, final_path)
    versions = {package: importlib.metadata.version(package) for package in ("scikit-learn", "numpy", "scipy", "joblib")}
    result = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "promoted": bool(promote),
              "selected_candidate": identifier, "configuration": model.configuration,
              "decoder": {"transition_weight": model.transition_weight, "temperature": model.temperature},
              "dev_metrics": selection["selected"]["metrics"] if promote else read(REPORTS / "candidates" / f"{identifier}.json")["metrics"],
              "development_macro_f1_gain": dev_gain, "fold_macro_f1_gains": improvements,
              "important_role_regressions_over_0_10": regressions,
              "model_path": str(final_path.relative_to(ROOT)), "model_sha256": sha(final_path.read_bytes()),
              "model_bytes": final_path.stat().st_size, "package_versions": versions,
              "plan_sha256": sha(PLAN.read_bytes()),
              "source_sha256": read(PREPARED / "preparation_report.json")["source_sha256"],
              "code_sha256": {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in [Path(__file__).resolve(), *sorted((ROOT / "bharat_legal_ai").glob("*.py"))]},
              "test_used_for_selection": False,
              "test_policy": "Original test was previously inspected. Any subsequent comparison is exploratory, never a fresh unbiased final test."}
    save(output, result)
    event("final_selection_frozen", candidate=identifier, promoted=bool(promote), model_sha256=result["model_sha256"])
    print(f"Promoted={promote}: {identifier}; artifact frozen before reused-test comparison", flush=True)
    return result


def exploratory_test():
    output = REPORTS / "exploratory_test_results.json"
    if output.exists():
        raise ValueError("Exploratory comparison already recorded; it will not be overwritten")
    selection_path = REPORTS / "selection.json"
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    if sha(PLAN.read_bytes()) != selection["plan_sha256"]:
        raise ValueError("Frozen experiment plan changed")
    for relative_path, expected in selection["code_sha256"].items():
        if sha((ROOT / relative_path).read_bytes()) != expected:
            raise ValueError(f"Frozen inference or experiment code changed: {relative_path}")
    if read(PREPARED / "preparation_report.json")["source_sha256"] != selection["source_sha256"]:
        raise ValueError("Frozen raw data provenance changed")
    artifact = ROOT / selection["model_path"]
    if sha(artifact.read_bytes()) != selection["model_sha256"]:
        raise ValueError("Frozen selected model changed")
    rows, records, labels = inputs("test")
    model = joblib.load(artifact)
    start = time.perf_counter()
    predictions = model.predict_records(records)
    seconds = time.perf_counter() - start
    result = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "exploratory_reused_test_comparison", "used_for_selection": False,
              "interpretation": "The 50-judgment test was already inspected after v1; this is not a new independent final evaluation.",
              "selection_sha256": sha(selection_bytes), "model_sha256": selection["model_sha256"],
              "judgments": 50, "spans": len(rows), "inference_seconds": seconds,
              "metrics": metrics(labels, predictions),
              "baseline_v1_metrics": read(ROOT / "experiments/baseline_v1/reports/baseline/test_results.json")["metrics"]}
    save(output, result)
    event("exploratory_test_complete", macro_f1=result["metrics"]["macro_f1"], selection_sha256=result["selection_sha256"])
    print(f"Exploratory reused-test macro-F1={result['metrics']['macro_f1']:.4f}, accuracy={result['metrics']['accuracy']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "refine", "decode", "cv", "freeze", "exploratory-test"))
    args = parser.parse_args()
    verify_baseline()
    event("stage_started", stage=args.stage, plan_sha256=sha(PLAN.read_bytes()))
    actions = {"screen": screen, "refine": refine, "decode": decode, "cv": cross_validate,
               "freeze": freeze, "exploratory-test": exploratory_test}
    actions[args.stage]()
    event("stage_completed", stage=args.stage)


if __name__ == "__main__":
    main()
