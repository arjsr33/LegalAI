#!/usr/bin/env python3
"""Export frozen experiment tables and figures without loading or fitting models.

Run from the project with: python3 scripts/create_training_report.py
The system Python supplies Matplotlib; the training venv is not modified.
"""

import csv
import hashlib
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPORTS = ROOT / "reports/role_v2"
FIGURES = REPORTS / "figures"
BASELINE = ROOT / "experiments/baseline_v1/reports/baseline"
COLORS = ("#587c9c", "#147d70")
LABELS = ("V1 sentence-only baseline", "V2 context, structure and sequence")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_metrics(metrics):
    return {name: float(metrics[name]) for name in ("macro_f1", "weighted_f1", "accuracy")}


def save_figure(figure, name, description):
    for extension in ("png", "svg"):
        metadata = {"Title": name.replace("_", " "), "Description": description}
        if extension == "svg":
            metadata["Date"] = None
        figure.savefig(FIGURES / f"{name}.{extension}", dpi=160, facecolor="white", metadata=metadata)
    plt.close(figure)


def metric_figure(pairs):
    figure, axis = plt.subplots(figsize=(11, 6.7))
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.25, top=0.78)
    positions, width = np.arange(3), 0.32
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        values = [pair[index] for pair in pairs]
        bars = axis.bar(positions + (index - 0.5) * width, values, width, color=color, label=label)
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=5, fontsize=11)
    axis.set_ylim(0, 1)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("Macro F1", fontsize=12)
    axis.set_xticks(positions, ["Development\n30 judgments", "Grouped CV mean\n3 training folds",
                                "Previously inspected test\n50 judgments - exploratory"])
    axis.tick_params(axis="both", labelsize=10.5, length=0, pad=8)
    axis.grid(axis="y", color="#e4e9ee", linewidth=0.8)
    axis.set_axisbelow(True)
    for name in ("top", "right", "left"):
        axis.spines[name].set_visible(False)
    axis.spines["bottom"].set_color("#c9d2da")
    figure.suptitle("Rhetorical role classification", fontsize=19, x=0.09, ha="left", y=0.96)
    figure.text(0.09, 0.895, "Baseline and frozen improved configuration", fontsize=12, color="#425466")
    figure.legend(*axis.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.08, 0.865),
                  frameon=False, ncol=2, fontsize=10)
    figure.text(0.09, 0.095,
                "Grouped CV refits both configurations within training folds and is an internal robustness check.",
                fontsize=10, color="#425466")
    figure.text(0.09, 0.055,
                "The original test was already inspected: its reused comparison is exploratory, not independent confirmation.",
                fontsize=10, color="#425466")
    save_figure(figure, "metrics_comparison", "Macro F1 comparison; the previously inspected test comparison is exploratory.")


def per_role_figure(roles):
    figure, axis = plt.subplots(figsize=(12.5, 10))
    figure.subplots_adjust(left=0.29, right=0.96, bottom=0.16, top=0.82)
    positions, height = np.arange(len(roles)), 0.32
    rare = next(index for index, row in enumerate(roles) if row["role"] == "PRE_NOT_RELIED")
    axis.axhspan(rare - 0.48, rare + 0.48, color="#fff3d6", zorder=0)
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        values = [row[f"v{index + 1}_f1"] for row in roles]
        bars = axis.barh(positions + (index - 0.5) * height, values, height, color=color, label=label)
        for bar, value in zip(bars, values):
            inside = value > 0.94
            axis.text(value - 0.008 if inside else value + 0.009,
                      bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                      ha="right" if inside else "left", va="center", fontsize=9,
                      color="white" if inside else "#263747")
    axis.set_yticks(positions, [f"{row['role']}  (n={row['support']:,})" for row in roles])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.set_xlabel("Per-role F1", fontsize=12)
    axis.tick_params(axis="both", labelsize=10, length=0, pad=8)
    axis.grid(axis="x", color="#e4e9ee", linewidth=0.8)
    axis.set_axisbelow(True)
    for name in ("top", "right", "left"):
        axis.spines[name].set_visible(False)
    axis.spines["bottom"].set_color("#c9d2da")
    figure.suptitle("Per-role F1 on the previously inspected test", fontsize=18, x=0.05, ha="left", y=0.96)
    figure.text(0.05, 0.915, "Exploratory comparison; n is the number of labelled passages", fontsize=12, color="#425466")
    figure.legend(*axis.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.04, 0.89),
                  frameon=False, ncol=2, fontsize=10)
    figure.text(0.05, 0.075, "PRE_NOT_RELIED has only one test example; its per-role score is unstable.",
                fontsize=10.5, color="#425466")
    figure.text(0.05, 0.04, "Scores measure passage-role classification, not legal-answer accuracy. This is not a fresh final test.",
                fontsize=10.5, color="#425466")
    save_figure(figure, "per_role_test_f1", "Per-role F1 on reused test data; one PRE_NOT_RELIED example cannot establish reliable performance.")


def main():
    selection_path = REPORTS / "selection.json"
    selection = read(selection_path)
    test = read(REPORTS / "exploratory_test_results.json")
    cv = read(REPORTS / "grouped_cv.json")
    decoder = read(REPORTS / "decoder_selection.json")
    old_dev_report = read(BASELINE / "validation_results.json")
    old_test = read(BASELINE / "test_results.json")
    old_dev = old_dev_report["candidates"][old_dev_report["selected_model"]]["metrics"] if "metrics" in old_dev_report["candidates"][old_dev_report["selected_model"]] else old_dev_report["candidates"][old_dev_report["selected_model"]]
    if test["selection_sha256"] != digest(selection_path) or test["model_sha256"] != selection["model_sha256"]:
        raise ValueError("Exploratory comparison does not reference the frozen selected artifact")
    if test["baseline_v1_metrics"] != old_test["metrics"]:
        raise ValueError("Exploratory baseline metrics differ from the preserved original")
    if test["status"] != "exploratory_reused_test_comparison" or test["used_for_selection"]:
        raise ValueError("Unexpected evaluation protocol")
    candidate_paths = sorted((REPORTS / "candidates").glob("*.json"))
    candidates = sorted([read(path) for path in candidate_paths], key=lambda row: -row["metrics"]["macro_f1"])
    event_path = ROOT / "experiments/role_v2/events.jsonl"
    events = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()]
    counts = Counter(event["action"] for event in events)
    fits = counts["candidate_fit"] + counts["cv_fit"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    csv_fields = ["dev_rank", "id", "profile", "estimator", "C", "class_weight", "dev_macro_f1",
                  "dev_weighted_f1", "dev_accuracy", "fit_seconds", "model_bytes", "process_peak_rss_mb",
                  "converged", "warnings", "training_rows", "validation_rows", "test_used",
                  "selected_for_final_classifier", "model_path", "model_sha256", "feature_fingerprint"]
    with (REPORTS / "experiment_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for rank, row in enumerate(candidates, 1):
            config, scores = row["configuration"], row["metrics"]
            writer.writerow({"dev_rank": rank, "id": row["id"], "profile": config["profile"],
                             "estimator": config["kind"], "C": config["C"], "class_weight": config["class_weight"] or "ordinary",
                             "dev_macro_f1": scores["macro_f1"], "dev_weighted_f1": scores["weighted_f1"],
                             "dev_accuracy": scores["accuracy"], "fit_seconds": row["fit_seconds"],
                             "model_bytes": row["model_bytes"], "process_peak_rss_mb": row["process_peak_rss_mb"],
                             "converged": row["converged"], "warnings": json.dumps(row["warnings"]),
                             "training_rows": row["training_rows"], "validation_rows": row["validation_rows"],
                             "test_used": row["test_used"], "selected_for_final_classifier": row["id"] == selection["selected_candidate"],
                             "model_path": row["model_path"], "model_sha256": row["model_sha256"],
                             "feature_fingerprint": row["feature_fingerprint"]})

    roles = []
    for role in old_test["metrics"]["confusion_matrix_labels"]:
        old = old_test["metrics"]["classification_report"][role]
        new = test["metrics"]["classification_report"][role]
        if old["support"] != new["support"]:
            raise ValueError(f"Support differs between comparisons: {role}")
        roles.append({"role": role, "support": int(old["support"]), "v1_f1": old["f1-score"],
                      "v2_f1": new["f1-score"], "f1_gain": new["f1-score"] - old["f1-score"],
                      "v1_precision": old["precision"], "v2_precision": new["precision"],
                      "v1_recall": old["recall"], "v2_recall": new["recall"]})
    pairs = [(old_dev["macro_f1"], selection["dev_metrics"]["macro_f1"]),
             (cv["mean_fold_macro_f1"]["baseline"], cv["mean_fold_macro_f1"]["selected"]),
             (old_test["metrics"]["macro_f1"], test["metrics"]["macro_f1"])]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "bharat-legal-ai-role-v2", "axes.titleweight": "normal"})
    metric_figure(pairs)
    per_role_figure(roles)

    source_paths = [selection_path, REPORTS / "grouped_cv.json", REPORTS / "decoder_selection.json",
                    REPORTS / "exploratory_test_results.json", BASELINE / "validation_results.json",
                    BASELINE / "test_results.json", event_path, ROOT / "experiments/role_v2_plan.json", *candidate_paths]
    started, finished = (datetime.fromisoformat(events[index]["at_utc"]) for index in (0, -1))
    summary = {
        "schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reporting_environment": {"python": platform.python_version(), "executable": sys.executable,
                                  "numpy": np.__version__, "matplotlib": matplotlib.__version__, "backend": matplotlib.get_backend(),
                                  "command": "python3 scripts/create_training_report.py", "script_sha256": digest(Path(__file__).resolve())},
        "training_environment": selection["package_versions"],
        "experiment_counts": {"classifier_fit_events": fits, "full_training_candidate_fit_events": counts["candidate_fit"],
                              "unique_candidate_reports": len(candidates), "cross_validation_fit_events": counts["cv_fit"],
                              "decoder_comparisons": len(decoder["comparisons"]),
                              "nonzero_decoder_comparisons": sum(row["transition_weight"] != 0 for row in decoder["comparisons"]),
                              "exploratory_test_events": counts["exploratory_test_complete"]},
        "selected_model": {name: selection[name] for name in ("promoted", "selected_candidate", "configuration", "decoder", "model_bytes", "model_sha256")},
        "metrics": {"development": {"v1": scalar_metrics(old_dev), "v2": scalar_metrics(selection["dev_metrics"]), "macro_f1_gain": pairs[0][1] - pairs[0][0]},
                    "grouped_cv": {"mean_fold_macro_f1": cv["mean_fold_macro_f1"], "out_of_fold": {name: scalar_metrics(value) for name, value in cv["out_of_fold"].items()},
                                   "interpretation": cv["interpretation"], "fold_macro_f1_gains": selection["fold_macro_f1_gains"]},
                    "reused_test_exploratory": {"v1": scalar_metrics(old_test["metrics"]), "v2": scalar_metrics(test["metrics"]), "macro_f1_gain": pairs[2][1] - pairs[2][0],
                                               "judgments": test["judgments"], "spans": test["spans"], "inference_seconds": test["inference_seconds"], "interpretation": test["interpretation"]}},
        "per_role_reused_test": roles,
        "timing": {"logged_round_start_utc": events[0]["at_utc"], "logged_round_finish_utc": events[-1]["at_utc"],
                   "logged_wall_seconds": (finished - started).total_seconds(), "candidate_classifier_fit_seconds_sum": sum(row["fit_seconds"] for row in candidates),
                   "cv_stage_seconds_sum": sum(model["seconds"] for fold in cv["folds"] for model in fold["models"].values()),
                   "note": "Logged wall time includes orchestration. CV timings also include feature extraction and decoding; candidate fit timings do not."},
        "limitations": [test["interpretation"], cv["interpretation"],
                        "PRE_NOT_RELIED has only one test example; its per-role score is unstable.",
                        "Classification uses dataset-supplied spans; automatic PDF segmentation requires separate evaluation.",
                        "These scores measure passage-role classification, not legal-answer accuracy."],
        "source_report_sha256": {str(path.relative_to(ROOT)): digest(path) for path in source_paths},
        "outputs": ["reports/role_v2/experiment_table.csv", "reports/role_v2/summary.json",
                    *[f"reports/role_v2/figures/{name}.{extension}" for name in ("metrics_comparison", "per_role_test_f1") for extension in ("png", "svg")]],
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(candidates)} candidate rows; {fits} classifier-fit events; {len(roles)} role comparisons.")
    print(f"Reporting environment: Python {platform.python_version()}, NumPy {np.__version__}, Matplotlib {matplotlib.__version__} ({matplotlib.get_backend()}).")
    print(f"Artifacts: {REPORTS / 'summary.json'}, {REPORTS / 'experiment_table.csv'}, {FIGURES}")


if __name__ == "__main__":
    main()
