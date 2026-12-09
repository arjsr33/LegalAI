"""Torch-free freeze and prompt-only preparation for the six final comparisons.

This never fits, scores against reference answers, promotes an adapter or creates
content approvals. Actual final preparation is a separate, post-freeze action.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import zipfile

from .consumer_training import PACKAGES, fingerprint, validate_config


ROOT = Path(__file__).resolve().parents[1]
IDS = tuple("expansion-eval-v1-" + family + "-0" + str(i)
            for family in ("godrej", "ioc", "sohom") for i in (1, 2))
NUMBERS = dict(zip(IDS, range(37, 43)))
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "selection.json")
HASH = re.compile(r"[a-f0-9]{64}\Z")
FINAL_STATUS = "planned_training_steps_completed_pending_answer_evaluation"


class ComparisonError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def checked_bytes(path, limit=2_000_000):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ComparisonError("Expected a bounded regular input file")
    return path.read_bytes()


def decode_json(content):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ComparisonError("Duplicate JSON keys")
            value[key] = item
        return value
    try:
        value = json.loads(content, object_pairs_hook=pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(ComparisonError("Nonfinite JSON")))
        canonical(value)
        return value
    except (UnicodeError, ValueError, TypeError, RecursionError) as error:
        raise ComparisonError("Invalid bounded UTF-8 JSON") from error


def write_json(path, value):
    """Create a new immutable artifact; never silently overwrite a freeze/result."""
    with Path(path).open("xb") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode() + b"\n")


def implementation_identity():
    return {str(path.relative_to(ROOT)): digest(checked_bytes(path)) for path in
            (Path(__file__), ROOT / "scripts/run_consumer_comparison.py")}


def generation_settings():
    """Fixed before final prompts: generous response cap, no evidence truncation."""
    return {"version": "consumer_comparison_generation_v1", "seed": 3407,
            "max_seq_length": 4096, "max_new_tokens": 1024, "max_time": 180,
            "do_sample": False, "num_beams": 1, "repetition_penalty": 1.0,
            "use_cache": True, "forced_eos_token_id": None,
            "eos_token_id": 248046, "pad_token_id": 248044,
            "enable_thinking": False, "add_generation_prompt": True,
            "truncation": False, "batch_size": 1}


def _selection(history):
    if not isinstance(history, list) or not history:
        raise ComparisonError("Complete measured development history is required")
    for row in history:
        if (not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] < 0
                or type(row.get("token_weighted_loss")) not in (int, float)
                or not math.isfinite(row["token_weighted_loss"])
                or type(row.get("target_tokens")) is not int or row["target_tokens"] < 1):
            raise ComparisonError("Invalid development measurement")
    best = min(history, key=lambda row: row["token_weighted_loss"])
    return {"step": best["step"], "dev_loss": best["token_weighted_loss"]}


def freeze_comparison(run_dir, output):
    """Bind a finished run's exact best adapter and settings, without final data."""
    run_dir = Path(run_dir)
    payload = checked_bytes(run_dir / "training_report.json")
    report = decode_json(payload)
    identity = report.get("run_identity", {})
    config = validate_config(identity.get("config"))
    steps = report.get("optimizer_steps_completed")
    if (report.get("status") != FINAL_STATUS or report.get("consumer_training_performed") is not True
            or report.get("evaluation_data_loaded") is not False or report.get("promoted_to_website") is not False
            or type(steps) is not int or steps < 1 or steps != identity.get("total_planned_steps")
            or identity.get("config_sha256") != fingerprint(config)
            or identity.get("identity_sha256") != fingerprint({k: v for k, v in identity.items() if k != "identity_sha256"})):
        raise ComparisonError("Freeze requires completed training and final development selection, before final evaluation")
    history = report.get("history", {}).get("dev")
    selection = _selection(history)
    if (history[-1]["step"] != steps or report.get("selection") != selection
            or any(row["step"] > steps for row in history)):
        raise ComparisonError("Adapter must be the minimum-loss complete development selection")
    best = decode_json(checked_bytes(run_dir / "best_adapter.json"))
    expected = {"path": "best-adapter-step-" + str(selection["step"]), **selection,
                "adapter_sha256": best.get("adapter_sha256"), "answer_quality_accepted": False}
    if best != expected or not isinstance(best["adapter_sha256"], str) or not HASH.fullmatch(best["adapter_sha256"]):
        raise ComparisonError("Best adapter identity differs from development selection")
    folder = run_dir / best["path"]
    files = {name: digest(checked_bytes(folder / name, 256 * 1024 * 1024)) for name in ADAPTER_FILES}
    if files["adapter_model.safetensors"] != best["adapter_sha256"] or decode_json(checked_bytes(folder / "selection.json")) != selection:
        raise ComparisonError("Selected adapter bytes or selection changed")
    tok = report.get("tokenizer_identity", {})
    if (not all(isinstance(tok.get(k), str) and HASH.fullmatch(tok[k]) for k in ("backend_sha256", "chat_template_sha256"))
            or tok.get("eos_token_id") != 248046 or tok.get("pad_token_id") != 248044):
        raise ComparisonError("Exact measured chat tokenizer identity is required")
    data = identity.get("data", {})
    if not all(isinstance(data.get(k), str) and HASH.fullmatch(data[k]) for k in
               ("source_export_manifest_sha256", "input_fingerprint_sha256")):
        raise ComparisonError("Training run lacks its qualified preparation binding")
    freeze = {"version": "consumer_comparison_freeze_v1", "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
              "training_report_sha256": digest(payload), "training_identity_sha256": identity["identity_sha256"],
              "training_config": config, "data_identity": data, "selection": selection,
              "adapter_files": files, "tokenizer_identity": tok,
              "training_runtime_identity": report.get("runtime_identity"), "packages": dict(PACKAGES),
              "generation": generation_settings(), "implementation_sha256": implementation_identity(),
              "ids": list(IDS), "reference_answers_in_upload": False,
              "final_answer_tuning_allowed": False, "automatic_promotion": False}
    validate_freeze(freeze)
    write_json(output, freeze)
    return {"freeze_sha256": digest(checked_bytes(output)), "selection": selection,
            "final_data_read": False, "answer_quality_accepted": False}


def validate_freeze(freeze):
    if (not isinstance(freeze, dict) or freeze.get("version") != "consumer_comparison_freeze_v1"
            or canonical(freeze.get("generation")) != canonical(generation_settings()) or freeze.get("packages") != PACKAGES
            or freeze.get("ids") != list(IDS) or freeze.get("reference_answers_in_upload") is not False
            or freeze.get("final_answer_tuning_allowed") is not False or freeze.get("automatic_promotion") is not False
            or freeze.get("implementation_sha256") != implementation_identity()):
        raise ComparisonError("Frozen comparison contract or implementation changed")
    validate_config(freeze.get("training_config"))
    tok = freeze.get("tokenizer_identity", {})
    if (not isinstance(tok, dict) or not all(isinstance(tok.get(k), str) and HASH.fullmatch(tok[k])
                                            for k in ("backend_sha256", "chat_template_sha256"))
            or tok.get("eos_token_id") != 248046 or tok.get("pad_token_id") != 248044
            or not isinstance(freeze.get("training_runtime_identity"), dict)):
        raise ComparisonError("Frozen tokenizer or runtime identity is incomplete")
    if not isinstance(freeze.get("adapter_files"), dict) or set(freeze["adapter_files"]) != set(ADAPTER_FILES):
        raise ComparisonError("Exact selected adapter files are required")
    for value in [*freeze["adapter_files"].values(), freeze.get("training_report_sha256"),
                  freeze.get("training_identity_sha256")]:
        if not isinstance(value, str) or not HASH.fullmatch(value):
            raise ComparisonError("Invalid frozen artifact hash")
    return freeze


def load_freeze(path, expected_sha256):
    payload = checked_bytes(path)
    if digest(payload) != expected_sha256:
        raise ComparisonError("Freeze bytes differ from their external SHA-256")
    return validate_freeze(decode_json(payload))


def _validate_prompt(row):
    keys = {"id", "example_number", "messages", "group_ids", "category", "task", "source_ids", "as_of_date", "prompt_sha256"}
    if (not isinstance(row, dict) or set(row) != keys or row.get("id") not in NUMBERS
            or row.get("example_number") != NUMBERS[row["id"]]
            or not isinstance(row.get("group_ids"), list) or not row["group_ids"]
            or not isinstance(row.get("source_ids"), list) or not row["source_ids"]):
        raise ComparisonError("Invalid prompt-only assessment row")
    messages = row["messages"]
    if (not isinstance(messages, list) or len(messages) != 2
            or [m.get("role") if isinstance(m, dict) else None for m in messages] != ["system", "user"]
            or any(set(m) != {"role", "content"} or not isinstance(m["content"], str) or not m["content"] for m in messages)
            or row["prompt_sha256"] != fingerprint(messages)):
        raise ComparisonError("Assessment uploads must contain only the exact system and user prompt")
    return row


def prepare_prompt_bundle(*, freeze_path, freeze_sha256, preparation_dir, output):
    # This gate deliberately runs before opening any final evaluation file.
    freeze = load_freeze(freeze_path, freeze_sha256)
    preparation_dir = Path(preparation_dir)
    manifest_payload = checked_bytes(preparation_dir / "manifest.json")
    data = freeze["data_identity"]
    manifest = decode_json(manifest_payload)
    if (digest(manifest_payload) != data["source_export_manifest_sha256"]
            or manifest.get("input_fingerprint_sha256") != data["input_fingerprint_sha256"]
            or manifest.get("status") != "ready" or manifest.get("training_ready") is not True):
        raise ComparisonError("Final prompts must come from the unchanged qualified preparation used for training")
    meta = manifest["splits"]["evaluation"]
    if meta.get("path") != "evaluation.jsonl" or meta.get("rows") != 6:
        raise ComparisonError("Only the six pre-reserved final questions may be prepared")
    evaluation = checked_bytes(preparation_dir / "evaluation.jsonl")
    if digest(evaluation) != meta.get("sha256"):
        raise ComparisonError("Local final evaluation bytes changed")
    rows = []
    for line in evaluation.splitlines():
        original = decode_json(line)
        messages = original.get("messages", [])
        if (len(messages) != 3 or original.get("trainable_assistant_index") != 2
                or original.get("loss_scope") != "final_assistant_only"
                or original.get("response_protocol") != "grounded_json_v4"
                or messages[-1].get("role") != "assistant"):
            raise ComparisonError("Expected the approved prepared final-assistant-only row semantics")
        # Do not copy, print, parse, score or upload the final reference content.
        row = {key: original[key] for key in ("id", "group_ids", "category", "task", "source_ids", "as_of_date")}
        row.update(example_number=NUMBERS.get(row["id"]), messages=messages[:-1],
                   prompt_sha256=fingerprint(messages[:-1]))
        rows.append(_validate_prompt(row))
    if len(rows) != 6 or {row["id"] for row in rows} != set(IDS):
        raise ComparisonError("Final assessment IDs differ from the six frozen questions")
    rows.sort(key=lambda row: row["example_number"])
    prompt_payload = b"".join(canonical(row) + b"\n" for row in rows)
    meta = {"version": "consumer_comparison_prompt_bundle_v1", "freeze_sha256": freeze_sha256,
            "prompts_sha256": digest(prompt_payload), "rows": 6,
            "source_evaluation_sha256": digest(evaluation), "reference_answers_included": False}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("freeze.json", checked_bytes(freeze_path))
        archive.writestr("prompts.jsonl", prompt_payload)
        archive.writestr("manifest.json", canonical(meta))
    return {"bundle_sha256": digest(checked_bytes(output)), "rows": 6,
            "reference_answers_included": False, "training_bundle_changed": False}


def load_prompt_bundle(path, expected_sha256):
    payload = checked_bytes(path)
    if digest(payload) != expected_sha256:
        raise ComparisonError("Prompt bundle differs from its external SHA-256")
    with zipfile.ZipFile(path) as archive:
        if (len(archive.infolist()) != 3 or set(archive.namelist()) != {"freeze.json", "prompts.jsonl", "manifest.json"}
                or any(info.file_size > 1_000_000 or info.flag_bits & 1 for info in archive.infolist())):
            raise ComparisonError("Unexpected final prompt bundle inventory or size")
        members = {name: archive.read(name) for name in archive.namelist()}
    freeze = validate_freeze(decode_json(members["freeze.json"]))
    meta = decode_json(members["manifest.json"])
    if (meta.get("version") != "consumer_comparison_prompt_bundle_v1" or meta.get("rows") != 6
            or meta.get("reference_answers_included") is not False
            or meta.get("freeze_sha256") != digest(members["freeze.json"])
            or meta.get("prompts_sha256") != digest(members["prompts.jsonl"])):
        raise ComparisonError("Final prompt bundle manifest or hashes changed")
    rows = [_validate_prompt(decode_json(line)) for line in members["prompts.jsonl"].splitlines()]
    if len(rows) != 6 or [row["id"] for row in rows] != list(IDS):
        raise ComparisonError("Final prompts must retain the frozen six-question order")
    return {"freeze": freeze, "manifest": meta, "prompts": rows, "bundle_sha256": expected_sha256}


def verify_adapter(folder, freeze):
    folder = Path(folder)
    for name, expected in freeze["adapter_files"].items():
        if digest(checked_bytes(folder / name, 256 * 1024 * 1024)) != expected:
            raise ComparisonError("Selected adapter file changed: " + name)


def completion_record(token_ids, eos_token_id, maximum):
    """Completion is a token fact, independent of JSON validity or legal quality."""
    complete = bool(token_ids) and token_ids[-1] == eos_token_id
    return {"complete_chat_eos": complete,
            "finish_reason": "chat_eos" if complete else ("new_token_limit" if len(token_ids) >= maximum else "stopped_without_chat_eos"),
            "generated_tokens": len(token_ids), "answer_quality_accepted": False}


def prepare_masked_review(base_report, adapted_report, output, private_key_output):
    """Create a local A/B payload after both actual runs; no reference targets."""
    reports = {"base": decode_json(checked_bytes(base_report, 8_000_000)),
               "adapted": decode_json(checked_bytes(adapted_report, 8_000_000))}
    if reports["base"]["bundle_sha256"] != reports["adapted"]["bundle_sha256"]:
        raise ComparisonError("Comparisons must use one identical frozen prompt bundle")
    for field in ("freeze_sha256", "generation", "runtime_identity", "model_id", "model_revision", "tokenizer_identity"):
        if reports["base"].get(field) is None or reports["base"][field] != reports["adapted"].get(field):
            raise ComparisonError("Base/adapted comparison identities differ: " + field)
    for variant, report in reports.items():
        if (report.get("variant") != variant or report.get("status") != "all_six_attempted_pending_human_review"
                or report.get("validate_only") is not False or report.get("reference_answers_loaded") is not False
                or report.get("training_performed") is not False or report.get("automatic_promotion") is not False
                or [r.get("id") for r in report.get("responses", [])] != list(IDS)):
            raise ComparisonError("Both complete six-question actual run receipts are required")
    adapter_hash = reports["adapted"].get("loaded_adapter_sha256")
    if (reports["base"].get("loaded_adapter_sha256") is not None
            or not isinstance(adapter_hash, str) or not HASH.fullmatch(adapter_hash)):
        raise ComparisonError("Actual base and adapted weight identities are missing or inconsistent")
    labels = ["base"] * 3 + ["adapted"] * 3
    random.SystemRandom().shuffle(labels)
    items, key = [], []
    for index, identifier in enumerate(IDS):
        first = labels[index]
        order = [first, "adapted" if first == "base" else "base"]
        a, b = (reports[v]["responses"][index] for v in order)
        if (a["prompt_sha256"] != b["prompt_sha256"] or a["messages"] != b["messages"]
                or a.get("prompt_token_ids") != b.get("prompt_token_ids")):
            raise ComparisonError("Base and adapted prompts or actual input token IDs differ")
        def masked_response(response):
            result = {k: response.get(k) for k in ("raw_text", "display_text", "completion")}
            if response.get("error") is not None:
                # Exact exceptions remain private: paths/LoRA names can unmask A/B.
                result["error"] = "generation_failed_see_private_run_receipt_after_ratings"
            return result
        items.append({"id": identifier, "example_number": NUMBERS[identifier],
                      "messages": a["messages"], "A": masked_response(a), "B": masked_response(b),
                      "rubric": ["support_for_material_claims", "citation_and_quote_correctness", "honest_uncertainty_and_scope", "clarity"],
                      "decision": None, "comments": ""})
        key.append({"id": identifier, "A": order[0], "B": order[1]})
    write_json(output, {"version": "consumer_comparison_masked_review_v1", "comparisons": items,
                        "identities_masked": True, "reference_answers_included": False})
    write_json(private_key_output, {"version": "consumer_comparison_private_key_v1", "mapping": key,
                                  "base_report_sha256": digest(checked_bytes(base_report, 8_000_000)),
                                  "adapted_report_sha256": digest(checked_bytes(adapted_report, 8_000_000)),
                                  "unblind_only_after_ratings_recorded": True})
