#!/usr/bin/env python3
"""Validate and optionally fit one separately identified consumer wire experiment.

The approved train/dev bundle stays the source of record. Only in-memory
messages change. Actual fitting calls the untouched T4 LoRA implementation.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_comparison import decode_json
from bharat_legal_ai.consumer_training import (
    ListChatTokenizer, TrainingContractError, fingerprint, make_scale1_config, token_summary,
)
from bharat_legal_ai.qwen_pilot_support import diagnostic_fixture, encode_final_assistant
from scripts import train_consumer_qwen as legacy


SOURCE = ROOT / "data/processed/consumer_expansion_v2_train_dev_v1/consumer_training_expansion_v2.zip"
SOURCE_SHA256 = "5e43e1669604e2a93bcf496157b71f52d71b2a3cafcad410e9de3004523cb69f"
TOKENIZER = ROOT / ".cache/qwen35_4b_tokenizer"
TOKENIZER_TOOLS = ROOT / ".cache/tokenizer-tools"
VERSION = "consumer_qwen_offset_wire_training_v1"
SPLITS = ("train", "dev")
ROW_COUNTS = {"train": 37, "dev": 17}
WIRE_FIELDS = ("status", "missing_facts", "next_steps", "not_established", "observations", "situation")
OBSERVATION_FIELDS = ("source_id", "quote", "source_point", "comparison")


def wire_rows(records):
    from bharat_legal_ai.consumer_offset_wire import canonical_answer, render_wire, training_row, wire_prompt

    projected = []
    for original in records:
        before = fingerprint(original)
        converted = training_row(original)
        messages = converted["messages"]
        if (len(messages) != 3 or [item["role"] for item in messages] != ["system", "user", "assistant"]
                or messages[:2] != wire_prompt(original)["messages"]
                or {key: value for key, value in converted.items() if key != "messages"}
                != {key: value for key, value in original.items() if key != "messages"}):
            raise TrainingContractError("Wire projection must retain provenance and share the exact inference prompt")
        # Approval remains bound to the unchanged original target. The wire
        # may collapse whitespace in text without changing the legal content.
        approved = canonical_answer(decode_json(original["messages"][-1]["content"]))
        wire = decode_json(messages[-1]["content"])
        rendered, _trace = render_wire(messages[-1]["content"], original)
        if (tuple(wire) != WIRE_FIELDS or any(tuple(item) != OBSERVATION_FIELDS for item in wire["observations"])
                or wire != approved or decode_json(rendered) != approved
                or fingerprint(original) != before):
            raise TrainingContractError("Wire replay changed an approved target, its order or its source record")
        projected.append(converted)
    return projected


def prepare_inputs(bundle_path, *, max_seq_length=2048):
    if max_seq_length not in (2048, 4096):
        raise TrainingContractError("Use a named complete-example context cap of 2048 or 4096 tokens")
    config = make_scale1_config(max_seq_length=max_seq_length, epochs=2, max_steps=74,
                                max_seconds=7200, checkpoint_every=10, dev_every=10)
    prepared = legacy.validate_inputs(bundle_path, SOURCE_SHA256, config)
    original = prepared["bundle"]
    if {split: len(original[split]) for split in SPLITS} != ROW_COUNTS:
        raise TrainingContractError("Expected the original approved 37 TRAIN and 17 DEV cases")
    projected = {split: wire_rows(original[split]) for split in SPLITS}
    identity = {**prepared["identity"], "version": VERSION}
    identity.pop("identity_sha256")
    wire_modules = ("consumer_comparison.py", "consumer_offset_wire.py",
                    "consumer_structured_decode.py", "consumer_structured_evidence.py")
    identity["implementation_sha256"] = {
        **identity["implementation_sha256"],
        str(Path(__file__).resolve().relative_to(ROOT)): legacy._sha(__file__),
        **{f"bharat_legal_ai/{name}": legacy._sha(ROOT / "bharat_legal_ai" / name) for name in wire_modules},
    }
    identity["wire_projection"] = {
        "approved_cases": ROW_COUNTS,
        "raw_message_sha256_by_split": {
            split: fingerprint([{"id": row["id"], "messages": row["messages"]} for row in rows])
            for split, rows in projected.items()
        },
        "approved_status_preserved": True,
        "approved_legal_prose_preserved": True,
        "prompt_matches_inference": True,
        "router_forced_status": False,
        "wire_text_normalization": "collapse_whitespace_only",
    }
    identity["identity_sha256"] = fingerprint(identity)
    return {**prepared, "bundle": {**original, **projected}, "identity": identity}


def token_preflight(prepared, tokenizer_dir, tools_dir):
    from bharat_legal_ai.consumer_offset_wire import LiteralSourceJSON
    from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary
    from scripts.inspect_consumer_token_lengths import verify_tokenizer_directory

    manifest = verify_tokenizer_directory(tokenizer_dir)
    tools = Path(tools_dir).resolve()
    if not tools.is_relative_to(ROOT / ".cache") or not tools.is_dir():
        raise TrainingContractError("Use isolated tokenizer tools inside this project's cache")
    for name in ("USE_TORCH", "USE_TF", "USE_FLAX"):
        os.environ[name] = "0"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(tools))
    from transformers import AutoTokenizer

    if version("transformers") != "5.17.0":
        raise TrainingContractError("Use the pinned Transformers 5.17.0 tokenizer")
    raw_tokenizer = AutoTokenizer.from_pretrained(
        str(Path(tokenizer_dir).resolve()), local_files_only=True, trust_remote_code=False,
    )
    tokenizer = ListChatTokenizer(raw_tokenizer)
    controls = [encode_final_assistant(tokenizer, item["messages"], 512) for item in diagnostic_fixture()]
    observed = [(len(item["input_ids"]), item["prefix_length"], item["supervised_tokens"]) for item in controls]
    if observed != [(66, 55, 11), (102, 91, 11)]:
        raise TrainingContractError("The pinned tokenizer did not reproduce the measured masking controls")
    rows = prepared["bundle"]
    cap = prepared["config"]["max_seq_length"]
    encoded = {split: [encode_final_assistant(tokenizer, row["messages"], cap) for row in rows[split]]
               for split in SPLITS}
    # Token-level completion additionally proves that the serving grammar can
    # consume the supervised response through its actual EOS on every row.
    vocabulary = ByteLevelVocabulary(raw_tokenizer)
    eos = raw_tokenizer.eos_token_id
    lengths = {}
    for split in SPLITS:
        summary = token_summary(encoded[split])
        targets = []
        for row, item in zip(rows[split], encoded[split], strict=True):
            prefix = item["prefix_length"]
            response = item["input_ids"][prefix:]
            exact_response = response[:response.index(eos) + 1]
            evidence = decode_json(row["messages"][1]["content"])["evidence"]
            grammar = LiteralSourceJSON(vocabulary, [source["citation"] for source in evidence], prefix, eos)
            if not grammar.complete(exact_response):
                raise TrainingContractError("An approved supervised response cannot complete the serving token grammar")
            targets.append(len(exact_response))
        lengths[split] = {**summary, "maximum_prompt_tokens": max(item["prefix_length"] for item in encoded[split]),
                          "maximum_response_tokens_through_eos": max(targets)}
    # This fingerprint is shaped exactly like the unchanged GPU runner's guard.
    tokenized_sha256 = fingerprint({
        split: [{"id": row["id"], "input_ids": item["input_ids"], "labels": item["labels"]}
                for row, item in zip(rows[split], encoded[split], strict=True)]
        for split in SPLITS
    })
    if "torch" in sys.modules:
        raise TrainingContractError("Offset-wire token preflight must be Torch-free")
    return {"tokenized_data_sha256": tokenized_sha256,
            "token_summary": lengths, "all_supervised_responses_complete_serving_token_grammar": True,
            "tokenizer_manifest_sha256": fingerprint(manifest), "all_complete_examples_fit": True,
            "generated_legal_quality_measured": False, "torch_imported": False}


def read_preflight(path, expected_sha256, identity):
    path = Path(path)
    recorded = legacy._json(path)
    if (not isinstance(recorded, dict) or legacy._sha(path) != expected_sha256 or recorded.get("version") != VERSION
            or recorded.get("run_identity") != identity
            or recorded.get("status") != "wire_token_and_mask_preflight_passed"
            or recorded.get("consumer_training_performed") is not False):
        raise TrainingContractError("The locally verified preflight digest or run identity differs")
    expected = recorded.get("tokenized_data_sha256", "")
    if (not isinstance(expected, str) or not legacy.HASH.fullmatch(expected)
            or recorded.get("all_complete_examples_fit") is not True):
        raise TrainingContractError("A completed token and assistant-mask preflight is required")
    return expected


def run_training(*, bundle_path, output, max_seq_length=2048, validate_only=True,
                 tokenizer_dir=TOKENIZER, tools_dir=TOKENIZER_TOOLS, preflight_path=None,
                 preflight_sha256=None, resume_path=None):
    if (validate_only and (preflight_path or preflight_sha256 or resume_path)
            or not validate_only and (not preflight_path or not preflight_sha256)):
        raise TrainingContractError("Fitting requires a separate verified preflight. Validation creates one.")
    output = legacy._safe_output(output, validate_only)
    started = time.monotonic()
    report = {"version": VERSION, "status": "started", "stage": "validating_inputs",
              "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "validate_only": validate_only,
              "consumer_training_performed": False, "optimizer_steps_completed": 0,
              "evaluation_data_loaded": False, "promoted_to_website": False,
              "limits": ["The loss-selected checkpoint still requires generated legal-quality review.",
                         "Original approvals, source bundle, and prior outputs remain separate."]}
    expected_tokens = None

    def progress(stage):
        if stage == "loading_pinned_text_model" and report.get("tokenized_data_sha256") != expected_tokens:
            raise TrainingContractError("T4 complete tokens or supervised labels differ from the offline preflight")
        report.update(stage=stage, elapsed_seconds=round(time.monotonic() - started, 3))
        legacy._write_json(output / "training_report.json", report)
        print(json.dumps({key: report[key] for key in ("stage", "status", "optimizer_steps_completed")}), flush=True)

    progress("validating_inputs")
    try:
        prepared = prepare_inputs(bundle_path, max_seq_length=max_seq_length)
        report.update(run_identity=prepared["identity"], counts=ROW_COUNTS)
        legacy._write_json(output / "run_config.json", prepared["config"])
        legacy._write_json(output / "iteration_plan.json", prepared["schedule"])
        if validate_only:
            report.update(token_preflight(prepared, tokenizer_dir, tools_dir))
            report["status"] = "wire_token_and_mask_preflight_passed"
            progress("completed_validation")
            return report
        expected_tokens = read_preflight(preflight_path, preflight_sha256, prepared["identity"])
        report["source_preflight_sha256"] = preflight_sha256
        resume = None
        if resume_path:
            resume = legacy.validate_checkpoint(resume_path, prepared["identity"], prepared["schedule"])
            report["resume_from"] = str(Path(resume_path).resolve())
        progress("checking_pinned_runtime")
        return legacy._fitting(prepared, output, report, progress, started, resume)
    except BaseException as error:
        report.update(status="failed_or_interrupted", error_type=type(error).__name__, error=str(error)[:2000])
        progress("failed_" + report["stage"])
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=SOURCE, help="an exact copy of the approved original bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, choices=(2048, 4096), default=2048)
    parser.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER)
    parser.add_argument("--tools-dir", type=Path, default=TOKENIZER_TOOLS)
    parser.add_argument("--fit", action="store_true", help="run the pinned LoRA loop instead of the local preflight")
    parser.add_argument("--preflight", type=Path, help="existing successful local training_report.json")
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--resume", type=Path, help="an immutable full checkpoint of this experiment only")
    args = parser.parse_args(argv)
    try:
        run_training(bundle_path=args.bundle, output=args.output, max_seq_length=args.max_seq_length,
                     validate_only=not args.fit, tokenizer_dir=args.tokenizer_dir, tools_dir=args.tools_dir,
                     preflight_path=args.preflight, preflight_sha256=args.preflight_sha256, resume_path=args.resume)
    except Exception as error:
        print(json.dumps({"status": "failed", "detail": str(error)[:2000]}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
