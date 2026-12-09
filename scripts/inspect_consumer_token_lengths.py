#!/usr/bin/env python3
"""Measure complete approved OR pending source-linked prompts locally, never fit.

Pending examples stay pending. No messages or targets are exported by this tool.
Use isolated tokenizer dependencies through --tools-dir; no Torch is needed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bharat_legal_ai.answers import build_messages
from bharat_legal_ai.consumer_training import ListChatTokenizer, MODEL_ID, MODEL_REVISION, token_summary
from bharat_legal_ai.qwen_pilot_support import diagnostic_fixture, encode_final_assistant
from bharat_legal_ai.sft_data import PreparationError, canonical_json, digest, load_sources, validate_record


def messages_for_measurement(record, sources, registry_sha):
    state, reasons, approved_example, _ = validate_record(record, sources, registry_sha)
    allowed = {"reuse_terms_pending", "reuse_terms_unreviewed", "review:approval_pending",
               "source_check:approval_pending", "review:approval_missing", "source_check:approval_missing"}
    if state == "rejected" or (state == "pending" and set(reasons) - allowed):
        raise PreparationError("Only mechanically valid source-linked candidates may be measured: " + ",".join(reasons))
    if approved_example is not None:
        return state, approved_example["messages"]
    evidence = []
    for entry in record["evidence"]:
        source = sources[entry["source_id"]]
        meta = source["metadata"]
        evidence.append({"citation": entry["citation"],
            "context_excerpt": source["text"][entry["start"]:entry["end"]],
            "document_id": entry["source_id"],
            "document": {"title":meta["title"], "date":meta.get("date"), "kind":meta["kind"], "version_note":meta.get("version_note")},
            "region": "judgment" if meta["kind"] == "judgment" else "statute",
            "page_number":entry["page_number"], "section_number":entry.get("section_number")})
    prompt = build_messages(record["scenario"], evidence)
    history = [{"role": turn["role"], "content": turn["content"]} for turn in record.get("history", [])]
    return state, [prompt[0], *history, prompt[1], {"role":"assistant", "content":canonical_json(record["answer"])}]


def verify_tokenizer_directory(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "source_manifest.json").read_text())
    if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != MODEL_REVISION or manifest.get("tokenizer_only") is not True:
        raise ValueError("Tokenizer must identify the pinned official training checkpoint")
    expected = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"}
    files = manifest.get("files", [])
    if len(files) != 4 or {item.get("path") for item in files} != expected:
        raise ValueError("Tokenizer inventory is incomplete or unexpected")
    for item in files:
        path = directory / item["path"]
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 24 * 1024 * 1024:
            raise ValueError("Tokenizer file is missing, unsafe or exceeds bounds")
        raw = path.read_bytes()
        if digest(raw) != item.get("sha256") or len(raw) != item.get("bytes"):
            raise ValueError("Tokenizer source checksum or size differs")
        expected_url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{item['path']}"
        if item.get("url") != expected_url:
            raise ValueError("Tokenizer provenance URL differs from the pinned official checkpoint")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--tools-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists(): raise ValueError("Use a new report path; observed reports are never overwritten")
    tokenizer_manifest = verify_tokenizer_directory(args.tokenizer_dir)
    if args.tools_dir:
        tools = args.tools_dir.resolve()
        if not tools.is_relative_to(ROOT / ".cache") or not tools.is_dir():
            raise ValueError("Isolated tokenizer tools must be inside this project's .cache")
        sys.path.insert(0, str(tools))
    os.environ["USE_TORCH"] = "0"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    if version("transformers") != "5.17.0": raise ValueError("Use the GPU-validated Transformers5.17.0 tokenizer version")
    tokenizer = ListChatTokenizer(AutoTokenizer.from_pretrained(str(args.tokenizer_dir.resolve()), local_files_only=True, trust_remote_code=False))
    calibration = [encode_final_assistant(tokenizer, row["messages"], 512) for row in diagnostic_fixture()]
    actual = [(len(row["input_ids"]), row["prefix_length"], row["supervised_tokens"]) for row in calibration]
    if actual != [(66,55,11), (102,91,11)]:
        raise ValueError("Official CPU tokenizer does not reproduce the measured GPU fixture boundaries")
    sources = load_sources(args.sources, ROOT)
    registry_sha = digest(args.sources.read_bytes())
    records = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    ids = [row.get("id") for row in records]
    if not records or len(ids) != len(set(ids)): raise ValueError("Use nonempty unique candidate IDs")
    encoded, rows, states = [], [], Counter()
    for record in records:
        before = canonical_json(record)
        state, messages = messages_for_measurement(record, sources, registry_sha)
        result = encode_final_assistant(tokenizer, messages, 1_000_000)
        if canonical_json(record) != before: raise RuntimeError("Measurement must not alter review records")
        encoded.append(result); states[state] += 1
        rows.append({"id":record["id"], "category":record["category"], "review_state":state,
                     "input_tokens":len(result["input_ids"]), "prefix_tokens_masked":result["prefix_length"],
                     "final_response_tokens":result["supervised_tokens"]})
    thresholds = (512,1024,2048,4096,8192)
    report = {"version":"consumer_qwen_token_lengths_v1", "recorded_at_utc":datetime.now(timezone.utc).isoformat(),
        "status":"measured_pending_and_approved_candidates_not_training", "model_id":MODEL_ID,"model_revision":MODEL_REVISION,
        "tokenizer_manifest":tokenizer_manifest, "packages":{name:version(name) for name in ("transformers","tokenizers","Jinja2")},
        "input_candidates":{"path":str(args.candidates),"sha256":digest(args.candidates.read_bytes())},
        "source_registry":{"path":str(args.sources),"sha256":registry_sha},
        "measurement_script_sha256":digest(Path(__file__).read_bytes()),
        "mask_helper_sha256":digest((ROOT/"bharat_legal_ai/qwen_pilot_support.py").read_bytes()),
        "summary_helper_sha256":digest((ROOT/"bharat_legal_ai/consumer_training.py").read_bytes()),
        "summary_method":"Arithmetic median; p50/p90 nearest-rank quantiles; complete inputs without truncation",
        "GPU_fixture_boundary_calibration_passed":True,"review_states":dict(states), "summary":token_summary(encoded),
        "examples_exceeding_context":{str(limit):sum(row["input_tokens"]>limit for row in rows) for limit in thresholds},
        "rows":rows, "training_performed":False,"review_approvals_created":0,"messages_exported":False,
        "torch_imported": "torch" in sys.modules,
        "limitations":["Counts are complete prompts and answers, not a model fit or quality result.",
                       "Pending rows remain ineligible; measurement does not approve answers or reuse terms.",
                       "No GPU-memory or long-context speed conclusion follows from token counts."]}
    if report["torch_imported"]: raise RuntimeError("This tool must remain Torch-free")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as handle: json.dump(report,handle,indent=2);handle.write("\n")
    print(json.dumps({key:report[key] for key in ("status","review_states","summary","examples_exceeding_context","training_performed","torch_imported")},indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
