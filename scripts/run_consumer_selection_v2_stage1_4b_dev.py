#!/usr/bin/env python3
"""Run Stage 1: matched Publisher Qwen/Qwen3.5-4B zero-shot DEV baseline under v2 SelectionPlanJSON.

Reads ONLY the 17 DEV source-only inputs (zero gold answers, zero reserved sets).
Runs greedy decoding constrained by SelectionPlanJSON + JSONLogitsProcessor, verifies
chat EOS (248046) and exact UTF-8 byte-offset replay, and writes an immutable receipt.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import random
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_comparison import completion_record, decode_json, generation_settings
from bharat_legal_ai.consumer_evidence_selection_v2 import (
    PROTOCOL,
    SelectionPlanJSON,
    render_selection_v2,
    selection_messages_v2,
)
from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary, JSONLogitsProcessor
from bharat_legal_ai.consumer_training import MODEL_ID, MODEL_REVISION, ListChatTokenizer, fingerprint


STAGE1_VERSION = "consumer_evidence_selection_v2_stage1_4b_dev_v1"
MAX_NEW_TOKENS = 128
REQUIRED_PACKAGES = (
    "torch", "torchvision", "unsloth", "unsloth_zoo", "transformers",
    "peft", "trl", "accelerate", "tokenizers", "numpy", "Jinja2",
)


def _sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_dev_prompts(path, expected_sha256):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or _sha(path) != expected_sha256:
        raise ValueError("DEV source-only prompts file differs from its witnessed SHA-256")
    payload = decode_json(path.read_bytes())
    if (not isinstance(payload, dict)
            or payload.get("version") != "consumer_selection_v2_dev_source_only_v1"
            or payload.get("reference_answers_included") is not False
            or not isinstance(payload.get("cases"), list)
            or len(payload["cases"]) != 17):
        raise ValueError("Expected exactly 17 source-only DEV cases with no reference answers")
    seen = set()
    for case in payload["cases"]:
        if (not isinstance(case, dict)
                or set(case) != {"id", "category", "task", "source_input", "source_input_sha256"}
                or case["id"] in seen
                or fingerprint(case["source_input"]) != case["source_input_sha256"]):
            raise ValueError("A DEV source-only case has invalid or altered fields")
        seen.add(case["id"])
        selection_messages_v2(case["source_input"])
    return payload


def stage1_generation_settings():
    base = generation_settings()
    return {**base, "max_new_tokens": MAX_NEW_TOKENS}


def _runtime_identity(torch):
    packages = {}
    for name in REQUIRED_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "packages": packages,
        "python": sys.version,
        "cuda": torch.version.cuda,
        "GPU": {
            "name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        },
    }


def run_stage1(prompts_path, expected_sha256, output_dir, *, validate_only=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    payload = load_dev_prompts(prompts_path, expected_sha256)
    settings = stage1_generation_settings()
    cases = payload["cases"]

    report = {
        "version": STAGE1_VERSION,
        "protocol": PROTOCOL,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "validated_only" if validate_only else "started",
        "validate_only": validate_only,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter_loaded": False,
        "existing_adapters_promoted": False,
        "reference_answers_loaded": False,
        "reserved_sets_loaded": False,
        "prompts_sha256": expected_sha256,
        "generation": settings,
        "responses": [],
    }
    if validate_only:
        (output_dir / "stage1_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        print(json.dumps({"status": "validated_only", "cases": len(cases), "protocol": PROTOCOL}), flush=True)
        return report

    # Unsloth must be imported before transformers/peft.
    from unsloth import FastLanguageModel, FastModel
    import numpy as np
    import torch
    from transformers import LogitsProcessorList

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("Stage 1 requires a visible CUDA GPU")
    report["runtime_identity"] = _runtime_identity(torch)

    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    t_load = time.monotonic()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        revision=MODEL_REVISION,
        use_exact_model_name=True,
        text_only=True,
        load_in_4bit=False,
        load_in_16bit=True,
        dtype=None,
        full_finetuning=False,
        use_gradient_checkpointing="unsloth",
        fast_inference=False,
        max_seq_length=settings["max_seq_length"],
        token=False,
        trust_remote_code=False,
    )
    FastModel.for_inference(model)
    model = model.eval()
    vocabulary = ByteLevelVocabulary(tokenizer)
    chat_tokenizer = ListChatTokenizer(tokenizer)
    eos = tokenizer.eos_token_id
    if eos != settings["eos_token_id"]:
        raise RuntimeError(f"Loaded tokenizer eos_token_id={eos} differs from pinned {settings['eos_token_id']}")

    report["model_load_seconds"] = round(time.monotonic() - t_load, 3)
    report["tokenizer_identity"] = {
        "eos_token_id": eos,
        "pad_token_id": tokenizer.pad_token_id,
        "chat_template_sha256": fingerprint(tokenizer.chat_template),
    }

    t_run = time.monotonic()
    for index, case in enumerate(cases, start=1):
        started = time.monotonic()
        source_input = case["source_input"]
        _, passages, _, messages = selection_messages_v2(source_input)
        prompt_ids = chat_tokenizer.apply_chat_template(
            deepcopy(messages),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not 0 < len(prompt_ids) <= settings["max_seq_length"] - settings["max_new_tokens"]:
            raise ValueError(f"Prompt exceeds sequence budget on {case['id']}: {len(prompt_ids)}")

        grammar = SelectionPlanJSON(vocabulary, tuple(passages), len(prompt_ids), eos)
        processor = JSONLogitsProcessor(grammar)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        inputs = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            output = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                do_sample=settings["do_sample"],
                num_beams=settings["num_beams"],
                repetition_penalty=settings["repetition_penalty"],
                max_new_tokens=settings["max_new_tokens"],
                max_time=settings["max_time"],
                eos_token_id=eos,
                pad_token_id=settings["pad_token_id"],
                forced_eos_token_id=settings["forced_eos_token_id"],
                use_cache=settings["use_cache"],
                return_dict_in_generate=True,
                output_scores=False,
                logits_processor=LogitsProcessorList([processor]),
            )
        sequence = output.sequences[0].detach().cpu().tolist()
        gen_ids = sequence[len(prompt_ids):]
        completion = completion_record(gen_ids, eos, settings["max_new_tokens"])
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        display_text = tokenizer.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        delivered, anchors, error = None, [], None
        if completion["complete_chat_eos"]:
            try:
                if not grammar.complete(gen_ids):
                    raise ValueError("Generated token stream violated SelectionPlanJSON DFA")
                delivered, anchors = render_selection_v2(display_text, source_input)
            except ValueError as problem:
                error = str(problem)
        else:
            error = completion["finish_reason"]

        entry = {
            "id": case["id"],
            "category": case["category"],
            "task": case["task"],
            "prompt_tokens": len(prompt_ids),
            "prompt_tokens_sha256": fingerprint(prompt_ids),
            "generated_token_ids": gen_ids,
            "raw_text": raw_text,
            "display_text": display_text,
            "completion": completion,
            "mechanical_pass": delivered is not None,
            "error": error,
            "delivered_answer": delivered,
            "anchors": anchors,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        report["responses"].append(entry)
        (output_dir / f"{case['id']}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        print(
            f"[stage1-4b] {index:2d}/17 {case['id']} eos={completion['complete_chat_eos']} "
            f"mech={delivered is not None} plan={display_text} ({entry['elapsed_seconds']}s)",
            flush=True,
        )

    report["status"] = "completed_17_dev_pending_semantic_review"
    report["elapsed_seconds"] = round(time.monotonic() - t_run, 3)
    report["summary"] = {
        "attempted": len(report["responses"]),
        "chat_eos": sum(bool(r["completion"]["complete_chat_eos"]) for r in report["responses"]),
        "mechanical_pass": sum(bool(r["mechanical_pass"]) for r in report["responses"]),
        "errors": sum(r["error"] is not None for r in report["responses"]),
        "statuses": {
            status: sum((r["delivered_answer"] or {}).get("status") == status for r in report["responses"])
            for status in ("draft", "insufficient_evidence", "outside_collection")
        },
        "abstentions_with_historical_context": sum(
            bool((r["delivered_answer"] or {}).get("historical_context")) for r in report["responses"]
        ),
    }
    (output_dir / "stage1_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print("STAGE1_SUMMARY", json.dumps(report["summary"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompts-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    run_stage1(args.prompts, args.prompts_sha256, args.output, validate_only=args.validate_only)


if __name__ == "__main__":
    main()
