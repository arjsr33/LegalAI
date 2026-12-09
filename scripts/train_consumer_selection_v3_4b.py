#!/usr/bin/env python3
"""Stage 3C: Train Qwen/Qwen3.5-4B LoRA on 90-row v3 SelectionPlanJSON, select strictly on DEV,
then execute paired V6 evaluation (Publisher 4B vs Frozen Best LoRA) + llama.cpp GGUF LoRA parity.

Strict scientific separation:
- Training uses ONLY stage3c_v3_train_90.json (37 approved base + 45 virgin-15 families + 8 outside_collection).
- Checkpoint selection uses ONLY stage3c_v3_dev_17.json + 4 invented sanity fixtures (NEVER V6).
- Once the single best checkpoint is frozen, V6 (18 source-only + 3 aux) runs ONCE for Arm A
  (unadapted Publisher 4B via disable_adapter()) and Arm B (frozen best LoRA) with zero V6 status
  printed to stdout so blinded host grading stays completely clean.
- Optionally converts the frozen best LoRA to GGUF (f16) and runs live llama-server b12810 --lora
  parity on top of the exact pinned Publisher Qwen3.5-4B-Q4_K_M.gguf (SHA-256 25082a7d...) on DEV+sanity.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_comparison import decode_json, generation_settings
from bharat_legal_ai.consumer_evidence_selection_v3 import (
    PROTOCOL,
    SelectionPlanJSON,
    render_selection_v3,
    selection_messages_v3,
    selection_schema_v2,
    serialize_selection_request_v2,
)
from bharat_legal_ai.consumer_selection_v2_training import sanity_fixtures_v2, score_dev_checkpoint
from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary, JSONLogitsProcessor
from bharat_legal_ai.consumer_training import (
    MODEL_ID,
    MODEL_REVISION,
    ListChatTokenizer,
    fingerprint,
    make_scale1_config,
    token_summary,
    weighted_dev_loss,
)
from bharat_legal_ai.qwen_pilot_support import encode_final_assistant


EXPERIMENT_VERSION = "consumer_selection_v3_stage3c_4b_lora_v1"
MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 128
TARGET_MODULES = tuple(
    make_scale1_config(max_seq_length=2048, epochs=1, max_steps=1, max_seconds=120)["target_modules"]
)

# Pinned VPS runtime artifacts for automated quantized serving parity
LLAMA_TAG = "b12810"
LLAMA_ARCHIVE = "llama-b12810-bin-ubuntu-x64.tar.gz"
LLAMA_ARCHIVE_SHA = "63b94be37dcc34cb4933554d4f998e9649841b23da7ffc71d1f66d63762464d7"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{LLAMA_ARCHIVE}"
GGUF_REPO = "lmstudio-community/Qwen3.5-4B-GGUF"
GGUF_REV = "f9f88ac3e234be915e23811a6d28ea287bdb927e"
GGUF_NAME = "Qwen3.5-4B-Q4_K_M.gguf"
GGUF_SHA = "25082a7dd3776cc3c741c6347d3bd04523f05796607b3fbc32fa3a25dfa1418c"
GGUF_URL = f"https://huggingface.co/{GGUF_REPO}/resolve/{GGUF_REV}/{GGUF_NAME}"


def _sha(path):
    with Path(path).open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def _runtime_identity(torch):
    pkgs = {}
    for name in ("torch", "torchvision", "unsloth", "unsloth_zoo", "transformers", "peft", "trl", "accelerate", "tokenizers", "numpy"):
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None
    return {
        "python": sys.version,
        "cuda": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        },
        "packages": pkgs,
    }


def _generation_cfg():
    return {
        **generation_settings(),
        "max_seq_length": MAX_SEQ_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "use_cache": True,
        "enable_thinking": False,
        "eos_token_id": 248046,
        "pad_token_id": 248044,
        "forced_eos_token_id": None,
        "max_time": 120.0,
        "seed": 3407,
    }


def _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, settings, items, *, silent=False):
    import numpy as np
    import torch
    from transformers import LogitsProcessorList

    eos = settings["eos_token_id"]
    seed = settings["seed"]
    results = []
    for idx, item in enumerate(items, start=1):
        started = time.monotonic()
        source_input = item["source_input"]
        _, passages, _, messages = selection_messages_v3(source_input)
        prompt_ids = chat_tokenizer.apply_chat_template(
            deepcopy(messages),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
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
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=settings["max_new_tokens"],
                max_time=settings["max_time"],
                eos_token_id=eos,
                pad_token_id=settings["pad_token_id"],
                forced_eos_token_id=None,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=False,
                logits_processor=LogitsProcessorList([processor]),
            )
        gen_ids = output.sequences[0][len(prompt_ids):].tolist()
        chat_eos = bool(gen_ids and gen_ids[-1] == eos)
        raw_text = tokenizer.decode(
            gen_ids[:-1] if chat_eos else gen_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        mechanical_pass = False
        rendered_answer = None
        spans = []
        err = None
        plan = {}
        try:
            plan = json.loads(raw_text)
            res = render_selection_v3(raw_text, source_input)
            rendered_answer = res["answer"]
            spans = res["verified_spans"]
            mechanical_pass = chat_eos and bool(rendered_answer)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        elapsed = round(time.monotonic() - started, 3)
        results.append({
            "id": item["id"],
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "chat_eos": chat_eos,
            "mechanical_pass": mechanical_pass,
            "raw_text": raw_text,
            "predicted_plan": plan,
            "rendered_answer": rendered_answer,
            "verified_spans_count": len(spans),
            "error": err,
            "elapsed_seconds": elapsed,
        })
        if not silent and idx % 6 == 0:
            print(f"  [eval] progress {idx}/{len(items)}", flush=True)
    return results


def _measure_dev_loss(model, encoded_dev, torch):
    samples = []
    started = time.monotonic()
    with torch.inference_mode():
        for row in encoded_dev:
            batch = {
                key: torch.tensor([row[key]], dtype=torch.long, device="cuda")
                for key in ("input_ids", "attention_mask", "labels")
            }
            loss = float(model(**batch).loss.detach().cpu())
            count = sum(value != -100 for value in row["labels"][1:])
            samples.append((loss, count))
    return {
        "token_weighted_loss": weighted_dev_loss(samples),
        "target_tokens": sum(count for _, count in samples),
        "seconds": round(time.monotonic() - started, 3),
    }


def _lr_multiplier(step, total_steps, warmup_steps, min_ratio=0.1):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_ratio + (1.0 - min_ratio) * cosine


def _run_gguf_export_and_parity(best_adapter_dir: Path, out_dir: Path, dev_rows, sanity_items, best_pytorch_dev, best_pytorch_sanity):
    """Export LoRA to GGUF (f16) and test live llama-server b12810 --lora parity on DEV+sanity."""
    parity_out = {
        "status": "not_run",
        "gguf_lora_path": None,
        "gguf_lora_sha256": None,
        "gguf_lora_bytes": None,
        "llama_tag": LLAMA_TAG,
        "base_gguf_sha256": GGUF_SHA,
        "error": None,
    }
    work = out_dir / "_gguf_parity_work"
    work.mkdir(parents=True, exist_ok=True)
    try:
        # 1. Fetch base model config JSONs (no base weights needed for LoRA GGUF conversion!)
        from huggingface_hub import snapshot_download
        base_cfg_dir = work / "hf_base_cfg"
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=str(base_cfg_dir),
            allow_patterns=["*.json", "tokenizer*", "*.txt"],
        )

        # 2. Clone llama.cpp matching b12810 (fallback to master if tag lacks qwen35 lora converter)
        llama_repo = work / "llama.cpp"
        if llama_repo.exists():
            shutil.rmtree(llama_repo)
        clone_rc = subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", LLAMA_TAG, "https://github.com/ggml-org/llama.cpp.git", str(llama_repo)],
            capture_output=True, text=True,
        )
        if clone_rc.returncode != 0:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_repo)],
                check=True, capture_output=True, text=True,
            )

        # Install gguf python package from llama.cpp/gguf-py if needed
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(llama_repo / "gguf-py")], check=True)

        gguf_lora = out_dir / "bharat_legal_v3_lora_f16.gguf"
        conv_cmd = [
            sys.executable, str(llama_repo / "convert_lora_to_gguf.py"),
            "--base", str(base_cfg_dir),
            "--outtype", "f16",
            "--outfile", str(gguf_lora),
            str(best_adapter_dir),
        ]
        conv = subprocess.run(conv_cmd, capture_output=True, text=True)
        parity_out["convert_returncode"] = conv.returncode
        parity_out["convert_log_tail"] = (conv.stdout + "\n" + conv.stderr)[-2500:]
        if conv.returncode != 0 or not gguf_lora.is_file():
            # Fallback: try latest upstream llama.cpp converter in case b12810 converter predates qwen35 LoRA
            llama_head = work / "llama_head"
            if llama_head.exists():
                shutil.rmtree(llama_head)
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_head)], check=True, capture_output=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(llama_head / "gguf-py")], check=True)
            conv2 = subprocess.run(
                [sys.executable, str(llama_head / "convert_lora_to_gguf.py"), "--base", str(base_cfg_dir), "--outtype", "f16", "--outfile", str(gguf_lora), str(best_adapter_dir)],
                capture_output=True, text=True,
            )
            parity_out["convert_fallback_returncode"] = conv2.returncode
            parity_out["convert_fallback_log_tail"] = (conv2.stdout + "\n" + conv2.stderr)[-2500:]
            if conv2.returncode != 0 or not gguf_lora.is_file():
                parity_out["status"] = "gguf_lora_conversion_failed"
                return parity_out

        parity_out["gguf_lora_path"] = gguf_lora.name
        parity_out["gguf_lora_bytes"] = gguf_lora.stat().st_size
        parity_out["gguf_lora_sha256"] = _sha(gguf_lora)
        print(f"[parity] Converted GGUF LoRA: {gguf_lora.name} ({gguf_lora.stat().st_size} bytes, sha={parity_out['gguf_lora_sha256'][:12]})", flush=True)

        # 3. Download exact pinned llama-b12810 binary + Publisher Qwen3.5-4B-Q4_K_M.gguf (VPS parity!)
        bin_tar = work / LLAMA_ARCHIVE
        if not bin_tar.is_file():
            subprocess.run(["curl", "-fsSL", "-o", str(bin_tar), LLAMA_URL], check=True)
        assert _sha(bin_tar) == LLAMA_ARCHIVE_SHA, "llama-b12810 SHA mismatch"
        bin_dir = work / "llama_bin"
        if bin_dir.exists():
            shutil.rmtree(bin_dir)
        bin_dir.mkdir(parents=True)
        with tarfile.open(bin_tar) as tf:
            tf.extractall(bin_dir)
        llama_server = next(bin_dir.rglob("llama-server"))

        base_gguf = work / GGUF_NAME
        if not base_gguf.is_file():
            subprocess.run(["curl", "-fsSL", "-o", str(base_gguf), GGUF_URL], check=True)
        assert _sha(base_gguf) == GGUF_SHA, "Publisher Qwen3.5-4B-Q4_K_M.gguf SHA mismatch"
        print(f"[parity] Verified llama-server b12810 + Qwen3.5-4B-Q4_K_M.gguf ({GGUF_SHA[:12]})", flush=True)

        # 4. Launch loopback llama-server b12810 with --lora on CPU (exact VPS config!)
        server_log = work / "llama_server.log"
        srv_cmd = [
            str(llama_server),
            "--model", str(base_gguf),
            "--lora", str(gguf_lora),
            "--alias", "qwen3.5-4b-v3-lora",
            "--host", "127.0.0.1",
            "--port", "18081",
            "--ctx-size", "4096",
            "--threads", str(min(8, os.cpu_count() or 4)),
            "--parallel", "1",
            "--gpu-layers", "0",
            "--jinja",
            "--reasoning", "off",
            "--n-predict", "128",
        ]
        log_fh = server_log.open("wb")
        srv = subprocess.Popen(srv_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            ready = False
            for _ in range(90):
                if srv.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=2) as resp:
                        if json.loads(resp.read().decode()).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    time.sleep(1.0)
            if not ready:
                parity_out["status"] = "llama_server_failed_to_start"
                parity_out["server_log_tail"] = server_log.read_text(encoding="utf-8", errors="replace")[-2500:]
                return parity_out

            def query_server(items):
                outs = []
                for item in items:
                    t0 = time.monotonic()
                    src = item["source_input"]
                    _, passages, _, msgs = selection_messages_v3(src)
                    schema = selection_schema_v2(passages)
                    payload = {
                        "model": "qwen3.5-4b-v3-lora",
                        "messages": msgs,
                        "temperature": 0.0,
                        "top_k": 1,
                        "seed": 3407,
                        "max_tokens": 128,
                        "stream": False,
                        "response_format": {"type": "json_schema", "schema": schema},
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    body = serialize_selection_request_v2(payload)
                    req = urllib.request.Request(
                        "http://127.0.0.1:18081/v1/chat/completions",
                        data=body,
                        headers={"Content-Type": "application/json"},
                    )
                    raw_text = ""
                    plan = {"status": "error", "passages": []}
                    rendered_answer = None
                    spans = []
                    err = None
                    finish_reason = None
                    try:
                        with urllib.request.urlopen(req, timeout=180) as resp:
                            data = json.loads(resp.read().decode("utf-8"))
                        choice = data["choices"][0]
                        finish_reason = choice.get("finish_reason")
                        raw_text = choice["message"]["content"]
                        plan = json.loads(raw_text)
                        res = render_selection_v3(raw_text, src)
                        rendered_answer = res["answer"]
                        spans = res["verified_spans"]
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                    outs.append({
                        "id": item["id"],
                        "chat_eos": finish_reason == "stop",
                        "mechanical_pass": (finish_reason == "stop") and bool(rendered_answer),
                        "raw_text": raw_text,
                        "predicted_plan": plan,
                        "rendered_answer": rendered_answer,
                        "verified_spans_count": len(spans),
                        "error": err,
                        "elapsed_seconds": round(time.monotonic() - t0, 3),
                    })
                return outs

            print("[parity] Running DEV17 + 4 sanity through llama-server b12810 (Q4_K_M + --lora)...", flush=True)
            q_dev = query_server(dev_rows)
            q_sanity = query_server(sanity_items)
            q_scores = score_dev_checkpoint(dev_rows, q_dev, q_sanity)

            # Compare directly against PyTorch bf16 best checkpoint on DEV17 + 4 sanity!
            pt_dev_by_id = {r["id"]: r["predicted_plan"] for r in best_pytorch_dev}
            pt_san_by_id = {r["id"]: r["predicted_plan"] for r in best_pytorch_sanity}
            route_matches = sum(1 for r in q_dev if r["predicted_plan"].get("status") == pt_dev_by_id[r["id"]].get("status"))
            exact_matches = sum(1 for r in q_dev if r["predicted_plan"] == pt_dev_by_id[r["id"]])
            san_matches = sum(1 for r in q_sanity if r["predicted_plan"].get("status") == pt_san_by_id[r["id"]].get("status"))
            mean_sec = round(sum(r["elapsed_seconds"] for r in q_dev) / max(1, len(q_dev)), 3)

            parity_out.update({
                "status": "completed",
                "quantized_dev_scores": q_scores,
                "pytorch_vs_gguf_lora_parity": {
                    "dev_route_agreement": f"{route_matches}/{len(q_dev)}",
                    "dev_exact_plan_agreement": f"{exact_matches}/{len(q_dev)}",
                    "sanity_route_agreement": f"{san_matches}/{len(q_sanity)}",
                    "mean_cpu_seconds_per_case": mean_sec,
                },
                "dev_outputs": q_dev,
                "sanity_outputs": q_sanity,
            })
            print(f"[parity] COMPLETE: dev_route_agree={route_matches}/{len(q_dev)} exact={exact_matches}/{len(q_dev)} sanity={san_matches}/{len(q_sanity)} q_score={q_scores['selection_score']:.2f} mean_s={mean_sec}s", flush=True)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
            log_fh.close()
    except Exception as exc:
        parity_out["status"] = "error"
        parity_out["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[parity] ERROR: {parity_out['error']}", flush=True)
    return parity_out


def run_stage3c(args):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = Path(args.train_json)
    dev_path = Path(args.dev_json)
    v6_path = Path(args.v6_prompts)
    aux_path = Path(args.aux_prompts)

    assert _sha(train_path) == args.train_sha256, "Train JSON SHA-256 mismatch"
    assert _sha(dev_path) == args.dev_sha256, "DEV JSON SHA-256 mismatch"
    assert _sha(v6_path) == args.v6_sha256, "V6 prompts SHA-256 mismatch"
    assert _sha(aux_path) == args.aux_sha256, "V6 aux prompts SHA-256 mismatch"

    train_rows = decode_json(train_path.read_bytes())["rows"]
    dev_rows = decode_json(dev_path.read_bytes())["rows"]
    v6_payload = decode_json(v6_path.read_bytes())
    aux_payload = decode_json(aux_path.read_bytes())
    assert v6_payload["reference_answers_included"] is False
    assert len(train_rows) == 90 and len(dev_rows) == 17
    assert len(v6_payload["cases"]) == 18 and len(aux_payload["cases"]) == 3
    sanity_items = sanity_fixtures_v2()

    config = {
        "experiment_version": EXPERIMENT_VERSION,
        "protocol": PROTOCOL,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "train_sha256": args.train_sha256,
        "dev_sha256": args.dev_sha256,
        "v6_sha256": args.v6_sha256,
        "aux_sha256": args.aux_sha256,
        "max_seq_length": MAX_SEQ_LENGTH,
        "seed": args.seed,
        "epochs": args.epochs,
        "eval_epochs": sorted(set(args.eval_epochs)),
        "batch_size": 1,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "min_lr_ratio": 0.1,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_grad_norm": 1.0,
        "rank": args.rank,
        "alpha": args.alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": list(TARGET_MODULES),
        "v6_strictly_blinded_and_excluded_from_selection": True,
    }
    if args.validate_only:
        summary = {"status": "validated_only", "config": config}
        (out_dir / "stage3c_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return

    from unsloth import FastLanguageModel, FastModel
    from unsloth.models._utils import _unsloth_attach_accelerator_scaler
    import numpy as np
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required"
    runtime = _runtime_identity(torch)
    use_bf16 = runtime["bf16_supported"]
    print(f"[stage3c] GPU={runtime['gpu']['name']} ({runtime['gpu']['vram_gb']}GB) bf16={use_bf16} cuda={runtime['cuda']}", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    t_load = time.monotonic()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        revision=MODEL_REVISION,
        use_exact_model_name=True,
        text_only=True,
        load_in_4bit=False,
        load_in_16bit=True,
        dtype=torch.bfloat16 if use_bf16 else None,
        full_finetuning=False,
        use_gradient_checkpointing="unsloth",
        fast_inference=False,
        max_seq_length=MAX_SEQ_LENGTH,
        token=False,
        trust_remote_code=False,
    )
    model = FastModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=list(TARGET_MODULES),
        lora_alpha=args.alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    load_seconds = round(time.monotonic() - t_load, 3)

    chat_tokenizer = ListChatTokenizer(tokenizer)
    vocabulary = ByteLevelVocabulary(tokenizer)
    gen_cfg = _generation_cfg()
    assert tokenizer.eos_token_id == 248046

    encoded = {
        "train": [encode_final_assistant(chat_tokenizer, r["messages"], MAX_SEQ_LENGTH) for r in train_rows],
        "dev": [encode_final_assistant(chat_tokenizer, r["messages"], MAX_SEQ_LENGTH) for r in dev_rows],
    }
    for split, rows_s in (("train", train_rows), ("dev", dev_rows)):
        for row, enc in zip(rows_s, encoded[split], strict=True):
            prefix = enc["prefix_length"]
            resp = enc["input_ids"][prefix:]
            exact = resp[:resp.index(248046) + 1]
            grammar = SelectionPlanJSON(vocabulary, tuple(row["passage_ids"]), prefix, 248046)
            assert grammar.complete(exact), f"Target failed SelectionPlanJSON preflight on {row['id']}"

    print(f"[stage3c] Loaded 4B+LoRA (r={args.rank}, alpha={args.alpha}) in {load_seconds}s | train_rows=90 dev_rows=17", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in params)
    total_count = sum(p.numel() for p in model.parameters())
    steps_per_epoch = math.ceil(len(encoded["train"]) / args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_multiplier(step, total_opt_steps, warmup_steps, min_ratio=0.1),
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0, enabled=(not use_bf16))
    if not use_bf16:
        _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)

    report = {
        "version": EXPERIMENT_VERSION,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "runtime_identity": runtime,
        "parameters": {"total": total_count, "trainable": trainable_count},
        "epoch_train_logs": [],
        "evaluations": [],
        "best_checkpoint": None,
    }
    best_entry = None

    def run_dev_eval(epoch_num, opt_step, save_adapter=True):
        nonlocal best_entry
        FastModel.for_inference(model)
        model.eval()
        t_ev = time.monotonic()
        dev_loss = _measure_dev_loss(model, encoded["dev"], torch)
        dev_outputs = _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, dev_rows, silent=True)
        sanity_outputs = _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, sanity_items, silent=True)
        scores = score_dev_checkpoint(dev_rows, dev_outputs, sanity_outputs)
        eval_seconds = round(time.monotonic() - t_ev, 3)

        adapter_rel, adapter_sha = None, None
        if save_adapter:
            adapter_dir = out_dir / f"adapter-epoch-{epoch_num}"
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            adapter_dir.mkdir(parents=True)
            model.save_pretrained(adapter_dir, safe_serialization=True)
            adapter_rel = adapter_dir.name
            adapter_sha = _sha(adapter_dir / "adapter_model.safetensors")

        entry = {
            "epoch": epoch_num,
            "optimizer_step": opt_step,
            "eval_seconds": eval_seconds,
            "dev_loss_diagnostic": dev_loss,
            "scores": scores,
            "adapter_dir": adapter_rel,
            "adapter_sha256": adapter_sha,
            "dev_outputs": dev_outputs,
            "sanity_outputs": sanity_outputs,
        }
        report["evaluations"].append(entry)
        (out_dir / f"eval_epoch_{epoch_num}.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        p = scores["generated_dev_proxy"]
        s = scores["sanity_fixtures"]
        m = scores["mechanical"]
        print(
            f"[stage3c-eval] epoch={epoch_num} step={opt_step:3d} "
            f"mech={m['mechanical_pass']}/{m['total']} eos={m['chat_eos']}/{m['total']} "
            f"route={p['route_exact']}/17 (draft={p['draft_route_exact']}/14, abst={p['abst_route_exact']}/3 ctx={p['abst_with_context']}/3) "
            f"gold_cov={p['draft_all_gold_covered']}/14 exact={p['draft_exact_set']}/14 f1={p['draft_mean_f1']:.3f} "
            f"sanity_out={s['outside_collection_pass']}/{s['outside_collection_total']} adv={s['adversarial_pass']}/{s['adversarial_total']} "
            f"dev_loss={dev_loss['token_weighted_loss']:.4f} score={scores['selection_score']:.2f} ({eval_seconds}s)",
            flush=True,
        )
        if save_adapter and (
            best_entry is None
            or scores["selection_score"] > best_entry["scores"]["selection_score"]
            or (
                scores["selection_score"] == best_entry["scores"]["selection_score"]
                and dev_loss["token_weighted_loss"] < best_entry["dev_loss_diagnostic"]["token_weighted_loss"]
            )
        ):
            best_entry = entry
            report["best_checkpoint"] = {
                "epoch": epoch_num,
                "optimizer_step": opt_step,
                "adapter_dir": adapter_rel,
                "adapter_sha256": adapter_sha,
                "selection_score": scores["selection_score"],
                "dev_loss_diagnostic": dev_loss["token_weighted_loss"],
                "scores": scores,
            }
        FastModel.for_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
        if not use_bf16:
            _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)
        torch.cuda.empty_cache()
        model.train()

    # Epoch 0 base parity on DEV17
    run_dev_eval(0, 0, save_adapter=False)

    FastModel.for_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    if not use_bf16:
        _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)
    model.train()

    opt_step = 0
    rng = random.Random(args.seed)
    train_indices = list(range(len(encoded["train"])))

    for epoch in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        order = list(train_indices)
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum, ep_tokens = 0.0, 0
        grad_norms = []
        for idx_pos, row_idx in enumerate(order, start=1):
            row = encoded["train"][row_idx]
            batch = {key: torch.tensor([row[key]], dtype=torch.long, device="cuda") for key in ("input_ids", "attention_mask", "labels")}
            target_tokens = sum(v != -100 for v in row["labels"][1:])
            is_last = (idx_pos % args.grad_accum == 0) or (idx_pos == len(order))
            group_size = args.grad_accum if (idx_pos <= (len(order) // args.grad_accum) * args.grad_accum) else (len(order) % args.grad_accum)
            raw_loss = model(**batch).loss
            assert torch.isfinite(raw_loss), f"Non-finite loss at epoch={epoch} pos={idx_pos}"
            scaler.scale(raw_loss / float(group_size)).backward()
            ep_loss_sum += float(raw_loss.detach().cpu()) * target_tokens
            ep_tokens += target_tokens
            if is_last:
                scaler.unscale_(optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).detach().cpu())
                assert math.isfinite(gnorm), f"Non-finite grad norm at epoch={epoch} step={opt_step + 1}"
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                grad_norms.append(round(gnorm, 4))
        ep_loss = round(ep_loss_sum / max(1, ep_tokens), 6)
        ep_sec = round(time.monotonic() - t_ep, 3)
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_log = {
            "epoch": epoch,
            "optimizer_step": opt_step,
            "train_token_weighted_loss": ep_loss,
            "lr_end": cur_lr,
            "mean_grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
            "max_grad_norm": max(grad_norms) if grad_norms else 0.0,
            "seconds": ep_sec,
        }
        report["epoch_train_logs"].append(ep_log)
        print(f"[stage3c-train] epoch={epoch}/{args.epochs} step={opt_step:3d}/{total_opt_steps} loss={ep_loss:.4f} lr={cur_lr:.2e} gnorm={ep_log['mean_grad_norm']:.3f} ({ep_sec}s)", flush=True)
        if epoch in config["eval_epochs"] or epoch == args.epochs:
            run_dev_eval(epoch, opt_step, save_adapter=True)

    assert best_entry is not None
    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    report["status"] = "completed"
    (out_dir / "stage3c_full_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compact = {k: v for k, v in report.items() if k != "evaluations"}
    compact["evaluation_summary"] = [
        {k: e[k] for k in ("epoch", "optimizer_step", "adapter_dir", "adapter_sha256", "dev_loss_diagnostic", "scores")}
        for e in report["evaluations"]
    ]
    (out_dir / "stage3c_summary.json").write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    best_dir = out_dir / best_entry["adapter_dir"]
    print(f"[stage3c] Frozen best DEV checkpoint: {best_dir.name} (sha={best_entry['adapter_sha256'][:12]}, score={best_entry['scores']['selection_score']:.2f})", flush=True)

    # --- STEP B: Paired V6 Evaluation (STRICTLY SILENT ON STATUSES FOR HOST BLINDING!) ---
    print("[v6] Loading frozen best DEV adapter onto Publisher 4B for paired V6 evaluation (statuses withheld for strict host blinding)...", flush=True)
    # Reload exact saved best adapter weights to guarantee byte-identical inference with frozen artifact
    from safetensors.torch import load_file
    FastModel.for_inference(model)
    model.eval()
    # Arm A: unadapted Publisher 4B (disable_adapter)
    with model.disable_adapter():
        base_v6 = _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, v6_payload["cases"], silent=True)
        base_aux = _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, aux_payload["cases"], silent=True)
    print(f"[v6] Arm A complete: 18 V6 + 3 aux (mech={sum(r['mechanical_pass'] for r in base_v6)}/18)", flush=True)

    # Restore exact saved best adapter weights into PEFT model before Arm B
    from peft import set_peft_model_state_dict
    best_sd = load_file(str(best_dir / "adapter_model.safetensors"), device="cuda")
    incompatible = set_peft_model_state_dict(model, best_sd)
    assert not incompatible.unexpected_keys, f"Unexpected LoRA keys: {incompatible.unexpected_keys[:5]}"
    print(f"[v6] Restored {len(best_sd)} exact tensors from {best_dir.name} via set_peft_model_state_dict for Arm B...", flush=True)

    cand_v6 = _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, v6_payload["cases"], silent=True)
    cand_aux = _evaluate_generation_v3(model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, aux_payload["cases"], silent=True)
    print(f"[v6] Arm B complete: 18 V6 + 3 aux (mech={sum(r['mechanical_pass'] for r in cand_v6)}/18)", flush=True)

    v6_report = {
        "version": "v6_paired_gate_raw_v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "candidate_label": f"stage3c_v3_{best_dir.name}",
        "candidate_adapter_sha256": best_entry["adapter_sha256"],
        "v6_prompts_sha256": args.v6_sha256,
        "aux_prompts_sha256": args.aux_sha256,
        "runtime_identity": runtime,
        "generation": gen_cfg,
        "arms_used_same_prompts_and_decoder": True,
        "fitting_performed_on_v6": False,
        "arms": {
            "base": {"v6": base_v6, "aux_outside": base_aux},
            "candidate": {"v6": cand_v6, "aux_outside": cand_aux},
        },
    }
    (out_dir / "v6_paired_raw_results.json").write_text(json.dumps(v6_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Free GPU VRAM before CPU llama.cpp parity check
    del model
    torch.cuda.empty_cache()

    # --- STEP C: Automatic GGUF LoRA Export + live llama-server b12810 --lora parity on DEV+sanity ---
    if not args.skip_gguf_parity:
        parity = _run_gguf_export_and_parity(
            best_dir, out_dir, dev_rows, sanity_items,
            best_entry["dev_outputs"], best_entry["sanity_outputs"],
        )
        (out_dir / "llama_cpp_parity_report.json").write_text(json.dumps(parity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Clean up large temporary base GGUF download so result zip stays clean/compact
        tmp_work = out_dir / "_gguf_parity_work"
        if tmp_work.exists():
            shutil.rmtree(tmp_work, ignore_errors=True)

    print("STAGE3C_V6_GGUF_ALL_DONE", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-json", required=True)
    p.add_argument("--train-sha256", required=True)
    p.add_argument("--dev-json", required=True)
    p.add_argument("--dev-sha256", required=True)
    p.add_argument("--v6-prompts", required=True)
    p.add_argument("--v6-sha256", required=True)
    p.add_argument("--aux-prompts", required=True)
    p.add_argument("--aux-sha256", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--eval-epochs", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7])
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--skip-gguf-parity", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_stage3c(parse_args())
