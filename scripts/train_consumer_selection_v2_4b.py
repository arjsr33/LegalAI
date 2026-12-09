#!/usr/bin/env python3
"""Stage 3: Train Qwen/Qwen3.5-4B LoRA on approved 37-row SelectionPlanJSON and select by generated DEV quality.

Design principles (addressing all audited defects from prior 2B/prose fits):
1. Same prompt, passage inventory, SelectionPlanJSON DFA, and deterministic renderer at train and eval time.
2. Stable low-variance optimization: grad_accum=4, linear warmup (10%) + cosine decay, lr=8e-5, weight_decay=0.01,
   max_grad_norm=1.0, native bfloat16 on L4/A100 (auto-fallback to fp16/fp32 scaler on T4).
3. Evaluates ACTUAL greedy SelectionPlanJSON generation on all 17 DEV cases + 4 invented sanity fixtures at
   Epoch 0 (base parity) and every target epoch (2..epochs), saving EVERY evaluated epoch adapter so the best
   checkpoint is selected by generated DEV quality (and audited manually) rather than raw token loss.
4. Zero reserved sets (V2/V3/V4) touched. Keeps both existing historical adapters untouched and unpromoted.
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
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_comparison import generation_settings
from bharat_legal_ai.consumer_evidence_selection_v2 import (
    PROTOCOL,
    SelectionPlanJSON,
    render_selection_v2,
    selection_messages_v2,
)
from bharat_legal_ai.consumer_selection_v2_training import (
    DATASET_VERSION,
    EXPECTED_SOURCE_SHA256,
    build_selection_v2_dataset,
    sanity_fixtures_v2,
    score_dev_checkpoint,
)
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

TARGET_MODULES = tuple(
    make_scale1_config(max_seq_length=2048, epochs=1, max_steps=1, max_seconds=120)["target_modules"]
)
from bharat_legal_ai.qwen_pilot_support import encode_final_assistant
from bharat_legal_ai.sft_runtime import load_training_bundle


EXPERIMENT_VERSION = "consumer_selection_v2_4b_lora_stage3_v1"
MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 128


def _sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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


def _evaluate_generation(model, tokenizer, vocabulary, chat_tokenizer, settings, items, *, label):
    import numpy as np
    import torch
    from transformers import LogitsProcessorList

    eos = settings["eos_token_id"]
    seed = settings["seed"]
    results = []
    for index, item in enumerate(items, start=1):
        started = time.monotonic()
        source_input = item["source_input"]
        _, passages, _, messages = selection_messages_v2(source_input)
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
        rendered = None
        spans = []
        err = None
        plan = {}
        try:
            plan = json.loads(raw_text)
            rendered, spans = render_selection_v2(raw_text, source_input)
            mechanical_pass = chat_eos and bool(rendered)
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
            "rendered_answer": rendered,
            "verified_spans_count": len(spans),
            "error": err,
            "elapsed_seconds": elapsed,
        })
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


def run_stage3(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_training_bundle(Path(args.bundle), expected_sha256=EXPECTED_SOURCE_SHA256)
    dataset = build_selection_v2_dataset(
        bundle, include_outside_collection=args.include_outside_collection,
    )
    sanity_items = sanity_fixtures_v2()

    config = {
        "experiment_version": args.experiment_version,
        "protocol": PROTOCOL,
        "dataset_version": dataset["version"],
        "dataset_sha256": dataset["dataset_sha256"],
        "train_count": dataset["train_count"],
        "include_outside_collection": bool(args.include_outside_collection),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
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
        "reserved_sets_included": False,
        "existing_adapters_promoted": False,
    }
    if args.validate_only:
        summary = {"status": "validated_only", "config": config}
        (output / "stage3_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    # Unsloth must be imported before transformers/peft.
    from unsloth import FastLanguageModel, FastModel
    from unsloth.models._utils import _unsloth_attach_accelerator_scaler
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 3 requires a CUDA GPU")

    runtime = _runtime_identity(torch)
    use_bf16 = runtime["bf16_supported"]
    print(f"[stage3] GPU={runtime['gpu']['name']} ({runtime['gpu']['vram_gb']}GB) bf16={use_bf16} cuda={runtime['cuda']}", flush=True)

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
    if tokenizer.eos_token_id != gen_cfg["eos_token_id"]:
        raise RuntimeError(f"Unexpected eos_token_id={tokenizer.eos_token_id}")

    encoded = {
        split: [encode_final_assistant(chat_tokenizer, row["messages"], MAX_SEQ_LENGTH) for row in dataset[split]]
        for split in ("train", "dev")
    }
    # Verify every supervised target completes SelectionPlanJSON through chat EOS.
    for split in ("train", "dev"):
        for row, enc in zip(dataset[split], encoded[split], strict=True):
            prefix = enc["prefix_length"]
            resp = enc["input_ids"][prefix:]
            exact = resp[:resp.index(gen_cfg["eos_token_id"]) + 1]
            grammar = SelectionPlanJSON(vocabulary, tuple(row["passage_ids"]), prefix, gen_cfg["eos_token_id"])
            if not grammar.complete(exact):
                raise RuntimeError(f"Target failed SelectionPlanJSON preflight on {row['id']}")
    tokenized_sha = fingerprint({
        split: [{"id": row["id"], "input_ids": enc["input_ids"], "labels": enc["labels"]}
                for row, enc in zip(dataset[split], encoded[split], strict=True)]
        for split in ("train", "dev")
    })
    print(f"[stage3] Loaded 4B+LoRA in {load_seconds}s | train_tokens={token_summary(encoded['train'])['total_shifted_target_tokens']} dev_tokens={token_summary(encoded['dev'])['total_shifted_target_tokens']} sha={tokenized_sha[:12]}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in params)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"[stage3] Trainable params: {trainable_count:,} / {total_count:,} ({100*trainable_count/total_count:.3f}%)", flush=True)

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
        "tokenized_data_sha256": tokenized_sha,
        "token_summary": {split: token_summary(encoded[split]) for split in ("train", "dev")},
        "parameters": {
            "total": total_count,
            "trainable": trainable_count,
            "tensor_dtypes": dict(Counter(str(p.dtype) for p in model.parameters())),
        },
        "optimization_schedule": {
            "steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_opt_steps,
            "warmup_steps": warmup_steps,
        },
        "epoch_train_logs": [],
        "evaluations": [],
        "best_checkpoint": None,
    }

    best_entry = None

    def run_eval(epoch_num, opt_step, save_adapter=True):
        nonlocal best_entry
        FastModel.for_inference(model)
        model.eval()
        t_ev = time.monotonic()
        dev_loss = _measure_dev_loss(model, encoded["dev"], torch)
        dev_outputs = _evaluate_generation(
            model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, dataset["dev"], label=f"ep{epoch_num}-dev",
        )
        sanity_outputs = _evaluate_generation(
            model, tokenizer, vocabulary, chat_tokenizer, gen_cfg, sanity_items, label=f"ep{epoch_num}-sanity",
        )
        scores = score_dev_checkpoint(dataset["dev"], dev_outputs, sanity_outputs)
        eval_seconds = round(time.monotonic() - t_ev, 3)

        adapter_rel = None
        adapter_sha = None
        if save_adapter:
            adapter_dir = output / f"adapter-epoch-{epoch_num}"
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
        (output / f"eval_epoch_{epoch_num}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )

        p = scores["generated_dev_proxy"]
        s = scores["sanity_fixtures"]
        m = scores["mechanical"]
        print(
            f"[stage3-eval] epoch={epoch_num} step={opt_step:3d} "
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
                "answer_quality_accepted": False,
            }
        FastModel.for_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
        if not use_bf16:
            _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)
        torch.cuda.empty_cache()
        model.train()

    # Epoch 0 base parity evaluation (no adapter saved)
    run_eval(0, 0, save_adapter=False)

    # Training loop with deterministic per-epoch shuffling & gradient accumulation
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
        ep_loss_sum = 0.0
        ep_tokens = 0
        grad_norms = []
        accum_count = 0

        for idx_pos, row_idx in enumerate(order, start=1):
            row = encoded["train"][row_idx]
            batch = {
                key: torch.tensor([row[key]], dtype=torch.long, device="cuda")
                for key in ("input_ids", "attention_mask", "labels")
            }
            target_tokens = sum(value != -100 for value in row["labels"][1:])
            is_last_in_group = (idx_pos % args.grad_accum == 0) or (idx_pos == len(order))
            group_size = (
                args.grad_accum
                if (idx_pos <= (len(order) // args.grad_accum) * args.grad_accum)
                else (len(order) % args.grad_accum)
            )
            out = model(**batch)
            raw_loss = out.loss
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} pos={idx_pos}")
            scaler.scale(raw_loss / float(group_size)).backward()
            ep_loss_sum += float(raw_loss.detach().cpu()) * target_tokens
            ep_tokens += target_tokens
            accum_count += 1

            if is_last_in_group:
                scaler.unscale_(optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).detach().cpu())
                if not math.isfinite(gnorm):
                    raise RuntimeError(f"Non-finite grad norm at epoch={epoch} step={opt_step + 1}")
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                grad_norms.append(round(gnorm, 4))
                accum_count = 0

        ep_loss = round(ep_loss_sum / max(1, ep_tokens), 6)
        ep_sec = round(time.monotonic() - t_ep, 3)
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_log = {
            "epoch": epoch,
            "optimizer_step": opt_step,
            "train_token_weighted_loss": ep_loss,
            "train_target_tokens": ep_tokens,
            "lr_end": cur_lr,
            "mean_grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
            "max_grad_norm": max(grad_norms) if grad_norms else 0.0,
            "seconds": ep_sec,
        }
        report["epoch_train_logs"].append(ep_log)
        print(
            f"[stage3-train] epoch={epoch}/{args.epochs} step={opt_step:3d}/{total_opt_steps} "
            f"loss={ep_loss:.4f} lr={cur_lr:.2e} gnorm_mean={ep_log['mean_grad_norm']:.3f} ({ep_sec}s)",
            flush=True,
        )
        if epoch in config["eval_epochs"] or epoch == args.epochs:
            run_eval(epoch, opt_step, save_adapter=True)

    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    report["status"] = "completed"
    # Save compact summary (without repeating full rendered answers) + full report
    (output / "stage3_full_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    compact = {
        k: v for k, v in report.items() if k != "evaluations"
    }
    compact["evaluation_summary"] = [
        {
            "epoch": e["epoch"],
            "optimizer_step": e["optimizer_step"],
            "adapter_dir": e["adapter_dir"],
            "adapter_sha256": e["adapter_sha256"],
            "dev_loss_diagnostic": e["dev_loss_diagnostic"],
            "scores": e["scores"],
        }
        for e in report["evaluations"]
    ]
    (output / "stage3_summary.json").write_text(
        json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print("STAGE3_DONE", json.dumps({
        "best_checkpoint": report["best_checkpoint"],
        "peak_vram_gb": report["peak_vram_gb"],
    }), flush=True)
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Stage 3: Qwen3.5-4B LoRA training on SelectionPlanJSON")
    p.add_argument("--bundle", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--eval-epochs", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--include-outside-collection", action="store_true")
    p.add_argument("--experiment-version", default=EXPERIMENT_VERSION)
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_stage3(parse_args())
