#!/usr/bin/env python3
"""Three-step nonlegal Qwen LoRA diagnostic; requires a disposable CUDA notebook.

This script never consumes consumer data or promotes an artifact to the website.
It tests finite scaled gradients, adapter updates and full optimizer-state resume.
Install the separately pinned notebook recipe first; the local .venv is untouched.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

if "encode_final_assistant" not in globals():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bharat_legal_ai.qwen_pilot_support import diagnostic_fixture, encode_final_assistant

PILOT_CONFIG = {
    "version": "consumer_qwen_gpu_pilot_v1",
    "model_id": "Qwen/Qwen3.5-4B",
    "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "max_seq_length": 512, "rank": 8, "alpha": 16,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 0.0001, "total_steps": 3, "checkpoint_step": 2,
    "seed": 3407, "grad_scaler_init_scale": 256,
    "diagnostic_only": True, "consumer_training_performed": False,
    "load_in_4bit": False, "text_only": True,
}


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_pilot(output, config=None):
    # Unsloth must patch before Transformers/PEFT are imported.
    from unsloth import FastLanguageModel, FastModel
    from unsloth.models._utils import _unsloth_attach_accelerator_scaler
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    config = dict(PILOT_CONFIG if config is None else config)
    if config != PILOT_CONFIG:
        raise ValueError("Changed pilot settings require a separately documented experiment version")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Use one visible CUDA GPU for this bounded diagnostic")
    output = Path(output)
    allowed = [Path("/content"), Path("/kaggle/working")]
    if not any(output.resolve().is_relative_to(path) and output.resolve() != path for path in allowed):
        raise ValueError("Write pilot output only in a notebook's disposable working directory")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    fixture = diagnostic_fixture()
    fixture_sha = hashlib.sha256(_json_bytes(fixture)).hexdigest()
    report = {"version": config["version"], "status": "started", "config": config,
              "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
              "fixture_sha256": fixture_sha, "fixture_examples": len(fixture),
              "consumer_training_performed": False, "promoted_to_website": False,
              "optimizer_steps_completed": 0, "steps": [],
              "packages": {name: version(name) for name in ("torch", "unsloth", "unsloth_zoo", "transformers", "peft", "trl", "accelerate")},
              "GPU": {"name": torch.cuda.get_device_name(0),
                      "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                      "compute_capability": list(torch.cuda.get_device_capability(0))},
              "limits": ["Nonlegal diagnostic, not consumer SFT or legal-answer evaluation.",
                         "Three tiny steps do not estimate full-length training speed or useful-answer quality.",
                         "Successful resume is checked on the same runtime, not a cross-provider migration."]}
    _write_json(output / "run_config.json", config)
    _write_json(output / "fixture.json", fixture)

    def progress(stage):
        report["stage"] = stage
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        _write_json(output / "pilot_report.json", report)
        print(json.dumps({"stage": stage, "elapsed_seconds": report["elapsed_seconds"]}), flush=True)

    def state_hash(value):
        hasher = hashlib.sha256()
        def visit(item):
            if torch.is_tensor(item):
                tensor = item.detach().cpu().contiguous()
                hasher.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
                hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
            elif isinstance(item, dict):
                for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                    hasher.update(str((type(key).__name__, key)).encode()); visit(item[key])
            elif isinstance(item, (tuple, list)):
                hasher.update(type(item).__name__.encode())
                for element in item: visit(element)
            else:
                hasher.update(_json_bytes(item))
        visit(value)
        return hasher.hexdigest()

    def trainable(model):
        result = {name: param for name, param in model.named_parameters() if param.requires_grad}
        if not result or any("lora_" not in name for name in result):
            raise RuntimeError("Only identified LoRA adapter parameters may be trainable")
        if any(param.dtype != torch.float32 for param in result.values()):
            raise RuntimeError("The T4 scaled diagnostic requires FP32 trainable adapters")
        return result

    def new_training_state():
        random.seed(config["seed"]); np.random.seed(config["seed"])
        torch.manual_seed(config["seed"]); torch.cuda.manual_seed_all(config["seed"])
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config["model_id"], revision=config["model_revision"],
            use_exact_model_name=True, text_only=True, load_in_4bit=False,
            load_in_16bit=True, dtype=None, full_finetuning=False,
            use_gradient_checkpointing="unsloth", fast_inference=False,
            max_seq_length=config["max_seq_length"], token=False, trust_remote_code=False)
        model = FastModel.get_peft_model(
            model, r=config["rank"], target_modules=config["target_modules"],
            lora_alpha=config["alpha"], lora_dropout=0, bias="none",
            use_gradient_checkpointing="unsloth", random_state=config["seed"])
        FastModel.for_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
        params = trainable(model)
        optimizer = torch.optim.AdamW(list(params.values()), lr=config["learning_rate"], weight_decay=0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / config["total_steps"]))
        scaler = torch.amp.GradScaler("cuda", init_scale=config["grad_scaler_init_scale"])
        # Unsloth fused CE precomputes gradients in forward and must know the scale.
        _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)
        encoded = [encode_final_assistant(tokenizer, row["messages"], config["max_seq_length"]) for row in fixture]
        return model, tokenizer, params, optimizer, scheduler, scaler, encoded

    def one_step(model, params, optimizer, scheduler, scaler, encoded, step):
        torch.cuda.synchronize(); began = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        row = encoded[step % len(encoded)]
        batch = {key: torch.tensor([row[key]], dtype=torch.long, device="cuda")
                 for key in ("input_ids", "attention_mask", "labels")}
        before = state_hash(params)
        loss = model(**batch).loss  # Deliberately no FP16/BF16 autocast on a T4.
        if not torch.isfinite(loss).item(): raise RuntimeError("Nonfinite diagnostic loss")
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        gradients = [param.grad for param in params.values() if param.grad is not None]
        if not gradients or any(not torch.isfinite(grad).all().item() for grad in gradients):
            raise RuntimeError("Missing or nonfinite adapter gradients")
        if not any(torch.count_nonzero(grad).item() for grad in gradients):
            raise RuntimeError("All adapter gradients are zero")
        grad_norm = torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=1.0)
        if not torch.isfinite(grad_norm).item(): raise RuntimeError("Nonfinite gradient norm")
        lr_before = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer); scaler.update(); scheduler.step()
        after = state_hash(params)
        if before == after: raise RuntimeError("Optimizer step did not change adapter weights")
        torch.cuda.synchronize()
        result = {"step": step + 1, "loss": float(loss.detach().cpu()),
                  "gradient_norm_before_clipping": float(grad_norm.detach().cpu()),
                  "learning_rate_used": lr_before, "scale_after_update": scaler.get_scale(),
                  "adapter_before_sha256": before, "adapter_after_sha256": after,
                  "input_tokens": len(row["input_ids"]), "supervised_tokens": row["supervised_tokens"],
                  "seconds_including_checks": round(time.monotonic() - began, 3)}
        del loss, batch, gradients
        return result

    def rng_state():
        state = np.random.get_state()
        return {"python": random.getstate(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
                "numpy": {"name": state[0], "keys": state[1].tolist(), "pos": state[2],
                          "has_gauss": state[3], "cached_gaussian": state[4]}}

    try:
        progress("loading_pinned_text_model")
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer, params, optimizer, scheduler, scaler, encoded = new_training_state()
        report["parameter_dtypes"] = dict(Counter(str(p.dtype) for p in model.parameters()))
        report["total_parameters"] = sum(p.numel() for p in model.parameters())
        report["trainable_parameters"] = sum(p.numel() for p in params.values())
        report["trainable_parameter_names"] = list(params)
        report["encoded_fixture"] = [{"id": fixture[i]["id"], "tokens": len(row["input_ids"]),
                                     "prefix_tokens_masked": row["prefix_length"],
                                     "final_response_tokens": row["supervised_tokens"]} for i, row in enumerate(encoded)]
        initial_hash = state_hash(params)
        progress("training_two_diagnostic_steps")
        for step in range(config["checkpoint_step"]):
            result = one_step(model, params, optimizer, scheduler, scaler, encoded, step)
            report["steps"].append(result); report["optimizer_steps_completed"] = step + 1
            progress("completed_step_" + str(step + 1))
        checkpoint = output / "checkpoint-2"; checkpoint.mkdir()
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        optimizer.zero_grad(set_to_none=True)
        saved_hashes = {"adapter": state_hash(params), "optimizer": state_hash(optimizer.state_dict()),
                        "scheduler": state_hash(scheduler.state_dict()), "scaler": state_hash(scaler.state_dict())}
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")
        torch.save(scaler.state_dict(), checkpoint / "scaler.pt")
        saved_rng = rng_state(); torch.save(saved_rng, checkpoint / "rng_state.pt")
        saved_hashes["rng"] = state_hash(saved_rng)
        _write_json(checkpoint / "trainer_state.json", {"global_step": 2, "training_loop": "manual_pytorch_diagnostic_v1",
                    "config_sha256": hashlib.sha256(_json_bytes(config)).hexdigest(), "fixture_sha256": fixture_sha,
                    "state_sha256": saved_hashes, "total_planned_steps": 3})
        del model, tokenizer, params, optimizer, scheduler, scaler, encoded, saved_rng
        gc.collect(); torch.cuda.empty_cache()
        progress("recreating_model_for_full_state_resume")
        model, tokenizer, params, optimizer, scheduler, scaler, encoded = new_training_state()
        status = set_peft_model_state_dict(model, load_file(str(checkpoint / "adapter_model.safetensors")), adapter_name="default")
        if status.unexpected_keys: raise RuntimeError("Unexpected adapter keys while resuming")
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cuda", weights_only=True))
        scheduler.load_state_dict(torch.load(checkpoint / "scheduler.pt", weights_only=True))
        scaler.load_state_dict(torch.load(checkpoint / "scaler.pt", weights_only=True))
        state = torch.load(checkpoint / "rng_state.pt", weights_only=True)
        random.setstate(state["python"]); torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state_all(state["cuda"])
        ns = state["numpy"]; np.random.set_state((ns["name"], np.array(ns["keys"], dtype=np.uint32), ns["pos"], ns["has_gauss"], ns["cached_gaussian"]))
        restored_hashes = {"adapter": state_hash(params), "optimizer": state_hash(optimizer.state_dict()),
                           "scheduler": state_hash(scheduler.state_dict()), "scaler": state_hash(scaler.state_dict()),
                           "rng": state_hash(rng_state())}
        if restored_hashes != saved_hashes: raise RuntimeError("Checkpoint state differs before resumed optimizer step")
        report["resume_state_hashes"] = restored_hashes
        report["resume_state_verified_before_step"] = True
        report["steps"].append(one_step(model, params, optimizer, scheduler, scaler, encoded, 2))
        report["optimizer_steps_completed"] = 3
        report["adapter_changed_from_initial"] = state_hash(params) != initial_hash
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report["checkpoint_files"] = [{"path": str(path.relative_to(output)), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(checkpoint.iterdir()) if path.is_file()]
        report["status"] = "passed_nonlegal_optimizer_and_resume_diagnostic"
        progress("completed")
        return report
    except Exception as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)[:2000]
        progress("failed_" + report.get("stage", "unknown"))
        raise


if __name__ == "__main__":
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_pilot(Path("/content/bharat-legal-ai-pilot") / stamp)
