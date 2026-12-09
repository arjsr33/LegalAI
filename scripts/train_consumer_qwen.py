#!/usr/bin/env python3
"""Bounded approved-data Qwen consumer LoRA runner; implementation not GPU-validated.

Validate-only is Torch-free. Actual fitting requires the separately pinned free
T4 environment and writes only to /content or /kaggle/working. It never imports
final evaluation, approves answers, changes model registries or deploys a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bharat_legal_ai.consumer_training import (
    PACKAGES, ListChatTokenizer, TrainingContractError, fingerprint, iteration_plan, resume_position,
    should_stop, token_summary, validate_config, weighted_dev_loss,
)
from bharat_legal_ai.qwen_pilot_support import encode_final_assistant
from bharat_legal_ai.sft_runtime import BundleValidationError, load_training_bundle

CHECKPOINT_VERSION = "consumer_qwen_checkpoint_v1"
HASH = re.compile(r"[a-f0-9]{64}\Z")
MAX_JSON_BYTES = 2_000_000
MAX_CHECKPOINT_FILE_BYTES = 256 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 1024 * 1024 * 1024
KEEP_FULL_CHECKPOINTS = 2
CHECKPOINT_REQUIRED = {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json",
                       "tokenizer_config.json", "optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state.pt"}
ADAPTER_FILES = {"adapter_model.safetensors", "adapter_config.json", "README.md"}
TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                   "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                   "tokenizer.model"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def _sha(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise TrainingContractError("A JSON input must be a bounded regular file")
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise TrainingContractError("Duplicate JSON keys are not accepted")
            result[key] = value
        return result
    try:
        result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                            parse_constant=lambda _: (_ for _ in ()).throw(TrainingContractError("Nonfinite JSON")))
        _canonical(result)
        return result
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as error:
        raise TrainingContractError("Expected bounded strict UTF-8 JSON") from error


def _safe_output(path, validate_only):
    path = Path(path)
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise TrainingContractError("Output paths cannot contain symbolic links")
    resolved = path.resolve()
    allowed = [ROOT / "reports"] if validate_only else [Path("/content"), Path("/kaggle/working")]
    if not any(resolved.is_relative_to(base) and resolved != base for base in allowed):
        raise TrainingContractError("Validate-only output belongs under project reports; GPU output belongs in disposable notebook storage")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _implementation_identity():
    files = [Path(__file__), *(ROOT / "bharat_legal_ai" / name for name in
                              ("consumer_training.py", "qwen_pilot_support.py", "sft_runtime.py"))]
    return {str(path.relative_to(ROOT)): _sha(path) for path in files}


def validate_inputs(bundle_path, bundle_sha256, config):
    """Validate the real approved bundle/config before any GPU import/download."""
    if not isinstance(bundle_sha256, str) or not HASH.fullmatch(bundle_sha256):
        raise TrainingContractError("The local packaging receipt's complete bundle SHA-256 is required")
    config = validate_config(config)
    bundle = load_training_bundle(bundle_path, expected_sha256=bundle_sha256)
    schedule = iteration_plan(bundle["train"], config)
    if not schedule:
        raise TrainingContractError("The immutable training schedule is empty")
    identity = {"version": config["version"], "config": config,
                "config_sha256": fingerprint(config), "data": bundle["identity"],
                "schedule_sha256": fingerprint(schedule), "total_planned_steps": len(schedule),
                "implementation_sha256": _implementation_identity()}
    identity["identity_sha256"] = fingerprint(identity)
    return {"bundle": bundle, "config": config, "schedule": schedule, "identity": identity}


def _allowed_checkpoint_name(name):
    if name in CHECKPOINT_REQUIRED | ADAPTER_FILES | TOKENIZER_FILES:
        return True
    path = Path(name)
    return (len(path.parts) == 2 and path.parts[0] == "best_adapter"
            and path.parts[1] in ADAPTER_FILES | {"selection.json"})


def validate_checkpoint(path, identity, schedule):
    """Check logical run identity and every saved file before any Torch load."""
    path = Path(path)
    if any(item.is_symlink() for item in (path, *path.parents)) or not path.is_dir():
        raise TrainingContractError("A resume checkpoint must be a regular directory without symbolic links")
    if any(item.is_symlink() for item in path.rglob("*")):
        raise TrainingContractError("Checkpoint members cannot contain symbolic links")
    state = _json(path / "checkpoint_manifest.json")
    required = {"version", "run_identity", "position", "runtime_identity", "tokenizer_identity",
                "tokenized_data_sha256", "state_sha256", "files", "history", "selection"}
    if not isinstance(state, dict) or set(state) != required or state["version"] != CHECKPOINT_VERSION:
        raise TrainingContractError("Unsupported checkpoint manifest schema")
    if state["run_identity"] != identity:
        raise TrainingContractError("Resume checkpoint differs in code, bundle, configuration or immutable schedule")
    position = state["position"]
    if (not isinstance(position, dict) or type(position.get("global_step")) is not int
            or position != resume_position(schedule, position["global_step"])):
        raise TrainingContractError("Resume position differs from the deterministic next-example schedule")
    if (not isinstance(state["runtime_identity"], dict) or not isinstance(state["tokenizer_identity"], dict)
            or not isinstance(state["tokenized_data_sha256"], str) or not HASH.fullmatch(state["tokenized_data_sha256"])):
        raise TrainingContractError("Checkpoint runtime/tokenizer/tokenized-data identity is missing")
    hashes = state["state_sha256"]
    if (not isinstance(hashes, dict) or set(hashes) != {"adapter", "optimizer", "scheduler", "scaler", "rng"}
            or any(not isinstance(value, str) or not HASH.fullmatch(value) for value in hashes.values())):
        raise TrainingContractError("Checkpoint logical state hashes are incomplete")
    files = state["files"]
    if not isinstance(files, list) or not 8 <= len(files) <= 32:
        raise TrainingContractError("Checkpoint file inventory is missing or unbounded")
    names, total = set(), 0
    for entry in files:
        if (not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256"}
                or not isinstance(entry["path"], str) or not _allowed_checkpoint_name(entry["path"])
                or entry["path"] in names or type(entry["bytes"]) is not int
                or not 0 <= entry["bytes"] <= MAX_CHECKPOINT_FILE_BYTES
                or not isinstance(entry["sha256"], str) or not HASH.fullmatch(entry["sha256"])):
            raise TrainingContractError("Unsafe or invalid checkpoint file inventory")
        names.add(entry["path"]); total += entry["bytes"]
        target = path / entry["path"]
        if (target.is_symlink() or not target.is_file() or target.stat().st_size != entry["bytes"]
                or _sha(target) != entry["sha256"]):
            raise TrainingContractError("Checkpoint bytes differ from their saved hashes")
    if not CHECKPOINT_REQUIRED.issubset(names) or total > MAX_CHECKPOINT_BYTES:
        raise TrainingContractError("Checkpoint files are incomplete or exceed the storage bound")
    actual = {str(item.relative_to(path)) for item in path.rglob("*") if item.is_file() or item.is_symlink()}
    if actual != names | {"checkpoint_manifest.json"}:
        raise TrainingContractError("Checkpoint contains extra or unregistered files")
    history = state["history"]
    if (not isinstance(history, dict) or set(history) != {"steps", "dev"}
            or not isinstance(history["steps"], list) or len(history["steps"]) != position["global_step"]
            or not isinstance(history["dev"], list) or len(history["dev"]) > len(schedule) + 1):
        raise TrainingContractError("Checkpoint history disagrees with its optimizer position")
    for i, step in enumerate(history["steps"], 1):
        expected_step_keys = {"step", "id", "loss", "gradient_norm_before_clipping", "learning_rate", "scale",
                              "adapter_before_sha256", "adapter_after_sha256", "input_tokens", "seconds_including_checks"}
        numeric = ("loss", "gradient_norm_before_clipping", "learning_rate", "scale", "seconds_including_checks")
        if (not isinstance(step, dict) or set(step) != expected_step_keys
                or type(step.get("step")) is not int or step["step"] != i or step.get("id") != schedule[i - 1]["id"]
                or any(type(step[key]) not in (int, float) or not math.isfinite(step[key]) for key in numeric)
                or any(step[key] < 0 for key in ("gradient_norm_before_clipping", "learning_rate", "seconds_including_checks"))
                or step["scale"] <= 0 or type(step["input_tokens"]) is not int
                or not 1 <= step["input_tokens"] <= identity["config"]["max_seq_length"]
                or any(not isinstance(step[key], str) or not HASH.fullmatch(step[key])
                       for key in ("adapter_before_sha256", "adapter_after_sha256"))
                or step["adapter_before_sha256"] == step["adapter_after_sha256"]):
            raise TrainingContractError("Checkpoint step history differs from its immutable data order")
        if i > 1 and step["adapter_before_sha256"] != history["steps"][i - 2]["adapter_after_sha256"]:
            raise TrainingContractError("Checkpoint adapter-update history is not continuous")
    if history["steps"] and hashes["adapter"] != history["steps"][-1]["adapter_after_sha256"]:
        raise TrainingContractError("Checkpoint adapter state differs from its latest optimizer step")
    dev_steps = []
    for item in history["dev"]:
        if (not isinstance(item, dict) or set(item) != {"step", "token_weighted_loss", "target_tokens", "seconds"}
                or type(item["step"]) is not int or not 0 <= item["step"] <= position["global_step"]
                or type(item["token_weighted_loss"]) not in (float, int) or not math.isfinite(item["token_weighted_loss"])
                or type(item["target_tokens"]) is not int or item["target_tokens"] < 1
                or type(item["seconds"]) not in (float, int) or not math.isfinite(item["seconds"]) or item["seconds"] < 0):
            raise TrainingContractError("Checkpoint development-loss history is invalid")
        dev_steps.append(item["step"])
    if not dev_steps or dev_steps != sorted(set(dev_steps)):
        raise TrainingContractError("Checkpoint development scores must have unique increasing optimizer positions")
    selection = state["selection"]
    if (not isinstance(selection, dict) or set(selection) != {"step", "dev_loss"}
            or type(selection["step"]) is not int or not 0 <= selection["step"] <= position["global_step"]
            or type(selection["dev_loss"]) not in (int, float) or not math.isfinite(selection["dev_loss"])
            or not {"best_adapter/adapter_model.safetensors", "best_adapter/adapter_config.json", "best_adapter/selection.json"}.issubset(names)):
        raise TrainingContractError("Checkpoint must preserve its distinct best-development adapter")
    best = min(history["dev"], key=lambda item: item["token_weighted_loss"])
    if selection != {"step": best["step"], "dev_loss": best["token_weighted_loss"]}:
        raise TrainingContractError("Best-development selection differs from measured history")
    if _json(path / "best_adapter/selection.json") != selection:
        raise TrainingContractError("Best-adapter selection metadata differs from the saved training state")
    return state


def _state_hash(value, torch):
    hasher = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            hasher.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                hasher.update(str((type(key).__name__, key)).encode()); visit(item[key])
        elif isinstance(item, (list, tuple)):
            hasher.update(type(item).__name__.encode())
            for element in item: visit(element)
        else:
            hasher.update(_canonical(item))
    visit(value)
    return hasher.hexdigest()


def _rng_state(torch, np):
    state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "numpy": {"name": state[0], "keys": state[1].tolist(), "pos": state[2],
                      "has_gauss": state[3], "cached_gaussian": state[4]}}


def _restore_rng(state, torch, np):
    random.setstate(state["python"]); torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    value = state["numpy"]
    np.random.set_state((value["name"], np.array(value["keys"], dtype=np.uint32), value["pos"],
                         value["has_gauss"], value["cached_gaussian"]))


def _gradient_diagnostics(params, torch):
    """Inspect detached adapter gradients without changing their values or state.

    This runs only on the existing invalid-gradient path. Nonfinite values never
    become JSON numbers: extrema consider finite elements only, and absence of
    finite elements is represented by None. Individual zero gradients are
    expected for some freshly initialized LoRA factors and are not a new error.
    """
    result = {"trainable_tensors": len(params), "gradient_tensors_present": 0,
              "gradient_tensors_missing": 0, "parameter_dtypes": {}, "gradient_dtypes": {},
              "elements_total": 0, "finite_elements": 0, "nonfinite_elements": 0,
              "nan_elements": 0, "inf_elements": 0, "nonzero_elements": 0,
              "finite_nonzero_elements": 0, "tensors_with_nonfinite_elements": 0,
              "tensors_with_nonzero_elements": 0, "tensors_with_all_zero_elements": 0,
              "finite_abs_max": None, "failure_modes": [],
              "representative_names": {"missing": [], "nonfinite": [],
                                       "finite_nonzero": [], "all_zero": []},
              "representative_name_limit_per_kind": 8}

    def remember(kind, name):
        names = result["representative_names"][kind]
        if len(names) < result["representative_name_limit_per_kind"]:
            names.append(str(name)[:300])

    for name, param in params.items():
        dtype = str(param.dtype)
        result["parameter_dtypes"][dtype] = result["parameter_dtypes"].get(dtype, 0) + 1
        if param.grad is None:
            result["gradient_tensors_missing"] += 1
            remember("missing", name)
            continue
        gradient = param.grad.detach()
        result["gradient_tensors_present"] += 1
        dtype = str(gradient.dtype)
        result["gradient_dtypes"][dtype] = result["gradient_dtypes"].get(dtype, 0) + 1
        total = gradient.numel()
        finite_mask = torch.isfinite(gradient)
        finite = int(torch.count_nonzero(finite_mask).item())
        nan = int(torch.count_nonzero(torch.isnan(gradient)).item())
        inf = int(torch.count_nonzero(torch.isinf(gradient)).item())
        nonzero = int(torch.count_nonzero(gradient).item())
        result["elements_total"] += total
        result["finite_elements"] += finite
        result["nonfinite_elements"] += total - finite
        result["nan_elements"] += nan
        result["inf_elements"] += inf
        # torch.count_nonzero also counts NaN/Inf. Record finite nonzeros
        # separately so diagnostic readers do not mistake them for useful signal.
        result["nonzero_elements"] += nonzero
        if total != finite:
            result["tensors_with_nonfinite_elements"] += 1
            remember("nonfinite", name)
        if nonzero:
            result["tensors_with_nonzero_elements"] += 1
        else:
            result["tensors_with_all_zero_elements"] += 1
            remember("all_zero", name)
        if finite:
            finite_values = gradient[finite_mask]
            finite_nonzero = int(torch.count_nonzero(finite_values).item())
            result["finite_nonzero_elements"] += finite_nonzero
            maximum = float(finite_values.abs().max().item())
            if result["finite_abs_max"] is None or maximum > result["finite_abs_max"]:
                result["finite_abs_max"] = maximum
            if finite_nonzero:
                remember("finite_nonzero", name)
    if not result["gradient_tensors_present"]:
        result["failure_modes"].append("no_gradients_present")
    elif not result["nonzero_elements"]:
        result["failure_modes"].append("all_present_gradients_zero")
    if result["nonfinite_elements"]:
        result["failure_modes"].append("nonfinite_gradient_elements")
    return result


def _check_adapter_gradients(params, torch, report, progress, *, row_id, input_tokens, loss, scaler):
    """Preserve the existing guard, recording its precise failure before raising.

    No clipping, optimizer/scaler update, scheduler advance or retry happens in
    this helper. A successful check returns the same gradient objects as before.
    """
    gradients = [param.grad for param in params.values() if param.grad is not None]
    if (not gradients or any(not torch.isfinite(grad).all().item() for grad in gradients)
            or not any(torch.count_nonzero(grad).item() for grad in gradients)):
        diagnostics = _gradient_diagnostics(params, torch)
        diagnostics.update({"row_id": row_id, "input_tokens": input_tokens,
                            "loss": float(loss.detach().cpu()), "scale": float(scaler.get_scale()),
                            "gradient_stage": "after_scaler_unscale_before_clipping_or_optimizer",
                            "optimizer_steps_completed_before_attempt": report.get("optimizer_steps_completed", 0),
                            "optimizer_step_attempted": False, "scheduler_advanced": False,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        report["gradient_diagnostics"] = diagnostics
        progress("invalid_adapter_gradients")
        raise TrainingContractError("Adapter gradients must be nonzero and finite")
    return gradients


def _fitting(prepared, output, report, progress, started, resume):
    # Metadata checks precede all GPU imports. Unsloth patches before Transformers/PEFT.
    observed = {name: version(name) for name in PACKAGES}
    if observed != PACKAGES:
        raise TrainingContractError("Installed packages differ from the pinned successful T4 recipe")
    report["packages"] = observed
    from unsloth import FastLanguageModel, FastModel
    from unsloth.models._utils import _unsloth_attach_accelerator_scaler
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    config, schedule, bundle = prepared["config"], prepared["schedule"], prepared["bundle"]
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "Tesla T4"):
        raise TrainingContractError("This recipe requires one visible Tesla T4 CUDA device")
    runtime_packages = dict(observed)
    for name in ("torchvision", "tokenizers", "numpy", "xformers", "triton", "causal-conv1d", "Jinja2"):
        try:
            runtime_packages[name] = version(name)
        except PackageNotFoundError:
            runtime_packages[name] = None
    runtime = {"packages": runtime_packages, "python": sys.version, "cuda": torch.version.cuda,
               "GPU": {"name": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0))}}
    if resume and resume["runtime_identity"] != runtime:
        raise TrainingContractError("Runtime identity changed; do not claim an identical optimizer continuation")
    report["runtime_identity"] = runtime
    progress("encoding_complete_examples_before_weight_download")
    initial_tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"],
                                                     token=False, trust_remote_code=False)
    encoded, total_tokens = {}, 0
    for split in ("train", "dev"):
        encoded[split] = []
        for row in bundle[split]:
            value = encode_final_assistant(ListChatTokenizer(initial_tokenizer), row["messages"], config["max_seq_length"])
            total_tokens += len(value["input_ids"])
            if total_tokens > 4_000_000:
                raise TrainingContractError("Encoded input exceeds the bounded four-million-token run preparation")
            encoded[split].append(value)
    tokenized_data_hash = fingerprint({split: [{"id": row["id"], "input_ids": value["input_ids"], "labels": value["labels"]}
                                             for row, value in zip(bundle[split], encoded[split])] for split in ("train", "dev")})
    report["token_summary"] = {split: token_summary(rows) for split, rows in encoded.items()}
    report["tokenized_data_sha256"] = tokenized_data_hash
    report["length_validation_before_weight_download"] = True
    del initial_tokenizer
    random.seed(config["seed"]); np.random.seed(config["seed"])
    torch.manual_seed(config["seed"]); torch.cuda.manual_seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    progress("loading_pinned_text_model")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["model_id"], revision=config["model_revision"],
        use_exact_model_name=True, text_only=True, load_in_4bit=False, load_in_16bit=True,
        dtype=None, full_finetuning=False, use_gradient_checkpointing="unsloth",
        fast_inference=False, max_seq_length=config["max_seq_length"], token=False, trust_remote_code=False)
    model = FastModel.get_peft_model(
        model, r=config["rank"], target_modules=config["target_modules"],
        lora_alpha=config["alpha"], lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=config["seed"])
    FastModel.for_training(model, use_gradient_checkpointing=True); model.config.use_cache = False
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not params or any("lora_" not in name or param.dtype != torch.float32 for name, param in params.items()):
        raise TrainingContractError("Only identified FP32 LoRA adapter parameters may train")
    report["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                            "trainable": sum(p.numel() for p in params.values()),
                            "trainable_tensor_names": list(params),
                            "tensor_dtypes": dict(Counter(str(p.dtype) for p in model.parameters()))}
    optimizer = torch.optim.AdamW(list(params.values()), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / len(schedule)))
    scaler = torch.amp.GradScaler("cuda", init_scale=config["grad_scaler_init_scale"])
    _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)
    tokenizer_identity = {"backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                          "chat_template_sha256": fingerprint(tokenizer.chat_template),
                          "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}
    # Unsloth may patch tokenizer metadata. Its actual complete tokens/labels must
    # still reproduce those validated before downloading the expensive weights.
    for split in ("train", "dev"):
        for row, expected in zip(bundle[split], encoded[split]):
            actual = encode_final_assistant(ListChatTokenizer(tokenizer), row["messages"], config["max_seq_length"])
            if actual != expected:
                raise TrainingContractError("Loaded-model tokenizer changed the prevalidated complete training tokens")
    report["tokenizer_identity"] = tokenizer_identity; report["tokenized_data_sha256"] = tokenized_data_hash
    history = {"steps": [], "dev": []}; global_step = 0; selection = None; best_path = None
    checkpoint_paths = []

    def batch(row):
        return {key: torch.tensor([row[key]], dtype=torch.long, device="cuda")
                for key in ("input_ids", "attention_mask", "labels")}

    def logical_hashes(rng=None):
        return {"adapter": _state_hash(params, torch), "optimizer": _state_hash(optimizer.state_dict(), torch),
                "scheduler": _state_hash(scheduler.state_dict(), torch), "scaler": _state_hash(scaler.state_dict(), torch),
                "rng": _state_hash(_rng_state(torch, np) if rng is None else rng, torch)}

    def save_best(loss):
        nonlocal selection, best_path
        if selection is not None and loss >= selection["dev_loss"]:
            return
        new_selection = {"step": global_step, "dev_loss": loss}
        final = output / f"best-adapter-step-{global_step}"
        temporary = output / (".best-" + uuid.uuid4().hex)
        temporary.mkdir()
        model.save_pretrained(temporary, safe_serialization=True)
        _write_json(temporary / "selection.json", new_selection)
        temporary.rename(final)
        previous = best_path; best_path = final; selection = new_selection
        _write_json(output / "best_adapter.json", {"path": final.name, **selection,
                    "adapter_sha256": _sha(final / "adapter_model.safetensors"), "answer_quality_accepted": False})
        if previous and previous != final and previous.parent == output:
            shutil.rmtree(previous)

    def evaluate_dev():
        began = time.monotonic(); samples = []
        preserved_rng = _rng_state(torch, np)
        complete = True
        recent_eval_seconds = 60.0
        try:
            model.eval()
            with torch.no_grad():
                for row in encoded["dev"]:
                    if should_stop(elapsed=time.monotonic() - started, budget=config["max_seconds"],
                                   recent_step_seconds=recent_eval_seconds):
                        complete = False
                        break
                    before_eval = time.monotonic()
                    loss = float(model(**batch(row)).loss.detach().cpu())
                    count = sum(value != -100 for value in row["labels"][1:])
                    samples.append((loss, count))
                    recent_eval_seconds = max(time.monotonic() - before_eval, recent_eval_seconds * .8)
        finally:
            FastModel.for_training(model, use_gradient_checkpointing=True)
            model.config.use_cache = False
            _unsloth_attach_accelerator_scaler(SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler)), model)
            _restore_rng(preserved_rng, torch, np)
        if not complete:
            report["incomplete_dev_evaluation"] = {"step": global_step, "examples_completed": len(samples),
                                                    "reason": "time_budget", "used_for_selection": False}
            progress("development_evaluation_stopped_for_budget")
            return False
        loss = weighted_dev_loss(samples)
        item = {"step": global_step, "token_weighted_loss": loss,
                "target_tokens": sum(count for _, count in samples), "seconds": round(time.monotonic() - began, 3)}
        history["dev"].append(item); save_best(loss)
        report["selection"] = selection; progress("development_loss_measured")
        return True

    def save_checkpoint():
        optimizer.zero_grad(set_to_none=True)
        sequence = len(report.get("checkpoints", [])) + 1
        final = output / f"checkpoint-{global_step}-save-{sequence}"
        if final.exists():
            raise TrainingContractError("A completed checkpoint is never overwritten")
        temporary = output / (".checkpoint-" + uuid.uuid4().hex); temporary.mkdir()
        model.save_pretrained(temporary, safe_serialization=True); tokenizer.save_pretrained(temporary)
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        torch.save(scheduler.state_dict(), temporary / "scheduler.pt")
        torch.save(scaler.state_dict(), temporary / "scaler.pt")
        rng = _rng_state(torch, np); torch.save(rng, temporary / "rng_state.pt")
        shutil.copytree(best_path, temporary / "best_adapter")
        files = [{"path": str(path.relative_to(temporary)), "bytes": path.stat().st_size, "sha256": _sha(path)}
                 for path in sorted(temporary.rglob("*")) if path.is_file()]
        state = {"version": CHECKPOINT_VERSION, "run_identity": prepared["identity"],
                 "position": resume_position(schedule, global_step), "runtime_identity": runtime,
                 "tokenizer_identity": tokenizer_identity, "tokenized_data_sha256": tokenized_data_hash,
                 "state_sha256": logical_hashes(rng), "files": files, "history": history, "selection": selection}
        _write_json(temporary / "checkpoint_manifest.json", state)
        validate_checkpoint(temporary, prepared["identity"], schedule)
        temporary.rename(final); checkpoint_paths.append(final)
        receipt = {"path": final.name, "global_step": global_step,
                   "checkpoint_manifest_sha256": _sha(final / "checkpoint_manifest.json"), "retained": True}
        _write_json(output / "last_checkpoint.json", receipt)
        report["last_checkpoint"] = receipt
        report.setdefault("checkpoints", []).append(receipt)
        while len(checkpoint_paths) > KEEP_FULL_CHECKPOINTS:
            retired = checkpoint_paths.pop(0)
            shutil.rmtree(retired)
            for item in report["checkpoints"]:
                if item["path"] == retired.name:
                    item["retained"] = False
        progress("checkpoint_saved")

    if resume:
        if resume["tokenizer_identity"] != tokenizer_identity or resume["tokenized_data_sha256"] != tokenized_data_hash:
            raise TrainingContractError("Tokenizer/template or complete training tokens changed on resume")
        checkpoint = Path(report["resume_from"])
        status = set_peft_model_state_dict(model, load_file(str(checkpoint / "adapter_model.safetensors")), adapter_name="default")
        if status.unexpected_keys:
            raise TrainingContractError("Unexpected adapter keys on resume")
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cuda", weights_only=True))
        scheduler.load_state_dict(torch.load(checkpoint / "scheduler.pt", weights_only=True))
        scaler.load_state_dict(torch.load(checkpoint / "scaler.pt", weights_only=True))
        _restore_rng(torch.load(checkpoint / "rng_state.pt", weights_only=True), torch, np)
        restored = logical_hashes()
        if restored != resume["state_sha256"]:
            raise TrainingContractError("Restored adapter/optimizer/scheduler/scaler/RNG states differ before continuation")
        report["resume_state_verified_before_step"] = True; report["resume_state_hashes"] = restored
        global_step = resume["position"]["global_step"]; history = resume["history"]; selection = resume["selection"]
        best_path = output / f"best-adapter-step-{selection['step']}"
        shutil.copytree(checkpoint / "best_adapter", best_path)
        _write_json(output / "best_adapter.json", {"path": best_path.name, **selection,
                    "adapter_sha256": _sha(best_path / "adapter_model.safetensors"), "answer_quality_accepted": False})
    else:
        progress("measuring_initial_development_loss")
        if not evaluate_dev():  # Keep the unchanged starting adapter selectable if training worsens development loss.
            report["status"] = "stopped_before_training_initial_development_exceeded_budget"
            progress("finished_segment_without_optimizer_step")
            return report
    report["history"] = history
    report["optimizer_steps_completed"] = global_step
    report["previous_segment_optimizer_steps"] = global_step
    report["this_segment_steps"] = 0
    if (resume and (global_step % config["dev_every"] == 0 or global_step == len(schedule))
            and history["dev"][-1]["step"] != global_step):
        # Periodic checkpoints precede development evaluation. Resume that pending
        # evaluation before advancing the deterministic optimizer/data schedule.
        if not evaluate_dev():
            report["status"] = "stopped_at_optimizer_boundary_for_time_budget"
            report["pending_development_at_step"] = global_step
            save_checkpoint()
            progress("finished_segment_with_development_pending")
            return report
    recent_step = 60.0
    progress("training")
    saved_step = None
    while global_step < len(schedule):
        if should_stop(elapsed=time.monotonic() - started, budget=config["max_seconds"], recent_step_seconds=recent_step):
            report["status"] = "stopped_at_optimizer_boundary_for_time_budget"
            break
        entry = schedule[global_step]; row = encoded["train"][entry["row_index"]]
        torch.cuda.synchronize(); began = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        before = _state_hash(params, torch)
        loss = model(**batch(row)).loss  # No FP16/BF16 autocast in this proven T4 recipe.
        if not torch.isfinite(loss).item():
            raise TrainingContractError("Nonfinite training loss")
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        gradients = _check_adapter_gradients(
            params, torch, report, progress, row_id=entry["id"],
            input_tokens=len(row["input_ids"]), loss=loss, scaler=scaler)
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), config["max_gradient_norm"])
        if not torch.isfinite(norm).item():
            raise TrainingContractError("Nonfinite gradient norm")
        lr = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer); scaler.update(); scheduler.step()
        after = _state_hash(params, torch)
        if before == after:
            raise TrainingContractError("Optimizer step did not change adapter weights")
        torch.cuda.synchronize(); elapsed = time.monotonic() - began
        global_step += 1; recent_step = max(elapsed, recent_step * .8)
        history["steps"].append({"step": global_step, "id": entry["id"], "loss": float(loss.detach().cpu()),
                                 "gradient_norm_before_clipping": float(norm.detach().cpu()),
                                 "learning_rate": lr, "scale": scaler.get_scale(),
                                 "adapter_before_sha256": before, "adapter_after_sha256": after,
                                 "input_tokens": len(row["input_ids"]), "seconds_including_checks": round(elapsed, 3)})
        report["optimizer_steps_completed"] = global_step; report["this_segment_steps"] += 1
        report["consumer_training_performed"] = True
        del loss, gradients
        progress("optimizer_step_completed")
        # A periodic checkpoint is written before potentially expensive development evaluation.
        if global_step % config["checkpoint_every"] == 0:
            save_checkpoint(); saved_step = global_step
        due_dev = global_step % config["dev_every"] == 0 or global_step == len(schedule)
        remaining = config["max_seconds"] - (time.monotonic() - started)
        dev_estimate = max([item["seconds"] for item in history["dev"]] or [60.0])
        if due_dev and remaining > dev_estimate + 90:
            if not evaluate_dev():
                report["status"] = "stopped_at_optimizer_boundary_for_time_budget"
                report["pending_development_at_step"] = global_step
                break
            # The same step may now have newer selection/history; keep a new checkpoint at shutdown below.
            if saved_step == global_step:
                saved_step = None
        elif due_dev:
            report["status"] = "stopped_at_optimizer_boundary_for_time_budget"
            report["pending_development_at_step"] = global_step
            break
    if global_step == len(schedule):
        report["status"] = ("planned_training_steps_completed_development_pending"
                            if history["dev"][-1]["step"] != global_step else
                            "planned_training_steps_completed_pending_answer_evaluation")
    report["selection"] = selection
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    # Preserve the newest selection/history without overwriting a completed checkpoint.
    if saved_step != global_step:
        save_checkpoint()
    progress("finished_segment")
    return report


def run_training(*, bundle_path, bundle_sha256, config_path, output, resume_path=None, validate_only=False):
    """Create a new receipt, validate inputs, then optionally run the pinned GPU loop."""
    output = _safe_output(output, validate_only)
    started = time.monotonic()
    report = {"version": "consumer_qwen_training_run_v1", "status": "started", "stage": "validating_inputs",
              "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "validate_only": validate_only,
              "consumer_training_performed": False, "optimizer_steps_completed": 0,
              "evaluation_data_loaded": False, "promoted_to_website": False,
              "prior_GPU_validation": "only_the_separate_three_step_pilot_has_a_saved_result_before_this_runner",
              "limits": ["Software validation and development loss do not establish legal-answer accuracy.",
                         "Only approved train/dev data is read; independent final evaluation remains outside this runner.",
                         "Checkpoint retention is two latest full checkpoints plus the current best-development adapter.",
                         "Disposable notebook files require an external durable backup before runtime release."]}
    if resume_path is not None:
        report["resume_from"] = str(Path(resume_path).resolve())
    def progress(stage):
        report["stage"] = stage; report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        _write_json(output / "training_report.json", report)
        print(json.dumps({"stage": stage, "status": report["status"],
                          "optimizer_steps_completed": report["optimizer_steps_completed"]}), flush=True)
    progress("validating_inputs")
    try:
        prepared = validate_inputs(bundle_path, bundle_sha256, _json(config_path))
        report["run_identity"] = prepared["identity"]
        report["counts"] = {split: len(prepared["bundle"][split]) for split in ("train", "dev")}
        _write_json(output / "run_config.json", prepared["config"])
        _write_json(output / "iteration_plan.json", prepared["schedule"])
        resume = validate_checkpoint(resume_path, prepared["identity"], prepared["schedule"]) if resume_path else None
        if validate_only:
            report["status"] = "validated_inputs_only_no_GPU_import_or_training"
            report["resume_metadata_validated"] = resume is not None
            progress("completed_validation")
            return report
        progress("checking_pinned_runtime")
        return _fitting(prepared, output, report, progress, started, resume)
    except BaseException as error:
        report["status"] = "failed_or_interrupted"
        report["error_type"] = type(error).__name__; report["error"] = str(error)[:2000]
        progress("failed_" + report.get("stage", "unknown"))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", help="An immutable full checkpoint; adapter-only export cannot resume training")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_training(bundle_path=args.bundle, bundle_sha256=args.bundle_sha256,
                              config_path=args.config, output=args.output,
                              resume_path=args.resume, validate_only=args.validate_only)
    except Exception as error:
        print(json.dumps({"status": "failed", "detail": str(error)[:2000]}), file=sys.stderr)
        return 2
    print(json.dumps({key: result[key] for key in ("status", "optimizer_steps_completed", "consumer_training_performed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
