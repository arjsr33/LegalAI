"""Torch-free configuration and iteration contracts for one consumer LoRA run.

Planning is not training. These helpers cannot approve data or evaluate answers.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics

MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PACKAGES = {"torch": "2.14.1+cu130", "unsloth": "2026.11.12",
            "unsloth_zoo": "2026.11.12", "transformers": "5.17.0",
            "peft": "0.21.2", "trl": "1.15.0", "accelerate": "1.15.0"}


class TrainingContractError(ValueError):
    pass


class ListChatTokenizer:
    """Request explicit token-list output across HF and Unsloth wrappers.

    Transformers5.17's official tokenizer defaults to BatchEncoding, while the
    measured Unsloth wrapper returned a list. This changes only the return form.
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id

    def apply_chat_template(self, *args, **kwargs):
        kwargs["return_dict"] = False
        return self.tokenizer.apply_chat_template(*args, **kwargs)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def make_config(*, max_seq_length, epochs, max_steps, max_seconds,
                checkpoint_every=25, dev_every=25, seed=3407):
    bounds = {"max_seq_length": (max_seq_length, 512, 8192), "epochs": (epochs, 1, 10),
              "max_steps": (max_steps, 1, 1000), "max_seconds": (max_seconds, 120, 14400),
              "checkpoint_every": (checkpoint_every, 1, 100), "dev_every": (dev_every, 1, 100),
              "seed": (seed, 0, 2**31 - 1)}
    for key, (value, low, high) in bounds.items():
        if type(value) is not int or not low <= value <= high:
            raise TrainingContractError(f"{key} must be an integer from {low} to {high}")
    return {"version": "consumer_qwen_training_v1", "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION, "max_seq_length": max_seq_length,
            "epochs": epochs, "max_steps": max_steps, "max_seconds": max_seconds,
            "checkpoint_every": checkpoint_every, "dev_every": dev_every, "seed": seed,
            "batch_size": 1, "gradient_accumulation_steps": 1, "packing": False,
            "rank": 8, "alpha": 16, "target_modules": list(TARGETS),
            "learning_rate": 0.0001, "weight_decay": 0.0, "max_gradient_norm": 1.0,
            "grad_scaler_init_scale": 256, "load_in_4bit": False, "autocast": False,
            "loss_scope": "final_assistant_only", "precision_recipe": "Unsloth_T4_v1",
            "selection": "minimum_token_weighted_dev_loss_not_answer_accuracy"}


def make_scale1_config(**kwargs):
    """Build the separately identified scale-one numerical experiment.

    The v1 constructor, package pins, model, data order and all other bounded
    settings stay intact. This is a hypothesis test after observed nonfinite
    gradients, not a claim that a different initial scale fixes their cause.
    """
    return {**make_config(**kwargs), "version": "consumer_qwen_training_v2_scale1",
            "grad_scaler_init_scale": 1, "precision_recipe": "Unsloth_T4_scale1_v2"}


def validate_config(config):
    if not isinstance(config, dict):
        raise TrainingContractError("A complete versioned training configuration is required")
    recipes = {"consumer_qwen_training_v1": make_config,
               "consumer_qwen_training_v2_scale1": make_scale1_config}
    recipe = config.get("version")
    if not isinstance(recipe, str) or recipe not in recipes:
        raise TrainingContractError("Unsupported training recipe version")
    # In particular True == 1 must not admit a boolean as the scale-one recipe.
    if type(config.get("grad_scaler_init_scale")) is not int:
        raise TrainingContractError("Gradient scale must be the integer fixed by its named recipe")
    keys = ("max_seq_length", "epochs", "max_steps", "max_seconds", "checkpoint_every", "dev_every", "seed")
    try:
        expected = recipes[recipe](**{key: config[key] for key in keys})
    except KeyError as error:
        raise TrainingContractError("Training configuration is incomplete") from error
    if config != expected:
        raise TrainingContractError("Unsupported changed training settings require a new recipe version")
    return expected


def iteration_plan(rows, config):
    validate_config(config)
    if not isinstance(rows, list) or not rows:
        raise TrainingContractError("Training requires nonempty rows")
    ids = [row.get("id") if isinstance(row, dict) else None for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise TrainingContractError("Training rows require unique IDs")
    schedule = []
    for epoch in range(config["epochs"]):
        order = list(range(len(rows)))
        random.Random(config["seed"] + epoch).shuffle(order)
        for cursor, index in enumerate(order):
            schedule.append({"row_index": index, "id": ids[index], "epoch": epoch, "cursor": cursor})
            if len(schedule) == config["max_steps"]:
                return schedule
    return schedule


def resume_position(schedule, global_step):
    if type(global_step) is not int or not 0 <= global_step <= len(schedule):
        raise TrainingContractError("Checkpoint cursor is outside the immutable schedule")
    return {"global_step": global_step, "next_example": schedule[global_step] if global_step < len(schedule) else None,
            "total_planned_steps": len(schedule), "schedule_sha256": fingerprint(schedule)}


def token_summary(encoded):
    if not isinstance(encoded, list) or not encoded:
        raise TrainingContractError("Token lengths require nonempty complete examples")
    lengths = sorted(len(row["input_ids"]) for row in encoded)
    target_counts = [sum(value != -100 for value in row["labels"][1:]) for row in encoded]
    if any(value < 1 for value in target_counts):
        raise TrainingContractError("Each example requires shifted final-response target tokens")
    percentile = lambda p: lengths[max(0, math.ceil(p * len(lengths)) - 1)]
    return {"examples": len(lengths), "minimum": lengths[0], "median": statistics.median(lengths),
            "p50_nearest_rank": percentile(0.5),
            "p90": percentile(0.9), "maximum": lengths[-1],
            "total_input_tokens": sum(lengths), "total_shifted_target_tokens": sum(target_counts)}


def weighted_dev_loss(loss_and_tokens):
    total, tokens = 0.0, 0
    for loss, count in loss_and_tokens:
        if (type(count) is not int or count < 1 or type(loss) not in (float, int)
                or isinstance(loss, bool) or not math.isfinite(loss)):
            raise TrainingContractError("Development loss requires finite values and positive token counts")
        total += loss * count
        tokens += count
    if not tokens:
        raise TrainingContractError("Development loss requires examples")
    return total / tokens


def should_stop(*, elapsed, budget, recent_step_seconds, margin=90):
    values = (elapsed, budget, recent_step_seconds, margin)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values) or budget == 0:
        raise TrainingContractError("Timing budget values must be finite and nonnegative")
    return elapsed + recent_step_seconds + margin >= budget
