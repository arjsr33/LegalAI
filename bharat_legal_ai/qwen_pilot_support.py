"""Small, Torch-free input helpers for the nonlegal Qwen LoRA diagnostic.

These fixtures test optimizer/checkpoint plumbing. They are not consumer-law
training examples, a legal benchmark or a candidate for deployment.
"""
from __future__ import annotations


class PilotInputError(ValueError):
    """The complete final-assistant training example cannot be encoded safely."""


def _validate_messages(messages):
    if not isinstance(messages, list) or len(messages) < 2:
        raise PilotInputError("A user query and final assistant response are required")
    offset = 1 if isinstance(messages[0], dict) and messages[0].get("role") == "system" else 0
    if len(messages) - offset < 2 or (len(messages) - offset) % 2:
        raise PilotInputError("Messages must end with an assistant response")
    for index, message in enumerate(messages):
        expected = "system" if offset and index == 0 else "user" if (index - offset) % 2 == 0 else "assistant"
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message.get("role") != expected:
            raise PilotInputError("Use an optional initial system message and alternating user/assistant messages")
        if not isinstance(message["content"], str) or not message["content"].strip():
            raise PilotInputError("Message contents and the final response must be nonempty text")


def _token_ids(value):
    if not isinstance(value, list) or not value or any(type(token) is not int or token < 0 for token in value):
        raise PilotInputError("The chat template must return one nonempty list of integer token IDs")
    return value


def encode_final_assistant(tokenizer, messages, max_length):
    """Return complete token IDs and loss labels for only the final response.

    The Qwen3.5 template adds an empty thinking block to the last assistant
    response and to a non-thinking generation prefix. Render both using the same
    options, then verify *token* prefix equality instead of guessing a boundary
    from assistant delimiters or character counts. Earlier assistant turns and
    the empty thinking prefix are masked too. No input is silently truncated.

    Pass only input_ids, attention_mask and labels to a model/collator. The two
    additional integer fields are diagnostic metadata.
    """
    _validate_messages(messages)
    if type(max_length) is not int or max_length < 1:
        raise PilotInputError("max_length must be a positive integer")
    eos = getattr(tokenizer, "eos_token_id", None)
    if type(eos) is not int or eos < 0:
        raise PilotInputError("The tokenizer must identify its end-of-message token")
    try:
        full = _token_ids(tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=False))
        prefix = _token_ids(tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False))
    except PilotInputError:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise PilotInputError("The tokenizer could not render the diagnostic chat template") from error
    if len(full) > max_length:
        raise PilotInputError("The complete prompt and response exceed max_length; no truncation was performed")
    if len(prefix) >= len(full) or full[:len(prefix)] != prefix:
        raise PilotInputError("Generation-prefix tokens do not match the full conversation")
    response = full[len(prefix):]
    if eos not in response or response.index(eos) == 0:
        raise PilotInputError("The final response must contain content tokens followed by its end marker")
    return {"input_ids": full, "attention_mask": [1] * len(full),
            "labels": [-100] * len(prefix) + response,
            "prefix_length": len(prefix), "supervised_tokens": len(response)}


def diagnostic_fixture():
    """Return two independently authored, nonlegal JSON-copy diagnostics."""
    instruction = ("This is a software training diagnostic with no legal content. "
                   "Return only the exact JSON object requested by the final user message.")
    return [
        {"id": "diagnostic-copy-single-turn", "fixture_kind": "nonlegal_technical_copy",
         "is_legal_training_data": False, "messages": [
             {"role": "system", "content": instruction},
             {"role": "user", "content": 'Return exactly this object: {"colour":"blue","count":2}'},
             {"role": "assistant", "content": '{"colour":"blue","count":2}'}]},
        {"id": "diagnostic-copy-multi-turn", "fixture_kind": "nonlegal_technical_copy",
         "is_legal_training_data": False, "messages": [
             {"role": "system", "content": instruction},
             {"role": "user", "content": 'Return exactly this object: {"stage":"earlier","value":1}'},
             {"role": "assistant", "content": '{"stage":"earlier","value":1}'},
             {"role": "user", "content": 'Now return exactly this object: {"stage":"final","value":2}'},
             {"role": "assistant", "content": '{"stage":"final","value":2}'}]},
    ]
