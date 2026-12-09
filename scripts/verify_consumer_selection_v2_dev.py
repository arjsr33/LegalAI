#!/usr/bin/env python3
"""Verify consumer_evidence_selection_v2 via pinned 4B tokenizer preflight and live 2B DEV A/B.

Reads ONLY the approved 37-train / 17-dev bundle (SHA-256 verified, evaluation_included=False).
Never reads any reserved evaluation set, never modifies frozen v1 code or checkpoints, and never
promotes any model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import http.client
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_comparison import canonical, decode_json
from bharat_legal_ai.consumer_evidence_selection import (
    PROTOCOL as V1_PROTOCOL,
    SYSTEM as V1_SYSTEM,
    SelectionError,
    prepare_selection as prepare_v1,
    render_selection as render_v1,
    selection_schema as schema_v1,
)
from bharat_legal_ai.consumer_evidence_selection_v2 import (
    PROTOCOL as V2_PROTOCOL,
    SelectionPlanJSON,
    derive_quote_passage_ids,
    prepare_selection_v2,
    render_selection_v2,
    selection_messages_v2,
    selection_schema_v2,
    serialize_selection_request_v2,
)
from bharat_legal_ai.consumer_structured_decode import ByteLevelVocabulary
from bharat_legal_ai.consumer_training import ListChatTokenizer, fingerprint, token_summary
from bharat_legal_ai.qwen_pilot_support import encode_final_assistant
from bharat_legal_ai.sft_runtime import load_training_bundle
from scripts.setup_llm import DEST, MODEL_CONFIGS, server_command


BUNDLE = ROOT / "data/processed/consumer_expansion_v2_train_dev_v1/consumer_training_expansion_v2.zip"
BUNDLE_SHA256 = "5e43e1669604e2a93bcf496157b71f52d71b2a3cafcad410e9de3004523cb69f"
TOKENIZER_DIR = ROOT / ".cache/qwen35_4b_tokenizer"
TOOLS_DIR = ROOT / ".cache/tokenizer-tools"
SETTINGS = {
    "temperature": 0,
    "seed": 3407,
    "max_tokens": 256,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"enable_thinking": False},
}


def _file_sha(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def run_4b_tokenizer_preflight(bundle):
    """Verify all 54 approved rows fit 2048 tokens and complete SelectionPlanJSON through chat EOS."""
    from scripts.inspect_consumer_token_lengths import verify_tokenizer_directory

    manifest = verify_tokenizer_directory(TOKENIZER_DIR)
    for name in ("USE_TORCH", "USE_TF", "USE_FLAX"):
        os.environ[name] = "0"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(TOOLS_DIR.resolve()))
    from transformers import AutoTokenizer

    if version("transformers") != "5.17.0":
        raise RuntimeError("Expected pinned Transformers 5.17.0 for 4B tokenizer preflight")
    raw_tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_DIR.resolve()), local_files_only=True, trust_remote_code=False,
    )
    tokenizer = ListChatTokenizer(raw_tokenizer)
    vocabulary = ByteLevelVocabulary(raw_tokenizer)
    eos = raw_tokenizer.eos_token_id

    summaries = {}
    quote_mapping_totals = {}
    for split in ("train", "dev"):
        encoded = []
        target_lens = []
        total_quotes = 0
        for row in bundle[split]:
            source_input = decode_json(row["messages"][1]["content"])
            approved = decode_json(row["messages"][-1]["content"])
            total_quotes += len(approved["observations"])
            _, passages, _, messages = selection_messages_v2(source_input)
            derived = derive_quote_passage_ids(row)
            if derived["status"] == "draft":
                plan = {"status": "draft", "passages": derived["passages"], "review_topics": []}
            elif derived["status"] == "insufficient_evidence":
                # Preflight checks the exact grammar with one placeholder topic; training requires
                # explicit maintainer approval before adding review_topics or context_passages labels.
                plan = {
                    "status": "insufficient_evidence",
                    "passages": [],
                    "context_passages": [],
                    "review_topics": ["contract"],
                }
            else:
                plan = {"status": "outside_collection", "passages": [], "review_topics": []}
            plan_json = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
            render_selection_v2(plan_json, source_input)
            full_messages = [*messages, {"role": "assistant", "content": plan_json}]
            item = encode_final_assistant(tokenizer, full_messages, 2048)
            prefix = item["prefix_length"]
            response = item["input_ids"][prefix:]
            exact_response = response[:response.index(eos) + 1]
            grammar = SelectionPlanJSON(vocabulary, tuple(passages), prefix, eos)
            if not grammar.complete(exact_response):
                raise RuntimeError(f"Projected v2 plan failed SelectionPlanJSON token DFA on {row['id']}")
            encoded.append(item)
            target_lens.append(len(exact_response))
        summaries[split] = {
            **token_summary(encoded),
            "maximum_prompt_tokens": max(item["prefix_length"] for item in encoded),
            "maximum_response_tokens_through_eos": max(target_lens),
        }
        quote_mapping_totals[split] = {"rows": len(bundle[split]), "approved_quotes_mapped": total_quotes}
    if "torch" in sys.modules:
        raise RuntimeError("Preflight must remain Torch-free")
    return {
        "tokenizer_manifest_sha256": fingerprint(manifest),
        "all_54_rows_fit_2048_without_truncation": True,
        "all_54_projected_plans_complete_SelectionPlanJSON_through_eos": True,
        "quote_mapping": quote_mapping_totals,
        "token_summary": summaries,
        "torch_imported": False,
    }


def _classify_v1_error(raw_content, passages):
    try:
        plan = decode_json(raw_content)
    except ValueError:
        return "invalid_json"
    if not isinstance(plan, dict) or set(plan) != {"status", "passages", "review_topics"}:
        return "unexpected_fields"
    reasons = []
    status, ids, topics = plan["status"], plan["passages"], plan["review_topics"]
    if not isinstance(topics, list) or len(set(topics)) != len(topics):
        reasons.append("duplicate_review_topic")
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        reasons.append("duplicate_passage")
    if (status == "draft") != bool(ids):
        reasons.append("route_passage_mismatch")
    if isinstance(ids, list) and any(item not in passages for item in ids):
        reasons.append("unknown_passage_id")
    return "+".join(reasons) or "schema_validation_error"


def _stream_completion(port, body_bytes):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body_bytes,
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            return {
                "http_status": response.status,
                "content": response.read().decode("utf-8", errors="replace")[:500],
                "finish_reason": None,
                "done": False,
                "transport_error": f"http_{response.status}",
            }
        chunks, finish, done = [], None, False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = line[6:].strip()
            if event == b"[DONE]":
                done = True
                break
            packet = decode_json(event)
            choices = packet.get("choices", [])
            if choices:
                finish = choices[0].get("finish_reason") or finish
                text = choices[0].get("delta", {}).get("content")
                if text:
                    chunks.append(text)
        return {
            "http_status": 200,
            "content": "".join(chunks),
            "finish_reason": finish,
            "done": done,
            "transport_error": None,
        }
    except Exception as error:
        return {
            "http_status": None,
            "content": "",
            "finish_reason": None,
            "done": False,
            "transport_error": type(error).__name__,
        }
    finally:
        conn.close()


def _quote_coverage(answer, approved):
    """Report mechanical substring overlap with gold verbatim quotes (not semantic grading)."""
    gold_obs = approved["observations"]
    if not gold_obs:
        return {"gold_quotes": 0, "matched_gold_quotes": 0, "all_gold_quotes_covered": None}
    delivered_quotes = [
        (item["source_id"], " ".join(item["quote"].split()))
        for item in answer.get("observations", [])
    ]
    matched = 0
    for obs in gold_obs:
        needle = " ".join(obs["quote"].split())
        if any(sid == obs["source_id"] and needle in text for sid, text in delivered_quotes):
            matched += 1
    return {
        "gold_quotes": len(gold_obs),
        "matched_gold_quotes": matched,
        "all_gold_quotes_covered": matched == len(gold_obs),
    }


def run_live_2b_dev_comparison(bundle, port):
    """Run matched v1 vs v2 comparison on all 17 approved DEV cases using local Qwen3.5-2B."""
    env = {**os.environ, "LLAMA_CACHE": str(DEST / "cache")}
    cmd = server_command(port=port, context=4096, threads=2, model_key="2b")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    alias = MODEL_CONFIGS["2b"]["alias"]
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = resp.read()
                conn.close()
                if resp.status == 200 and json.loads(body).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("llama-server did not become healthy")

        arms = {}
        for arm in ("v1_baseline", "v2_candidate"):
            cases = []
            for index, row in enumerate(bundle["dev"], start=1):
                started = time.monotonic()
                source_input = decode_json(row["messages"][1]["content"])
                approved = decode_json(row["messages"][-1]["content"])
                gold_status = approved["status"]
                entry = {
                    "id": row["id"],
                    "category": row["category"],
                    "task": row["task"],
                    "gold_status": gold_status,
                }
                try:
                    if arm == "v1_baseline":
                        _, passages, inventory = prepare_v1(source_input)
                        messages = [
                            {"role": "system", "content": V1_SYSTEM},
                            {"role": "user", "content": canonical({"question": source_input["scenario"], "passages": inventory}).decode()},
                        ]
                        schema = schema_v1(passages)
                    else:
                        _, passages, _, messages = selection_messages_v2(source_input)
                        schema = selection_schema_v2(passages)
                except SelectionError as error:
                    entry.update(
                        prepared=False,
                        completed_generation=False,
                        mechanical_pass=False,
                        error_reason="input_preparation_error",
                        error_detail=str(error),
                        route_matches_gold=False,
                        raw_plan=None,
                        delivered_answer=None,
                        anchors=[],
                        quote_coverage=_quote_coverage({}, approved),
                        elapsed_seconds=round(time.monotonic() - started, 3),
                    )
                    cases.append(entry)
                    print(f"[{arm}] {index:2d}/17 {row['id']} PREP_FAIL ({error})", flush=True)
                    continue

                payload = {
                    **SETTINGS,
                    "model": alias,
                    "messages": messages,
                    "response_format": {"type": "json_schema", "schema": schema},
                }
                # v1 reproduces scripts/run_consumer_evidence_selection.py's canonical() wire;
                # v2 preserves schema property insertion order so status stays first in GBNF.
                body_bytes = canonical(payload) if arm == "v1_baseline" else serialize_selection_request_v2(payload)
                raw = _stream_completion(port, body_bytes)
                completed = raw["http_status"] == 200 and raw["done"] and raw["finish_reason"] == "stop"
                delivered, anchors, err_reason, err_detail = None, [], None, None
                if completed:
                    try:
                        if arm == "v1_baseline":
                            delivered, anchors = render_v1(raw["content"], source_input)
                        else:
                            delivered, anchors = render_selection_v2(raw["content"], source_input)
                    except (ValueError, SelectionError) as error:
                        err_reason = _classify_v1_error(raw["content"], passages)
                        err_detail = str(error)
                else:
                    err_reason = raw["transport_error"] or "incomplete_generation"
                    err_detail = f"http={raw['http_status']} finish={raw['finish_reason']} done={raw['done']}"

                raw_status = None
                try:
                    raw_status = decode_json(raw["content"]).get("status")
                except Exception:
                    pass
                entry.update(
                    prepared=True,
                    completed_generation=completed,
                    mechanical_pass=delivered is not None,
                    error_reason=err_reason,
                    error_detail=err_detail,
                    raw_status=raw_status,
                    route_matches_gold=(delivered is not None and delivered["status"] == gold_status),
                    raw_status_matches_gold=(raw_status == gold_status),
                    raw_plan=raw["content"],
                    delivered_answer=delivered,
                    anchors=anchors,
                    quote_coverage=_quote_coverage(delivered or {}, approved),
                    elapsed_seconds=round(time.monotonic() - started, 3),
                )
                cases.append(entry)
                state = "PASS" if delivered is not None else f"FAIL:{err_reason}"
                cov = entry["quote_coverage"]
                cov_str = f"{cov['matched_gold_quotes']}/{cov['gold_quotes']}" if cov["gold_quotes"] else "abst"
                print(
                    f"[{arm}] {index:2d}/17 {row['id']} {state} status={raw_status}/{gold_status} "
                    f"gold_quotes={cov_str} ({entry['elapsed_seconds']}s)",
                    flush=True,
                )

            draft_cases = [c for c in cases if c["gold_status"] == "draft"]
            abst_cases = [c for c in cases if c["gold_status"] == "insufficient_evidence"]
            failure_reasons = {}
            for c in cases:
                if c["error_reason"]:
                    failure_reasons[c["error_reason"]] = failure_reasons.get(c["error_reason"], 0) + 1
            arms[arm] = {
                "protocol": V1_PROTOCOL if arm == "v1_baseline" else V2_PROTOCOL,
                "summary": {
                    "attempted": len(cases),
                    "prepared": sum(c["prepared"] for c in cases),
                    "completed_generation": sum(c["completed_generation"] for c in cases),
                    "mechanical_pass": sum(c["mechanical_pass"] for c in cases),
                    "route_matches_gold_delivered": sum(c["route_matches_gold"] for c in cases),
                    "route_matches_gold_raw": sum(c.get("raw_status_matches_gold", False) for c in cases),
                    "draft_mechanical_pass": sum(c["mechanical_pass"] for c in draft_cases),
                    "draft_all_gold_quotes_covered": sum(
                        bool(c["quote_coverage"]["all_gold_quotes_covered"]) for c in draft_cases
                    ),
                    "draft_gold_quotes_matched": sum(c["quote_coverage"]["matched_gold_quotes"] for c in draft_cases),
                    "draft_gold_quotes_total": sum(c["quote_coverage"]["gold_quotes"] for c in draft_cases),
                    "abstention_mechanical_pass": sum(c["mechanical_pass"] for c in abst_cases),
                    "abstention_with_historical_context": sum(
                        bool(c["delivered_answer"] and c["delivered_answer"].get("historical_context"))
                        for c in abst_cases
                    ),
                    "failure_reasons": failure_reasons,
                },
                "cases": cases,
            }
        return arms
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18088)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/generative/consumer_evidence_selection_v2_dev_verification_2026_12_06.json",
    )
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    bundle = load_training_bundle(BUNDLE, expected_sha256=BUNDLE_SHA256)
    preflight = run_4b_tokenizer_preflight(bundle)
    print(json.dumps({"stage": "4b_preflight_passed", **preflight["quote_mapping"]}, indent=2), flush=True)

    live_2b = None
    if not args.preflight_only:
        live_2b = run_live_2b_dev_comparison(bundle, args.port)

    report = {
        "version": "consumer_evidence_selection_v2_dev_verification_v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "bundle_sha256": BUNDLE_SHA256,
            "train_rows": len(bundle["train"]),
            "dev_rows": len(bundle["dev"]),
            "reserved_sets_touched": False,
            "existing_adapters_promoted": False,
            "note": (
                "Development-split verification only. Mechanical pass and gold-quote overlap "
                "are reported separately from semantic legal quality and do not establish fresh-family acceptance."
            ),
        },
        "implementation_sha256": {
            "bharat_legal_ai/consumer_evidence_selection.py": _file_sha(ROOT / "bharat_legal_ai/consumer_evidence_selection.py"),
            "bharat_legal_ai/consumer_evidence_selection_v2.py": _file_sha(ROOT / "bharat_legal_ai/consumer_evidence_selection_v2.py"),
            "scripts/verify_consumer_selection_v2_dev.py": _file_sha(Path(__file__).resolve()),
        },
        "pinned_4b_tokenizer_and_dfa_preflight": preflight,
        "matched_local_2b_dev_comparison": {
            "model": MODEL_CONFIGS["2b"]["source_model"],
            "gguf_sha256": MODEL_CONFIGS["2b"]["sha256"],
            "settings": SETTINGS,
            "arms": live_2b,
        } if live_2b is not None else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved verification receipt: {args.output}", flush=True)
    if live_2b is not None:
        print(json.dumps({arm: data["summary"] for arm, data in live_2b.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
