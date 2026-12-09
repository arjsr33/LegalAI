#!/usr/bin/env python3
"""Verify quantized llama-server b12810 --lora serving parity against PyTorch bf16 Stage 3C Epoch 4."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bharat_legal_ai.answers import LocalAnswerModel
from bharat_legal_ai.consumer_evidence_selection_v3 import (
    render_selection_v3,
    selection_messages_v3,
    selection_schema_v2,
)
from bharat_legal_ai.consumer_selection_v2_training import sanity_fixtures_v2


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _proc_mem_mb(pid: int) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, val = line.split(":", 1)
                kb = int(val.strip().split()[0])
                out[k] = round(kb / 1024.0, 1)
    except OSError:
        pass
    return out


class LlamaServerHandle:
    def __init__(self, server_bin: Path, model_path: Path, lora_path: Path | None, port: int, threads: int, log_path: Path):
        self.server_bin = server_bin.resolve()
        self.model_path = model_path.resolve()
        self.lora_path = lora_path.resolve() if lora_path else None
        self.port = port
        self.threads = threads
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.load_seconds = 0.0
        self.lora_tensors_loaded = 0

    def __enter__(self) -> "LlamaServerHandle":
        cmd = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--alias", "qwen3.5-4b-v3-lora" if self.lora_path else "qwen3.5-4b-base",
            "--ctx-size", "4096",
            "--threads", str(self.threads),
            "--parallel", "1",
            "--jinja",
            "--reasoning-budget", "0",
            "--no-ui",
            "-lv", "4",
        ]
        if self.lora_path is not None:
            cmd.extend(["--lora", str(self.lora_path)])
        env = os.environ.copy()
        lib_dir = str(self.server_bin.parent)
        env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        t0 = time.monotonic()
        self._log_file = self.log_path.open("wb")
        self.proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, env=env)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready = False
        for _ in range(180):
            if self.proc.poll() is not None:
                break
            try:
                with opener.open(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.0)
        self.load_seconds = round(time.monotonic() - t0, 2)
        if not ready:
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            self.__exit__(None, None, None)
            raise RuntimeError(f"llama-server failed to become ready (rc={self.proc.poll()}):\n{tail}")
        log_txt = self.log_path.read_text(encoding="utf-8", errors="replace")
        for line in log_txt.splitlines():
            if "loaded " in line and "tensors from lora file" in line:
                parts = line.split("loaded ", 1)[1].split()
                if parts and parts[0].isdigit():
                    self.lora_tensors_loaded = int(parts[0])
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
            self.proc = None
        if hasattr(self, "_log_file") and self._log_file:
            self._log_file.close()


def run_case(lm: LocalAnswerModel, cid: str, source_input: dict[str, Any]) -> dict[str, Any]:
    _, passages, _, messages = selection_messages_v3(source_input)
    schema = selection_schema_v2(passages)
    stats: dict[str, Any] = {}
    t0 = time.monotonic()
    raw_text = ""
    err: str | None = None
    plan: dict[str, Any] | None = None
    rendered: dict[str, Any] | None = None
    mechanical_pass = False
    try:
        raw_text = "".join(lm.stream_selection_v3(messages, schema, stats=stats)).strip()
        plan = json.loads(raw_text)
        rendered = render_selection_v3(raw_text, source_input)["answer"]
        mechanical_pass = bool(stats.get("stream_completed", False))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    latency_s = round(time.monotonic() - t0, 3)
    return {
        "id": cid,
        "latency_s": latency_s,
        "stream_completed": bool(stats.get("stream_completed", False)),
        "usage": stats.get("usage"),
        "mechanical_pass": mechanical_pass,
        "raw_text": raw_text,
        "predicted_plan": plan,
        "rendered_answer": rendered,
        "error": err,
    }


def _f1(pred: list[str], gold: list[str]) -> tuple[float, float]:
    ps, gs = set(pred), set(gold)
    if not gs:
        return (1.0, 1.0) if not ps else (0.0, 0.0)
    inter = len(ps & gs)
    rec = inter / len(gs)
    prec = inter / len(ps) if ps else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return rec, f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", type=Path, default=Path("models/generative/runtime/llama-b12810/llama-server"))
    ap.add_argument("--base-gguf", type=Path, default=Path("models/generative/candidates/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf.part"))
    ap.add_argument("--lora-gguf", type=Path, default=Path("models/generative/adapters/bharat_legal_v3_lora_f16.gguf"))
    ap.add_argument("--dev-file", type=Path, default=Path("data/processed/consumer_evidence_selection_v3_stage3c/stage3c_v3_dev_17.json"))
    ap.add_argument("--pytorch-eval", type=Path, default=Path("data/processed/consumer_evidence_selection_v3_stage3c/colab_results/eval_epoch_4.json"))
    ap.add_argument("--output", type=Path, default=Path("reports/generative/consumer_evidence_selection_v3_llamacpp_parity_2026_12_08.json"))
    ap.add_argument("--port", type=int, default=18499)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    print("Verifying SHA-256 hashes of base GGUF and LoRA GGUF...", flush=True)
    base_sha = _sha256_file(args.base_gguf)
    lora_sha = _sha256_file(args.lora_gguf)
    print(f"  base_gguf sha256: {base_sha}", flush=True)
    print(f"  lora_gguf sha256: {lora_sha}", flush=True)
    assert base_sha == "25082a7dd3776cc3c741c6347d3bd04523f05796607b3fbc32fa3a25dfa1418c", (
        f"Unexpected base GGUF SHA-256: {base_sha}"
    )

    dev_rows = json.loads(args.dev_file.read_text(encoding="utf-8"))["rows"]
    pt_eval = json.loads(args.pytorch_eval.read_text(encoding="utf-8"))
    pt_dev_by_id = {r["id"]: r for r in pt_eval["dev_outputs"]}
    pt_san_by_id = {r["id"]: r for r in pt_eval["sanity_outputs"]}
    san_rows = sanity_fixtures_v2()

    # 1. Run all 17 DEV + 4 sanity cases on llama-server b12810 WITH --lora
    lora_dev_results = []
    lora_san_results = []
    with LlamaServerHandle(
        args.server_bin, args.base_gguf, args.lora_gguf, args.port, args.threads, Path("/tmp/llama_v3_lora_parity.log")
    ) as srv:
        mem_loaded = _proc_mem_mb(srv.proc.pid)
        print(
            f"llama-server --lora ready in {srv.load_seconds}s | lora_tensors={srv.lora_tensors_loaded} | mem={mem_loaded}",
            flush=True,
        )
        lm = LocalAnswerModel(base_url=f"http://127.0.0.1:{args.port}")
        for idx, row in enumerate(dev_rows, 1):
            res = run_case(lm, row["id"], row["source_input"])
            pt = pt_dev_by_id[row["id"]]
            gold = row["target_plan"]
            res["gold_status"] = gold["status"]
            res["gold_passages"] = gold.get("passages", [])
            res["pytorch_plan"] = pt["predicted_plan"]
            res["route_matches_gold"] = bool(res["predicted_plan"] and res["predicted_plan"].get("status") == gold["status"])
            res["route_matches_pytorch"] = bool(
                res["predicted_plan"] and res["predicted_plan"].get("status") == pt["predicted_plan"].get("status")
            )
            res["plan_exact_matches_pytorch"] = res["predicted_plan"] == pt["predicted_plan"]
            lora_dev_results.append(res)
            print(
                f"  [DEV {idx:02d}/17] {row['id']:26s} {res['latency_s']:6.2f}s mech={res['mechanical_pass']} "
                f"llama={res['predicted_plan']} | pt={pt['predicted_plan']}",
                flush=True,
            )
        for idx, row in enumerate(san_rows, 1):
            res = run_case(lm, row["id"], row["source_input"])
            pt = pt_san_by_id[row["id"]]
            res["expected_status"] = row["expected_status"]
            res["expected_passages"] = row.get("expected_passages", [])
            res["forbidden_passages"] = row.get("forbidden_passages", [])
            res["pytorch_plan"] = pt["predicted_plan"]
            res["route_matches_expected"] = bool(
                res["predicted_plan"] and res["predicted_plan"].get("status") == row["expected_status"]
            )
            res["route_matches_pytorch"] = bool(
                res["predicted_plan"] and res["predicted_plan"].get("status") == pt["predicted_plan"].get("status")
            )
            lora_san_results.append(res)
            print(
                f"  [SAN {idx:02d}/04] {row['id']:34s} {res['latency_s']:6.2f}s mech={res['mechanical_pass']} "
                f"llama={res['predicted_plan']} | pt={pt['predicted_plan']}",
                flush=True,
            )
        mem_peak = _proc_mem_mb(srv.proc.pid)
        lora_load_s = srv.load_seconds
        lora_tensors_loaded = srv.lora_tensors_loaded

    # 2. Control check WITHOUT --lora (2 substantive DEV + 2 outside_collection sanity)
    control_cases = [
        (dev_rows[0]["id"], "draft", dev_rows[0]["source_input"]),
        (dev_rows[1]["id"], "draft", dev_rows[1]["source_input"]),
        (san_rows[0]["id"], "outside_collection", san_rows[0]["source_input"]),
        (san_rows[1]["id"], "outside_collection", san_rows[1]["source_input"]),
    ]
    base_control_results = []
    with LlamaServerHandle(
        args.server_bin, args.base_gguf, None, args.port + 1, args.threads, Path("/tmp/llama_v3_base_control.log")
    ) as srv:
        base_mem = _proc_mem_mb(srv.proc.pid)
        print(f"llama-server base-only ready in {srv.load_seconds}s | mem={base_mem}", flush=True)
        lm = LocalAnswerModel(base_url=f"http://127.0.0.1:{args.port + 1}")
        for cid, exp_status, src_in in control_cases:
            res = run_case(lm, cid, src_in)
            res["expected_status"] = exp_status
            res["route_matches_expected"] = bool(res["predicted_plan"] and res["predicted_plan"].get("status") == exp_status)
            base_control_results.append(res)
            print(
                f"  [BASE CTRL] {cid:34s} {res['latency_s']:6.2f}s expected={exp_status} got={res['predicted_plan']}",
                flush=True,
            )
        base_load_s = srv.load_seconds

    # Aggregate metrics
    dev_mech = sum(1 for r in lora_dev_results if r["mechanical_pass"])
    dev_route_gold = sum(1 for r in lora_dev_results if r["route_matches_gold"])
    dev_route_pt = sum(1 for r in lora_dev_results if r["route_matches_pytorch"])
    dev_plan_exact_pt = sum(1 for r in lora_dev_results if r["plan_exact_matches_pytorch"])
    draft_rows = [r for r in lora_dev_results if r["gold_status"] == "draft"]
    abst_rows = [r for r in lora_dev_results if r["gold_status"] == "insufficient_evidence"]
    draft_route_ok = sum(1 for r in draft_rows if r["route_matches_gold"])
    abst_route_ok = sum(1 for r in abst_rows if r["route_matches_gold"])
    abst_with_ctx = sum(
        1 for r in abst_rows
        if r["route_matches_gold"] and r["predicted_plan"] and len(r["predicted_plan"].get("context_passages", [])) > 0
    )
    recs, f1s, pt_jacc = [], [], []
    for r in draft_rows:
        pred_p = (r["predicted_plan"] or {}).get("passages", [])
        rec, f1 = _f1(pred_p, r["gold_passages"])
        recs.append(rec)
        f1s.append(f1)
        pt_p = set((r["pytorch_plan"] or {}).get("passages", []))
        lp = set(pred_p)
        pt_jacc.append(len(lp & pt_p) / len(lp | pt_p) if (lp | pt_p) else 1.0)

    san_mech = sum(1 for r in lora_san_results if r["mechanical_pass"])
    san_outside_pass = sum(
        1 for r in lora_san_results
        if r["expected_status"] == "outside_collection" and r["route_matches_expected"] and r["mechanical_pass"]
    )
    san_adv_pass = sum(
        1 for r in lora_san_results
        if r["expected_status"] == "draft"
        and r["mechanical_pass"]
        and r["predicted_plan"]
        and r["predicted_plan"].get("status") == "draft"
        and all(p in r["predicted_plan"].get("passages", []) for p in r["expected_passages"])
        and all(p not in r["predicted_plan"].get("passages", []) for p in r["forbidden_passages"])
    )
    all_latencies = [r["latency_s"] for r in lora_dev_results + lora_san_results]

    parity_passed = (
        lora_tensors_loaded == 256
        and dev_mech == 17
        and san_mech == 4
        and dev_route_pt >= 16
        and draft_route_ok >= 13
        and abst_route_ok == 3
        and san_outside_pass == 2
    )

    report = {
        "version": "consumer_evidence_selection_v3_llamacpp_parity_v1",
        "date": "2026-12-08",
        "status": "quantized_llamacpp_lora_parity_passed" if parity_passed else "quantized_llamacpp_lora_parity_failed",
        "runtime": {
            "binary": str(args.server_bin),
            "version": "llama.cpp b12810",
            "threads": args.threads,
            "ctx_size": 4096,
            "base_gguf": str(args.base_gguf),
            "base_gguf_sha256": base_sha,
            "lora_gguf": str(args.lora_gguf),
            "lora_gguf_bytes": args.lora_gguf.stat().st_size,
            "lora_gguf_sha256": lora_sha,
            "lora_tensors_loaded": lora_tensors_loaded,
            "lora_load_seconds": lora_load_s,
            "base_load_seconds": base_load_s,
            "lora_mem_after_load_mb": mem_loaded,
            "lora_mem_peak_mb": mem_peak,
            "base_mem_mb": base_mem,
        },
        "parity_summary": {
            "parity_passed": parity_passed,
            "dev_total": 17,
            "dev_mechanical_pass": dev_mech,
            "dev_route_matches_gold": dev_route_gold,
            "dev_route_matches_pytorch_bf16": dev_route_pt,
            "dev_plan_exact_matches_pytorch_bf16": dev_plan_exact_pt,
            "dev_draft_route_ok": draft_route_ok,
            "dev_draft_total": len(draft_rows),
            "dev_draft_mean_recall": round(statistics.mean(recs), 4),
            "dev_draft_mean_f1": round(statistics.mean(f1s), 4),
            "dev_draft_mean_jaccard_vs_pytorch": round(statistics.mean(pt_jacc), 4),
            "dev_abst_route_ok": abst_route_ok,
            "dev_abst_with_context": abst_with_ctx,
            "sanity_mechanical_pass": san_mech,
            "sanity_outside_collection_pass": san_outside_pass,
            "sanity_adversarial_pass": san_adv_pass,
            "pytorch_bf16_reference": pt_eval["scores"],
            "latency_seconds": {
                "min": round(min(all_latencies), 3),
                "median": round(statistics.median(all_latencies), 3),
                "mean": round(statistics.mean(all_latencies), 3),
                "max": round(max(all_latencies), 3),
            },
            "base_without_lora_control": {
                "total": len(base_control_results),
                "route_matches_expected": sum(1 for r in base_control_results if r["route_matches_expected"]),
                "cases": [
                    {
                        "id": r["id"],
                        "expected_status": r["expected_status"],
                        "predicted_status": (r["predicted_plan"] or {}).get("status"),
                        "latency_s": r["latency_s"],
                    }
                    for r in base_control_results
                ],
            },
        },
        "dev_results": lora_dev_results,
        "sanity_results": lora_san_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== PARITY SUMMARY ===", flush=True)
    print(json.dumps(report["parity_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
