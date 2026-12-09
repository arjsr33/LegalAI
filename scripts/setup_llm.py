#!/usr/bin/env python3
"""Install a pinned text-only Qwen CPU runtime inside this project, or benchmark it."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models/generative"
MODEL_REPO = "lmstudio-community/Qwen3.5-2B-GGUF"
MODEL_REVISION = "bb84e11355a036e28f080c7793fa6d22b7c4e344"
MODEL_NAME = "Qwen3.5-2B-Q4_K_M.gguf"
MODEL_BYTES = 1270808032
MODEL_SHA256 = "0bfe35afc9f05b7fac3fa04925e051ac7939a42a8a17ea11afc99701bea826cc"
RUNTIME_TAG = "b12810"
ARCHIVE_NAME = "llama-b12810-bin-ubuntu-x64.tar.gz"
ARCHIVE_SHA256 = "63b94be37dcc34cb4933554d4f998e9649841b23da7ffc71d1f66d63762464d7"
ARCHIVE_BYTES = 23465392
RUNTIME = DEST / "runtime" / f"llama-{RUNTIME_TAG}"
MODEL = DEST / MODEL_NAME
ALIAS = "qwen3.5-2b-local"
MODEL_CONFIGS = {
    "2b": {"source_model": "Qwen/Qwen3.5-2B", "repo": MODEL_REPO,
           "revision": MODEL_REVISION, "name": MODEL_NAME, "bytes": MODEL_BYTES,
           "sha256": MODEL_SHA256, "alias": ALIAS, "folder": "", "context": 6144},
    "4b": {"source_model": "Qwen/Qwen3.5-4B", "repo": "lmstudio-community/Qwen3.5-4B-GGUF",
           "revision": "f9f88ac3e234be915e23811a6d28ea287bdb927e",
           "name": "Qwen3.5-4B-Q4_K_M.gguf", "bytes": 2707513696,
           "sha256": "25082a7dd3776cc3c741c6347d3bd04523f05796607b3fbc32fa3a25dfa1418c",
           "alias": "qwen3.5-4b-candidate", "folder": "candidates/qwen3.5-4b", "context": 4096},
}


def model_config(model_key="2b"):
    if model_key not in MODEL_CONFIGS:
        raise ValueError("Choose the pinned 2b or 4b model")
    config = dict(MODEL_CONFIGS[model_key])
    config["directory"] = DEST / config["folder"]
    config["path"] = config["directory"] / config["name"]
    return config


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download(url, path, expected_sha256, expected_bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size == expected_bytes and sha256(path) == expected_sha256:
            print(f"Verified existing {path.name}", flush=True)
            return
        raise ValueError(f"Existing {path} differs from its published checksum; inspect it before retrying")
    if not shutil.which("curl"):
        raise RuntimeError("curl is required for a resumable download")
    part = path.with_name(path.name + ".part")
    print(f"Downloading {path.name} ({expected_bytes / 1e9:.2f} GB) to the project drive...", flush=True)
    if not part.exists() or part.stat().st_size != expected_bytes:
        subprocess.run(["curl", "--fail", "--location", "--connect-timeout", "10", "--max-time", "1800",
                        "--continue-at", "-", "--output", str(part), url], check=True)
    if part.stat().st_size != expected_bytes or sha256(part) != expected_sha256:
        raise ValueError(f"Download checksum/size mismatch: {part}; it has not been installed")
    part.replace(path)
    print(f"Verified publisher SHA-256: {path.name}", flush=True)


def install(model_key="2b"):
    config = model_config(model_key)
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("This pinned runtime is for Linux x86_64 CPUs")
    if shutil.disk_usage(ROOT).free < config["bytes"] + 512 * 1024 ** 2 and not config["path"].exists():
        raise RuntimeError("The project drive needs the model size plus at least 512 MiB free")
    archive_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/{ARCHIVE_NAME}"
    archive = DEST / "downloads" / ARCHIVE_NAME
    download(archive_url, archive, ARCHIVE_SHA256, ARCHIVE_BYTES)
    if not (RUNTIME / "llama-server").is_file():
        RUNTIME.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as package:
            package.extractall(RUNTIME.parent, filter="data")
    version_result = subprocess.run([str(RUNTIME / "llama-server"), "--version"], check=True,
                                    capture_output=True, text=True)
    version = (version_result.stdout + version_result.stderr).strip()
    model_url = f"https://huggingface.co/{config['repo']}/resolve/{config['revision']}/{config['name']}"
    download(model_url, config["path"], config["sha256"], config["bytes"])
    manifest = {"installed_at_utc": datetime.now(timezone.utc).isoformat(), "status": "downloaded_and_checksum_verified",
                "purpose": "Optional pretrained explanation layer; independently trained rhetorical-role classifier remains separate",
                "source_model": config["source_model"], "model_repo": config["repo"], "revision": config["revision"],
                "model_file": str(config["path"].relative_to(ROOT)), "bytes": config["bytes"], "sha256": config["sha256"],
                "quantization": "Q4_K_M", "license": "Apache-2.0", "text_only": True,
                "model_url": model_url, "model_card_url": f"https://huggingface.co/{config['source_model']}",
                "quantizer_card_url": f"https://huggingface.co/{config['repo']}",
                "runtime": {"name": "llama.cpp", "release": RUNTIME_TAG, "version_output": version,
                            "license": "MIT", "archive_url": archive_url, "archive_bytes": ARCHIVE_BYTES,
                            "archive_sha256": ARCHIVE_SHA256, "server_binary": str((RUNTIME / "llama-server").relative_to(ROOT))},
                "server": {"base_url": "http://127.0.0.1:8081/v1", "model_alias": config["alias"],
                           "context_tokens": config["context"], "cpu_threads": 2, "batch_threads": 2,
                           "parallel_requests": 1, "gpu_layers": 0, "enable_thinking": False},
                "limitations": ["Pretrained model; not trained or validated as a source of Indian legal advice.",
                                "Generated explanations need source grounding and human review.",
                                "No vision projector is downloaded; use extracted text, not image prompts."]}
    manifest_path = config["directory"] / "source_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("source_model", "model_repo", "revision", "sha256", "bytes"):
            if previous.get(key) != manifest[key]:
                raise ValueError(f"Existing model manifest differs at {key}; preserve and inspect it")
        print("Preserved existing matching source manifest", flush=True)
    else:
        save_json(manifest_path, manifest)
    print(f"Ready. Start loopback only: python3 scripts/start_llm.py --model {model_key}", flush=True)


def server_command(port=8081, context=None, threads=2, model_key="2b", ubatch=None,
                   lora_path=None, lora_sha256=None, alias=None):
    config = model_config(model_key)
    context = config["context"] if context is None else context
    ubatch = (64 if model_key == "4b" else 128) if ubatch is None else ubatch
    if not config["path"].is_file() or not (RUNTIME / "llama-server").is_file():
        raise RuntimeError("Local Qwen files are missing. Run python3 scripts/setup_llm.py first")
    if config["path"].stat().st_size != config["bytes"]:
        raise ValueError("Model size differs from the verified installation")
    if not 1024 <= context <= 16384 or not 1 <= threads <= 4 or not 1024 <= port <= 65535:
        raise ValueError("Use context 1024..16384, CPU threads 1..4, and port 1024..65535")
    if ubatch not in (32, 64, 128, 256):
        raise ValueError("Use an ubatch of 32, 64, 128 or 256")
    cmd = [str(RUNTIME / "llama-server"), "--model", str(config["path"]), "--alias", alias or config["alias"],
           "--host", "127.0.0.1", "--port", str(port), "--ctx-size", str(context),
           "--threads", str(threads), "--threads-batch", str(threads), "--parallel", "1",
           "--gpu-layers", "0", "--batch-size", "256", "--ubatch-size", str(ubatch),
           "--poll", "0", "--poll-batch", "0", "--jinja", "--reasoning", "off",
           "--cors-origins", "localhost", "--n-predict", "650"]
    if lora_path is not None:
        resolved = Path(lora_path).resolve()
        if not resolved.is_relative_to(DEST.resolve()):
            raise ValueError("LoRA GGUF path must stay inside models/generative")
        if not resolved.is_file():
            raise RuntimeError(f"LoRA GGUF file not found: {resolved}")
        if not lora_sha256 or sha256(resolved) != lora_sha256:
            raise ValueError("LoRA GGUF checksum is required and must match the verified SHA-256")
        cmd.extend(["--lora", str(resolved)])
    return cmd


def run_server():
    parser = argparse.ArgumentParser(description="Serve the local Qwen explanation model on loopback only")
    parser.add_argument("--model", choices=MODEL_CONFIGS, default="2b")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--ubatch", type=int, default=None)
    parser.add_argument("--lora", type=Path, default=None, help="Optional verified GGUF LoRA inside models/generative")
    parser.add_argument("--lora-sha256", type=str, default=None, help="Required SHA-256 hex digest when --lora is set")
    parser.add_argument("--alias", type=str, default=None, help="Optional model alias override")
    args = parser.parse_args()
    lora_path = args.lora or (Path(os.environ["LOCAL_LLM_LORA"]) if os.environ.get("LOCAL_LLM_LORA") else None)
    lora_sha = args.lora_sha256 or os.environ.get("LOCAL_LLM_LORA_SHA256")
    try:
        command = server_command(args.port, args.context, args.threads, args.model, args.ubatch,
                                 lora_path=lora_path, lora_sha256=lora_sha, alias=args.alias)
        os.environ.setdefault("LLAMA_CACHE", str(DEST / "cache"))
        config = model_config(args.model)
        shown_alias = args.alias or config["alias"]
        lora_note = f" ; lora={Path(lora_path).name}" if lora_path else ""
        print(f"Starting {shown_alias}: http://127.0.0.1:{args.port}/v1 ; CPU {args.threads} threads ; context {args.context or config['context']}{lora_note}", flush=True)
        os.execv(command[0], command)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


def benchmark(port=8081, model_key="2b", report_path=None):
    config = model_config(model_key)
    report_path = Path(report_path) if report_path else config["directory"] / "cpu_benchmark.json"
    if report_path.exists():
        raise ValueError("Benchmark report already exists; use a new --report path to preserve it")
    base = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(base + "/health", timeout=5) as response:
        health = json.load(response)
    if health.get("status") != "ok":
        raise RuntimeError("The Qwen server is not ready yet")
    payload = {"model": config["alias"], "stream": True, "stream_options": {"include_usage": True},
               "max_tokens": 160, "temperature": 0.1, "seed": 42, "timings": True,
               "chat_template_kwargs": {"enable_thinking": False}, "messages": [
                   {"role": "system", "content": "Explain only the supplied fictional source in two brief sentences. Cite [S1]. Do not add laws, rights, deadlines or legal advice."},
                   {"role": "user", "content": "Source S1 (fictional test fixture): The builder promised possession by June 2015. The home was not delivered. The commission directed the builder to refund the buyer's payments with simple interest at 9 percent per year. Question: What did the commission order?"}]}
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    started, first_token, pieces, usage, timings = time.perf_counter(), None, [], {}, {}
    with urllib.request.urlopen(request, timeout=240) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            packet = json.loads(data)
            usage = packet.get("usage") or usage
            timings = packet.get("timings") or timings
            for choice in packet.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    if first_token is None:
                        first_token = time.perf_counter()
                    pieces.append(content)
    ended = time.perf_counter()
    if not pieces:
        raise RuntimeError("The server returned no answer content")
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")), "unknown")
    report = {"measured_at_utc": datetime.now(timezone.utc).isoformat(), "model": config["alias"],
              "model_sha256": config["sha256"],
              "hardware": {"cpu_model": cpu_model, "logical_cpus": os.cpu_count(), "backend": "CPU-only"},
              "fixture": "short synthetic legal passage; performance check, not a legal accuracy evaluation",
              "wall_seconds": round(ended - started, 4),
              "time_to_first_content_seconds": round(first_token - started, 4),
              "usage": usage, "server_timings": timings, "response": "".join(pieces),
              "request_parameters": {key: value for key, value in payload.items() if key != "messages"}}
    if usage.get("completion_tokens") and ended > first_token:
        report["observed_generation_tokens_per_second"] = round(max(0, usage["completion_tokens"] - 1) / (ended - first_token), 3)
    save_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Print installed provenance without downloading")
    mode.add_argument("--benchmark", action="store_true", help="Measure a short request against the already-running local server")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model", choices=MODEL_CONFIGS, default="2b")
    parser.add_argument("--report", type=Path, help="New benchmark report path; existing reports are never overwritten")
    args = parser.parse_args()
    try:
        if args.status:
            print((model_config(args.model)["directory"] / "source_manifest.json").read_text(encoding="utf-8"))
        elif args.benchmark:
            benchmark(args.port, args.model, args.report)
        else:
            install(args.model)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
