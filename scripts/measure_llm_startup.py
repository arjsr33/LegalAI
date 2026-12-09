#!/usr/bin/env python3
"""Start a private candidate CPU server and record startup/memory plus a tiny probe.

The server is deliberately left running on loopback for subsequent development
checks. Its PID and exact configuration are recorded for explicit cleanup.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from setup_llm import ROOT, benchmark, model_config, save_json, server_command, sha256


def process_memory(pid):
    values = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "VmHWM", "VmSize", "VmSwap"):
            values[key + "_kib"] = int(value.split()[0])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("2b", "4b"), default="4b")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--context", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = model_config(args.model)
    report_path = args.report.resolve()
    probe_path = report_path.with_name(report_path.stem + "_tiny_probe.json")
    log_path = report_path.with_suffix(".server.log")
    if any(path.exists() for path in (report_path, probe_path, log_path)):
        raise ValueError("Use unused report/log paths; previous measurements are preserved")
    command = server_command(args.port, args.context, args.threads, args.model)
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", args.port)) == 0:
            raise ValueError("The benchmark port is occupied; do not reuse an unknown server")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("LLAMA_CACHE", str(ROOT / "models/generative/cache"))
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, env=env, start_new_session=True)
    ready = False
    try:
        while time.perf_counter() - started < 240:
            if process.poll() is not None:
                raise RuntimeError(f"Candidate exited with {process.returncode}; inspect {log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                    ready = json.load(response).get("status") == "ok"
                if ready:
                    break
            except (OSError, urllib.error.HTTPError):
                pass
            time.sleep(0.25)
        if not ready:
            raise RuntimeError("Candidate startup exceeded 240 seconds")
        startup_seconds = time.perf_counter() - started
        memory_ready = process_memory(process.pid)
        benchmark(args.port, args.model, probe_path)
        report = {
            "started_at_utc": started_at,
            "scope": "CPU startup/memory and tiny synthetic probe only; not legal-answer correctness or user concurrency testing",
            "model": config["alias"], "model_sha256": config["sha256"],
            "source_manifest_sha256": sha256(config["directory"] / "source_manifest.json"),
            "pid": process.pid, "bind_host": "127.0.0.1", "port": args.port,
            "command": command, "startup_seconds": round(startup_seconds, 4),
            "startup_context_tokens": args.context or config["context"],
            "memory_at_ready": memory_ready, "memory_after_probe": process_memory(process.pid),
            "meminfo_after_probe": Path("/proc/meminfo").read_text(),
            "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "private_library_path": env.get("LD_LIBRARY_PATH", ""),
            "probe_report": str(probe_path), "server_log": str(log_path),
            "lifecycle": "Private benchmark server left running for subsequent source-grounding tests; terminate recorded PID after checks",
        }
        save_json(report_path, report)
        print(json.dumps(report, indent=2), flush=True)
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        raise


if __name__ == "__main__":
    main()
