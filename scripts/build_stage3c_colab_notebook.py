#!/usr/bin/env python3
"""Package Stage 3C v3 trainer, 90-row train, 17-row DEV, and frozen V6 18+3 into a
single self-contained Colab Pro+ A100/L4 notebook, validate out-of-repo with --validate-only,
and save notebooks/consumer_evidence_selection_v3_stage3c_a100_v6_gguf.ipynb.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.consumer_evidence_selection_v2 import prepare_selection_v2
from bharat_legal_ai.consumer_evidence_selection_v3 import prepare_selection_v3
from bharat_legal_ai.consumer_selection_v2_training import sanity_fixtures_v2


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # Verify sanity_fixtures_v2 passage IDs are 100% invariant under prepare_selection_v3!
    for fx in sanity_fixtures_v2():
        _, p2, _ = prepare_selection_v2(fx["source_input"])
        _, p3, _ = prepare_selection_v3(fx["source_input"])
        assert list(p2) == list(p3), f"Sanity fixture {fx['id']} passage IDs diverged: v2={list(p2)} v3={list(p3)}"
    print("Verified 4/4 sanity_fixtures_v2 passage IDs match v3 identically.")

    train_json = ROOT / "data/processed/consumer_evidence_selection_v3_stage3c/stage3c_v3_train_90.json"
    dev_json = ROOT / "data/processed/consumer_evidence_selection_v3_stage3c/stage3c_v3_dev_17.json"
    v6_json = ROOT / "data/processed/consumer_evidence_selection_v3_v6_gate/v6_source_only_18.json"
    aux_json = ROOT / "data/processed/consumer_evidence_selection_v3_v6_gate/v6_auxiliary_outside_3.json"

    train_sha = _sha(train_json)
    dev_sha = _sha(dev_json)
    v6_sha = _sha(v6_json)
    aux_sha = _sha(aux_json)

    # Collect minimal required Python modules + trainer + inputs
    code_files = [
        "bharat_legal_ai/__init__.py",
        "bharat_legal_ai/consumer_comparison.py",
        "bharat_legal_ai/consumer_evidence_selection.py",
        "bharat_legal_ai/consumer_evidence_selection_v2.py",
        "bharat_legal_ai/consumer_evidence_selection_v3.py",
        "bharat_legal_ai/consumer_grounded_roles.py",
        "bharat_legal_ai/consumer_selection_v2_training.py",
        "bharat_legal_ai/consumer_structured_decode.py",
        "bharat_legal_ai/consumer_structured_evidence.py",
        "bharat_legal_ai/consumer_training.py",
        "bharat_legal_ai/qwen_pilot_support.py",
        "bharat_legal_ai/sft_runtime.py",
        "scripts/train_consumer_selection_v3_4b.py",
    ]

    bundle_dir = ROOT / "data/processed/consumer_evidence_selection_v3_stage3c"
    bundle_zip = bundle_dir / "stage3c_v3_a100_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in code_files:
            zf.write(ROOT / rel, rel)
        zf.write(train_json, "inputs/stage3c_v3_train_90.json")
        zf.write(dev_json, "inputs/stage3c_v3_dev_17.json")
        zf.write(v6_json, "inputs/v6_source_only_18.json")
        zf.write(aux_json, "inputs/v6_auxiliary_outside_3.json")
    with zipfile.ZipFile(bundle_zip) as zf:
        assert zf.testzip() is None

    bundle_bytes = bundle_zip.read_bytes()
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    print(f"Built {bundle_zip.name}: {len(bundle_bytes):,} bytes, sha256={bundle_sha}")

    # Out-of-repo isolated --validate-only verification!
    with tempfile.TemporaryDirectory(prefix="stage3c_v3_val_") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(bundle_zip) as zf:
            zf.extractall(tmp_path)
        out_val = tmp_path / "val_out"
        res = subprocess.run(
            [
                sys.executable, str(tmp_path / "scripts/train_consumer_selection_v3_4b.py"),
                "--train-json", str(tmp_path / "inputs/stage3c_v3_train_90.json"),
                "--train-sha256", train_sha,
                "--dev-json", str(tmp_path / "inputs/stage3c_v3_dev_17.json"),
                "--dev-sha256", dev_sha,
                "--v6-prompts", str(tmp_path / "inputs/v6_source_only_18.json"),
                "--v6-sha256", v6_sha,
                "--aux-prompts", str(tmp_path / "inputs/v6_auxiliary_outside_3.json"),
                "--aux-sha256", aux_sha,
                "--output", str(out_val),
                "--validate-only",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        print("Out-of-repo --validate-only PASSED:\n", res.stdout.strip())

    # Encode bundle as wrapped base64 lines inside self-contained Colab A100/L4 notebook
    b64 = base64.b64encode(bundle_bytes).decode("ascii")
    b64_lines = [f"    '{b64[i:i+100]}'" for i in range(0, len(b64), 100)]
    b64_block = "EMBEDDED_BUNDLE_B64 = (\n" + "\n".join(b64_lines) + "\n)\n"

    cell_src = f'''#@title Stage 3C: Qwen3.5-4B v3 LoRA (90 rows, bf16) + Paired V6 Gate + llama.cpp GGUF --lora Parity
from importlib.metadata import version
from pathlib import Path
import base64, hashlib, json, os, shutil, subprocess, sys, time, torch, zipfile

LOG = Path("/content/stage3c_v3_progress.log")
def log(msg):
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\\n")

LOG.write_text("", encoding="utf-8")
assert torch.cuda.is_available(), "CUDA GPU not available — switch Runtime -> Change runtime type -> A100 or L4 GPU"
log(f"[remote] GPU={{torch.cuda.get_device_name(0)}} bf16={{torch.cuda.is_bf16_supported()}} torch={{torch.__version__}} cuda={{torch.version.cuda}} py={{sys.version.split()[0]}}")

EXPECTED_BUNDLE_SHA = {bundle_sha!r}
EXPECTED_TRAIN_SHA = {train_sha!r}
EXPECTED_DEV_SHA = {dev_sha!r}
EXPECTED_V6_SHA = {v6_sha!r}
EXPECTED_AUX_SHA = {aux_sha!r}
{b64_block}
BUNDLE_ZIP = Path("/content/stage3c_v3_a100_bundle.zip")
BUNDLE_ZIP.write_bytes(base64.b64decode(EMBEDDED_BUNDLE_B64))
assert hashlib.sha256(BUNDLE_ZIP.read_bytes()).hexdigest() == EXPECTED_BUNDLE_SHA

WORK = Path("/content/stage3c_v3_work")
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with zipfile.ZipFile(BUNDLE_ZIP) as zf:
    zf.extractall(WORK)
log(f"[remote] Extracted verified Stage 3C v3 bundle ({{EXPECTED_BUNDLE_SHA[:12]}})")

os.environ.update(
    HF_HOME="/content/hf_cache",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
    PYTHONUNBUFFERED="1",
)
constraints = WORK / "torch_constraints.txt"
constraints.write_text(f"torch=={{version('torch')}}\\ntorchvision=={{version('torchvision')}}\\n")
pkgs = [
    "unsloth==2026.11.12",
    "unsloth_zoo==2026.11.12",
    "transformers==5.17.0",
    "peft==0.21.2",
    "trl==1.15.0",
    "accelerate==1.15.0",
]
log("[remote] Installing pinned stack...")
pip_proc = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
     "--upgrade-strategy", "only-if-needed", "--constraint", str(constraints), *pkgs],
    capture_output=True, text=True,
)
if pip_proc.returncode != 0:
    log(pip_proc.stdout[-2500:])
    log(pip_proc.stderr[-2500:])
    raise RuntimeError(f"pip install failed rc={{pip_proc.returncode}}")
log("[remote] Installed stack cleanly")

OUT = Path("/content/stage3c_v3_output")
if OUT.exists():
    shutil.rmtree(OUT)
cmd = [
    sys.executable, "-u", str(WORK / "scripts/train_consumer_selection_v3_4b.py"),
    "--train-json", str(WORK / "inputs/stage3c_v3_train_90.json"),
    "--train-sha256", EXPECTED_TRAIN_SHA,
    "--dev-json", str(WORK / "inputs/stage3c_v3_dev_17.json"),
    "--dev-sha256", EXPECTED_DEV_SHA,
    "--v6-prompts", str(WORK / "inputs/v6_source_only_18.json"),
    "--v6-sha256", EXPECTED_V6_SHA,
    "--aux-prompts", str(WORK / "inputs/v6_auxiliary_outside_3.json"),
    "--aux-sha256", EXPECTED_AUX_SHA,
    "--output", str(OUT),
    "--epochs", "7",
    "--eval-epochs", "2", "3", "4", "5", "6", "7",
    "--grad-accum", "4",
    "--lr", "4e-5",
    "--weight-decay", "0.05",
    "--rank", "16",
    "--alpha", "32",
]
proc = subprocess.Popen(cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)
rc = proc.wait()
if rc != 0:
    Path("/content/STAGE3C_V3_FAILED.json").write_text(json.dumps({{"returncode": rc}}))
    raise RuntimeError(f"Stage 3C v3 runner exited with code {{rc}}")

# Package compact JSON results + best PyTorch adapter + GGUF LoRA (if produced)
summary = json.loads((OUT / "stage3c_summary.json").read_text(encoding="utf-8"))
best_dir_name = summary["best_checkpoint"]["adapter_dir"]
RESULT_ZIP = Path("/content/stage3c_v3_results.zip")
with zipfile.ZipFile(RESULT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for jf in sorted(OUT.glob("*.json")):
        zf.write(jf, jf.name)
    best_path = OUT / best_dir_name
    for f in sorted(best_path.rglob("*")):
        if f.is_file():
            zf.write(f, f"{{best_dir_name}}/{{f.relative_to(best_path)}}")
    gguf_file = OUT / "bharat_legal_v3_lora_f16.gguf"
    if gguf_file.is_file():
        zf.write(gguf_file, gguf_file.name)
with zipfile.ZipFile(RESULT_ZIP) as zf:
    assert zf.testzip() is None
res_sha = hashlib.sha256(RESULT_ZIP.read_bytes()).hexdigest()
done = {{
    "status": "completed",
    "zip": str(RESULT_ZIP),
    "bytes": RESULT_ZIP.stat().st_size,
    "sha256": res_sha,
    "best_checkpoint": summary["best_checkpoint"],
    "gguf_present": (OUT / "bharat_legal_v3_lora_f16.gguf").is_file(),
}}
Path("/content/STAGE3C_V3_COMPLETE.json").write_text(json.dumps(done, indent=2) + "\\n")
log("STAGE3C_V3_ARCHIVE_READY " + json.dumps(done))
'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": [ln + "\n" for ln in cell_src.splitlines()],
            }
        ],
    }
    nb_path = ROOT / "notebooks/consumer_evidence_selection_v3_stage3c_a100_v6_gguf.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {nb_path} ({nb_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
