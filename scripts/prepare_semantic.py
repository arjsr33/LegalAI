#!/usr/bin/env python3
"""Download a pinned small encoder, verify provenance, and index source passages.

This performs inference/indexing, not training or legal-domain fine-tuning.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from bharat_legal_ai.semantic import (DIMENSIONS, MAX_TOKENS, MODEL_ID, MODEL_REVISION,
                                      MODEL_SHA256, WINDOW_STRIDE, SemanticEncoder,
                                      corpus_fingerprint, digest)

FILES = {
    "onnx/model_quint8_avx2.onnx": "model_quint8_avx2.onnx",
    "tokenizer.json": "tokenizer.json",
    "tokenizer_config.json": "tokenizer_config.json",
    "special_tokens_map.json": "special_tokens_map.json",
    "config.json": "config.json",
    "sentence_bert_config.json": "sentence_bert_config.json",
    "modules.json": "modules.json",
    "1_Pooling/config.json": "pooling_config.json",
    "README.md": "publisher_README.md",
}

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "BharatLegalAI-student-research/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def download_model(root=ROOT):
    folder = Path(root) / "models/semantic"
    folder.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{MODEL_ID}/tree/{MODEL_REVISION}?recursive=true"
    records = {item["path"]: item for item in json.loads(get(api))}
    downloaded = []
    for remote, local in FILES.items():
        record = records[remote]
        path = folder / local
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{remote}"
        content = path.read_bytes() if path.exists() else get(url)
        checksum = hashlib.sha256(content).hexdigest()
        lfs = record.get("lfs", {})
        git_hash = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        verified = checksum == lfs["oid"] if lfs else git_hash == record["oid"]
        if len(content) != record["size"] or not verified:
            # A changed cached file is replaced only by verified remote bytes.
            content = get(url)
            checksum = hashlib.sha256(content).hexdigest()
            git_hash = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            verified = checksum == lfs["oid"] if lfs else git_hash == record["oid"]
            if len(content) != record["size"] or not verified:
                raise ValueError(f"Pinned publisher checksum mismatch: {remote}")
        path.write_bytes(content)
        downloaded.append({"publisher_path": remote, "local_path": local, "url": url,
                           "bytes": len(content), "sha256": checksum,
                           "publisher_git_blob_sha1": record["oid"],
                           "publisher_lfs_sha256": lfs.get("oid"),
                           "verification": "LFS SHA-256" if lfs else "Git blob SHA-1 from pinned revision"})
        print(f"Verified {local}: {len(content):,} bytes", flush=True)
    if digest(folder / "model_quint8_avx2.onnx") != MODEL_SHA256:
        raise ValueError("The ONNX model differs from the code-pinned checksum")
    license_url = "https://www.apache.org/licenses/LICENSE-2.0.txt"
    license_content = get(license_url)
    (folder / "LICENSE-2.0.txt").write_bytes(license_content)
    downloaded.append({"local_path": "LICENSE-2.0.txt", "url": license_url, "bytes": len(license_content),
                       "sha256": hashlib.sha256(license_content).hexdigest(), "verification": "Official Apache license text; model licence declared by pinned publisher card"})
    manifest = {"model_id": MODEL_ID, "revision": MODEL_REVISION, "license": "Apache-2.0",
                "license_basis": "Pinned publisher_README.md metadata; original upstream model weights, no local fine-tuning",
                "downloaded_at": datetime.now(timezone.utc).isoformat(), "publisher_tree_url": api,
                "files": downloaded}
    write_json(folder / "source_manifest.json", manifest)
    return manifest


def freeze_functional_cases(root=ROOT):
    # The authored check list is versioned separately from the model/index.
    # Preparation never alters it or inspects ranks to select encoder settings.
    path = Path(root) / "data/evaluation/scenario_functional_v1.json"
    if not path.is_file():
        raise FileNotFoundError("Preserve data/evaluation/scenario_functional_v1.json before preparing semantic retrieval")
    return path


def build_index(root=ROOT):
    root = Path(root)
    started = time.perf_counter()
    corpus = root / "data/processed/corpus"
    fingerprint = corpus_fingerprint(corpus)
    passages = [json.loads(line) for line in (corpus / "passages.jsonl").read_text().splitlines() if line.strip()]
    passages = sorted((p for p in passages if p["region"] in ("judgment", "statute")), key=lambda passage: passage["id"])
    encoder = SemanticEncoder(root / "models/semantic")
    windows, identifiers, counts = [], [], []
    for passage in passages:
        span_windows = encoder.windows(passage["text"])
        windows.extend(span_windows)
        identifiers.extend([passage["id"]] * len(span_windows))
        counts.append(len(span_windows))
    print(f"Encoding {len(passages):,} source passages in {len(windows):,} windows on two CPU threads", flush=True)
    vectors = []
    for start in range(0, len(windows), 64):
        vectors.append(encoder.encode_windows(windows[start:start + 64], batch_size=16))
        print(f"Encoded {min(start + 64, len(windows)):,}/{len(windows):,} windows", flush=True)
    vectors = np.concatenate(vectors)
    if vectors.shape != (len(identifiers), DIMENSIONS):
        raise ValueError("Unexpected embedding dimensions")
    folder = root / "data/processed/semantic"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=folder) as temporary:
        temporary = Path(temporary)
        np.save(temporary / "vectors.npy", vectors, allow_pickle=False)
        write_json(temporary / "windows.json", identifiers)
        manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
                    "model_source_manifest_sha256": digest(root / "models/semantic/source_manifest.json"),
                    "corpus_fingerprint": fingerprint, "dimensions": DIMENSIONS,
                    "maximum_tokens": MAX_TOKENS, "window_stride": WINDOW_STRIDE,
                    "window_special_tokens": 2, "pooling": "attention-mask mean then L2 normalization",
                    "matching": "maximum cosine across query and source windows per original passage",
                    "passages": len(passages), "windows": len(windows),
                    "multiwindow_passages": sum(count > 1 for count in counts),
                    "maximum_windows_per_passage": max(counts), "silently_truncated_passages": 0,
                    "included_regions": ["judgment", "statute"], "threads": 2,
                    "seconds": time.perf_counter() - started,
                    "artifacts": [{"path": name, "sha256": digest(temporary / name), "bytes": (temporary / name).stat().st_size}
                                  for name in ("vectors.npy", "windows.json")]}
        write_json(temporary / "index_manifest.json", manifest)
        for name in ("vectors.npy", "windows.json", "index_manifest.json"):
            os.replace(temporary / name, folder / name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true", help="Use the verified local encoder without network access")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    functional = freeze_functional_cases()
    print(f"Functional scenario list frozen before ranking inspection: {functional}", flush=True)
    if not args.skip_download:
        download_model()
    if not args.download_only:
        result = build_index()
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
