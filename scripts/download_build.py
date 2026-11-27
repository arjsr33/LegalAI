#!/usr/bin/env python3
"""Download and validate the official BUILD JSON splits without extra packages.

Uses HF_TOKEN or an existing Hugging Face token file when available. Access to
opennyaiorg/InRhetoricalRoles must first be granted through its official page.
Tokens are never written to project files or printed.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


REPO = "opennyaiorg/InRhetoricalRoles"
REVISION = "fc6664bae469e6c47acf253704622d593dc7465e"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "raw" / "build"
DATASET_URL = f"https://huggingface.co/datasets/{REPO}"
ORIGINAL_TERMS_URL = (
    "https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/"
)
EXPECTED_ROLES = {
    "ANALYSIS", "ARG_PETITIONER", "ARG_RESPONDENT", "FAC", "ISSUE", "NONE",
    "PREAMBLE", "PRE_NOT_RELIED", "PRE_RELIED", "RATIO", "RLC", "RPC", "STA",
}
EXPECTED_JUDGMENTS = {"train": 247, "dev": 30, "test": 50}


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result and urllib.parse.urlparse(req.full_url).hostname != urllib.parse.urlparse(newurl).hostname:
            result.remove_header("Authorization")
        return result


def existing_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    paths = []
    if os.environ.get("HF_TOKEN_PATH"):
        paths.append(Path(os.environ["HF_TOKEN_PATH"]))
    cache_base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    hf_home = Path(os.environ.get("HF_HOME", str(cache_base / "huggingface")))
    paths.extend([hf_home / "token", Path.home() / ".huggingface" / "token"])
    for path in paths:
        if path.is_file():
            token = path.read_text().strip()
            if token:
                return token
    return None


def fetch_file(opener, remote_name, destination, token):
    url = f"{DATASET_URL}/resolve/{REVISION}/{remote_name}"
    headers = {"User-Agent": "BharatLegalDatasetDownloader/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=45) as response:
            with temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        temporary.replace(destination)
    except (urllib.error.URLError, OSError):
        temporary.unlink(missing_ok=True)
        raise


def validate_split(path):
    documents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents:
        raise ValueError(f"{path.name} is not a nonempty judgment list")
    labels = Counter()
    sentence_count = 0
    fingerprints = []
    text_mismatches = []
    duplicate_indices = {}
    for document_index, document in enumerate(documents):
        if not isinstance(document, dict) or "annotations" not in document or "data" not in document:
            raise ValueError(f"Unexpected judgment schema in {path.name}")
        raw = document["data"]
        text = raw.get("text") if isinstance(raw, dict) else raw
        if not isinstance(text, str):
            raise ValueError(f"Missing judgment text in {path.name}")
        fingerprints.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
        duplicate_indices.setdefault(fingerprints[-1], []).append(document_index)
        for annotation_index, annotation in enumerate(document["annotations"]):
            for span_index, item in enumerate(annotation.get("result", [])):
                value = item.get("value", {})
                if "labels" not in value:
                    continue
                start, end = value.get("start"), value.get("end")
                if not isinstance(start, int) or not isinstance(end, int) or not (0 <= start < end <= len(text)):
                    raise ValueError(f"Invalid annotated offsets in {path.name}")
                if not value["labels"] or not set(value["labels"]) <= EXPECTED_ROLES:
                    raise ValueError(f"Empty or unexpected role labels in {path.name}")
                if not isinstance(value.get("text"), str):
                    raise ValueError(f"Missing annotated span text in {path.name}")
                if text[start:end] != value.get("text"):
                    text_mismatches.append({
                        "judgment_index": document_index,
                        "annotation_index": annotation_index,
                        "span_index": span_index,
                        "start": start, "end": end,
                        "labels": value["labels"],
                        "source_slice_characters": end - start,
                        "annotation_characters": len(value["text"]),
                        "annotation_is_source_slice_prefix": text[start:end].startswith(value["text"]),
                    })
                labels.update(value["labels"])
                sentence_count += 1
    if not sentence_count:
        raise ValueError(f"No labelled sentences found in {path.name}")
    if len(documents) != EXPECTED_JUDGMENTS[path.stem]:
        raise ValueError(f"Unexpected judgment count in {path.name}")
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "judgments": len(documents),
        "labelled_spans": sentence_count,
        "label_counts": dict(sorted(labels.items())),
        "duplicate_judgment_texts_within_split": len(fingerprints) - len(set(fingerprints)),
        "duplicate_judgment_index_groups": [indices for indices in duplicate_indices.values() if len(indices) > 1],
        "annotation_text_mismatches": text_mismatches,
    }, set(fingerprints)


def save_manifest(output, manifest):
    path = output / "source_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify_publisher_checksum(path, metadata):
    record = next((item for item in metadata if item.get("path") == path.name), None)
    if not record:
        raise ValueError(f"Publisher metadata is missing {path.name}")
    content = path.read_bytes()
    if len(content) != record["size"]:
        raise ValueError(f"Publisher file size does not match {path.name}")
    if "lfs" in record:
        algorithm = "sha256"
        actual = hashlib.sha256(content).hexdigest()
        expected = record["lfs"]["oid"]
    else:
        algorithm = "git_blob_sha1"
        header = b"blob " + str(len(content)).encode("ascii") + b"\0"
        actual = hashlib.sha1(header + content).hexdigest()
        expected = record["oid"]
    if actual != expected:
        raise ValueError(f"Publisher checksum does not match {path.name}")
    return {"algorithm": algorithm, "expected": expected, "matches": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": REPO,
        "revision": REVISION,
        "source_url": DATASET_URL,
        "original_dataset_terms_url": ORIGINAL_TERMS_URL,
        "original_dataset_license": "CC-BY-SA-4.0",
        "hf_metadata_license": "Apache-2.0",
        "license_note": "Metadata differs from original authors' explicit dataset terms; retain both and clarify before redistribution.",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pending",
        "splits": {},
    }
    opener = urllib.request.build_opener(SafeRedirect())
    token = existing_token()
    metadata_path = output / "publisher_file_metadata.json"
    publisher_metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if publisher_metadata is not None:
        manifest["publisher_file_metadata_url"] = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}"
    if not args.verify_only:
        try:
            fetch_file(opener, "README.md", output / "publisher_README.md", token)
        except urllib.error.HTTPError as error:
            print(f"Publisher README unavailable: HTTP {error.code}")
    split_fingerprints = {}
    for split in ("train", "dev", "test"):
        path = output / f"{split}.json"
        try:
            if not path.exists():
                if args.verify_only:
                    raise ValueError(f"Missing {path.name}")
                print(f"Downloading {split}.json...", flush=True)
                fetch_file(opener, path.name, path, token)
            summary, split_fingerprints[split] = validate_split(path)
            if publisher_metadata is not None:
                summary["publisher_checksum_verification"] = verify_publisher_checksum(path, publisher_metadata)
            manifest["splits"][split] = summary
            print(f"Verified {split}: {summary['judgments']} judgments, {summary['labelled_spans']} labelled spans")
        except urllib.error.HTTPError as error:
            manifest["status"] = "access_required" if error.code in (401, 403) else "download_failed"
            manifest["http_status"] = error.code
            manifest["blocked_file"] = path.name
            save_manifest(output, manifest)
            print(f"Download stopped: HTTP {error.code}. Open {DATASET_URL}, sign in, and review/accept the dataset conditions.", file=sys.stderr)
            print("Then authenticate locally with a read token or download train.json, dev.json and test.json in the browser; rerun this script to validate them.", file=sys.stderr)
            return 2
        except (urllib.error.URLError, OSError, ValueError) as error:
            manifest["status"] = "verification_or_download_failed"
            manifest["blocked_file"] = path.name
            save_manifest(output, manifest)
            detail = str(error) if isinstance(error, ValueError) else type(error).__name__
            print(f"Could not verify {path.name}: {detail}", file=sys.stderr)
            return 1
    overlaps = {}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlaps[f"{left}_{right}"] = len(split_fingerprints[left] & split_fingerprints[right])
    manifest["cross_split_duplicate_text_counts"] = overlaps
    warnings = []
    if any(s["annotation_text_mismatches"] for s in manifest["splits"].values()):
        warnings.append("Source annotations contain text/offset inconsistencies; inspect the recorded spans before preprocessing. Raw files remain unchanged.")
    if any(s["duplicate_judgment_texts_within_split"] for s in manifest["splits"].values()):
        warnings.append("Repeated judgment texts exist within a split; annotation versions may differ. Choose and record a deduplication policy before training.")
    if any(overlaps.values()):
        warnings.append("Judgment texts overlap between official splits; exclude overlaps before evaluation.")
    manifest["quality_warnings"] = warnings
    manifest["status"] = "downloaded_with_quality_warnings" if warnings else "downloaded_and_schema_verified"
    save_manifest(output, manifest)
    print(f"All dataset splits are present and structurally verified in {output}")
    for warning in warnings:
        print(f"Quality warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
