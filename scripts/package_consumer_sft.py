#!/usr/bin/env python3
"""Package approved train/dev rows for a private GPU notebook; never train/upload.

The archive deliberately excludes evaluation, pending/rejected records, original
PDFs, source registries and credentials. Local original records/source files are
required to revalidate approvals and exact prompts before packaging.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bharat_legal_ai.grounded_protocol import PROTOCOL
from bharat_legal_ai.sft_data import (HEX, IDENTIFIER, PreparationError, QUALIFIED_PREPARATION_PROTOCOL,
                                    _forced_splits, adjacent_version_qualifications, apply_version_qualifications, canonical_json,
                                    digest, load_sources, load_version_qualifications, read_json,
                                    validate_policy, validate_record)

SPLITS = ("train", "dev", "evaluation")
EXPECTED_FILES = {"train.jsonl", "dev.jsonl", "evaluation.jsonl", "pending.jsonl",
                  "rejected.jsonl", "group_assignments.json"}
MAX_FILE_BYTES = 64 * 1024 * 1024


class BundleError(ValueError):
    pass


class DatasetNotReady(BundleError):
    pass


def contained_path(root, path, *, existing=True, processed=False):
    path = Path(path)
    if ".." in path.parts:
        raise BundleError("Parent traversal is not accepted")
    candidate = path if path.is_absolute() else root / path
    if any(item.is_symlink() for item in (candidate, *candidate.parents)):
        raise BundleError("Symbolic links are not accepted")
    resolved = candidate.resolve()
    boundary = root / "data/processed" if processed else root
    if not resolved.is_relative_to(boundary) or (existing and not resolved.is_file()):
        raise BundleError("Path is missing or outside its permitted project directory")
    return resolved


def checked_bytes(root, path, expected):
    if not isinstance(expected, str) or not HEX.fullmatch(expected):
        raise BundleError("A SHA-256 binding is required")
    target = contained_path(root, path)
    if target.stat().st_size > MAX_FILE_BYTES:
        raise BundleError("A bundle input exceeds the 64 MB bound")
    payload = target.read_bytes()
    if digest(payload) != expected:
        raise BundleError("A local input checksum differs from its provenance")
    return payload


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BundleError("Duplicate JSON keys are not accepted")
        result[key] = value
    return result


def parse_rows(payload):
    try:
        lines = payload.decode("utf-8").splitlines()
        result = []
        for line in lines:
            if not line.strip():
                continue
            if len(line.encode("utf-8")) > 2_000_000:
                raise BundleError("A JSONL row exceeds 2 MB")
            result.append(json.loads(line, object_pairs_hook=_pairs,
                                     parse_constant=lambda value: (_ for _ in ()).throw(BundleError("Nonfinite JSON number"))))
        return result
    except (UnicodeError, json.JSONDecodeError) as error:
        raise BundleError("An input is not strict UTF-8 JSONL") from error


def validate_row_contract(row):
    if not isinstance(row, dict) or row.get("response_protocol") != PROTOCOL or row.get("loss_scope") != "final_assistant_only":
        raise BundleError("A row has an unsupported protocol or loss scope")
    if not isinstance(row.get("id"), str) or not IDENTIFIER.fullmatch(row["id"]):
        raise BundleError("An exported row has no valid identifier")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 3 or len(messages) % 2 != 1:
        raise BundleError("An exported conversation is malformed")
    for index, message in enumerate(messages):
        role = "system" if index == 0 else "user" if index % 2 else "assistant"
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] != role or not isinstance(message["content"], str) or not message["content"].strip()):
            raise BundleError("An exported message has an invalid role/content contract")
    if type(row.get("trainable_assistant_index")) is not int or row["trainable_assistant_index"] != len(messages) - 1:
        raise BundleError("Only the final assistant response may be a training target")
    groups = row.get("group_ids")
    if (not isinstance(groups, list) or not groups or any(not isinstance(value, str) or not IDENTIFIER.fullmatch(value) for value in groups)
            or len(groups) != len(set(groups))):
        raise BundleError("An exported row has invalid original groups")
    if not isinstance(row.get("reviewed_record_sha256"), str) or not HEX.fullmatch(row["reviewed_record_sha256"]):
        raise BundleError("An exported row has no reviewed-record hash")


def package_dataset(*, root, manifest_path, output):
    root = Path(root).resolve()
    manifest_path = contained_path(root, manifest_path, processed=True)
    output = contained_path(root, output, existing=False, processed=True)
    if output.suffix != ".zip" or output.exists():
        raise BundleError("Use a new .zip path; existing output is never overwritten")
    if manifest_path.stat().st_size > MAX_FILE_BYTES:
        raise BundleError("Source manifest exceeds the 64 MB bound")
    manifest_payload = manifest_path.read_bytes()
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "consumer_sft_export_v1":
        raise BundleError("Unsupported source export schema")
    if manifest.get("training_ready") is not True or manifest.get("status") != "ready" or manifest.get("readiness_reasons") != []:
        raise DatasetNotReady("The reviewed export is not training-ready; no archive was written")
    if manifest.get("response_protocol") != PROTOCOL or manifest.get("loss_scope") != "final_assistant_only":
        raise BundleError("Unsupported export protocol or loss scope")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict) or digest(canonical_json(provenance).encode()) != manifest.get("input_fingerprint_sha256"):
        raise BundleError("Source export fingerprint does not match its provenance")
    policy = validate_policy(provenance.get("policy"))
    for name, field in (("sft_data.py", "preparation_module_sha256"), ("grounded_protocol.py", "protocol_sha256"), ("answers.py", "prompt_module_sha256")):
        checked_bytes(root, "bharat_legal_ai/" + name, provenance.get(field))
    checks = manifest.get("checks", {})
    if (checks.get("fitting_performed") is not False or checks.get("BUILD_role_training_included") is not False
            or checks.get("human_review_not_replaced_by_literal_quote_check") is not True):
        raise BundleError("Unsupported preparation safety contract")
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != len(EXPECTED_FILES):
        raise BundleError("Source export has an unexpected file inventory")
    payloads, inventory = {}, {}
    for item in files:
        if not isinstance(item, dict) or item.get("path") not in EXPECTED_FILES or item["path"] in inventory:
            raise BundleError("Unexpected, duplicate or unsafe export file path")
        name = item["path"]
        payload = checked_bytes(root, manifest_path.parent / name, item.get("sha256"))
        if type(item.get("bytes")) is not int or len(payload) != item["bytes"]:
            raise BundleError("Source export byte count differs from its inventory")
        payloads[name], inventory[name] = payload, item
    counts, splits = manifest.get("counts"), manifest.get("splits")
    if not isinstance(counts, dict) or not isinstance(splits, dict) or set(splits) != set(SPLITS):
        raise BundleError("Missing source split counts")
    if any(type(counts.get(split)) is not int or counts[split] < 0 for split in SPLITS):
        raise BundleError("Source split counts must be nonnegative integers")
    rows, all_ids, group_sets = {}, set(), {}
    for split in SPLITS:
        entry = splits[split]
        name = split + ".jsonl"
        if (not isinstance(entry, dict) or entry.get("path") != name or entry.get("sha256") != inventory[name]["sha256"]
                or type(entry.get("rows")) is not int or entry["rows"] != counts.get(split)):
            raise BundleError("Split inventory differs from source manifest")
        rows[split] = parse_rows(payloads[name])
        if len(rows[split]) != entry["rows"] or len(rows[split]) < policy["minimum_counts"][split]:
            raise BundleError("Split count or readiness minimum does not match actual rows")
        group_sets[split] = set()
        for row in rows[split]:
            validate_row_contract(row)
            if row["id"] in all_ids:
                raise BundleError("Record identifiers overlap across the exported splits")
            all_ids.add(row["id"])
            group_sets[split].update(row["group_ids"])
    for left, right in (("train", "dev"), ("train", "evaluation"), ("dev", "evaluation")):
        if group_sets[left] & group_sets[right]:
            raise BundleError("Original case/conversation groups overlap across splits")

    registry_entry = provenance.get("source_registry")
    if not isinstance(registry_entry, dict):
        raise BundleError("Original source registry provenance is required")
    registry = contained_path(root, registry_entry.get("path", ""))
    checked_bytes(root, registry, registry_entry.get("sha256"))
    sources = load_sources(registry, root)
    expected_sources = [{"source_id": identifier, "sha256": source["metadata"]["sha256"],
                         "text_sha256": source["metadata"]["text_sha256"]} for identifier, source in sorted(sources.items())]
    if provenance.get("source_files") != expected_sources or provenance.get("response_protocol") != PROTOCOL:
        raise BundleError("Original source inventory/protocol differs from prepared provenance")
    candidate_entries = provenance.get("candidates")
    if not isinstance(candidate_entries, list) or not candidate_entries:
        raise BundleError("Original candidate provenance is required")
    approved, occurrences, original_records, candidate_paths = {}, Counter(), [], []
    for entry in candidate_entries:
        if not isinstance(entry, dict):
            raise BundleError("Original candidate provenance is malformed")
        candidate_path = contained_path(root, entry.get("path", ""))
        candidate_paths.append(candidate_path)
        raw = checked_bytes(root, candidate_path, entry.get("sha256"))
        for record in parse_rows(raw):
            original_records.append(record)
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                occurrences[record["id"]] += 1
            state, reasons, example, _ = validate_record(record, sources, registry_entry["sha256"])
            if state == "approved":
                approved[record["id"]] = (record, example)
    qualification_entry = provenance.get("version_qualifications")
    adjacent = adjacent_version_qualifications(candidate_paths)
    if adjacent and qualification_entry is None:
        raise BundleError("Candidates have accepted statutory_qualifications.json; packaging requires a version-qualified export")
    if qualification_entry is not None:
        if (provenance.get("preparation_protocol") != QUALIFIED_PREPARATION_PROTOCOL
                or not isinstance(qualification_entry, dict)):
            raise BundleError("Unsupported version-qualified preparation protocol")
        qualification_path = contained_path(root, qualification_entry.get("path", ""))
        checked_bytes(root, qualification_path, qualification_entry.get("sha256"))
        qualifications = load_version_qualifications(qualification_path, root, original_records, sources)
        if qualifications["provenance"] != qualification_entry:
            raise BundleError("Version-qualification provenance differs from its accepted sidecar")
        for adjacent_path in adjacent:
            checked_bytes(root, adjacent_path, qualification_entry["sha256"])
        approved = {identifier: (record, apply_version_qualifications(example, qualifications))
                    for identifier, (record, example) in approved.items()}
    elif "preparation_protocol" in provenance:
        raise BundleError("Version-qualified preparation is missing its accepted sidecar")
    for split in SPLITS:
        for row in rows[split]:
            original = approved.get(row["id"])
            if occurrences[row["id"]] != 1 or original is None or canonical_json(original[1]) != canonical_json(row):
                raise BundleError("An export row is not exactly reproduced from a currently approved source-linked record")
            record, _ = original
            required_splits = _forced_splits(record)
            required_splits.update(policy["assignments"][group] for group in row["group_ids"] if group in policy["assignments"])
            if required_splits and required_splits != {split}:
                raise BundleError("An export row violates an original-test/development/group split requirement")
    portable = {"schema_version": "consumer_sft_training_bundle_v1", "training_ready": True,
                "response_protocol": PROTOCOL, "loss_scope": "final_assistant_only",
                "source_export_manifest_sha256": digest(manifest_payload),
                "input_fingerprint_sha256": manifest["input_fingerprint_sha256"],
                "preparation_module_sha256": provenance["preparation_module_sha256"],
                "protocol_sha256": provenance["protocol_sha256"], "prompt_module_sha256": provenance["prompt_module_sha256"],
                "packager_sha256": digest(Path(__file__).read_bytes()),
                "splits": {split: {"path": split + ".jsonl", "rows": len(rows[split]), "sha256": digest(payloads[split + ".jsonl"])} for split in ("train", "dev")},
                "checks": {"original_approvals_and_source_quotes_revalidated": True, "all_three_splits_group_disjoint": True,
                           "evaluation_included": False, "quarantine_included": False, "training_performed": False,
                           "actual_token_masking_implemented_by_packager": False},
                "limitations": ["Review assertions are recorded, not authenticated or substituted for qualified legal review.",
                                "This bundle preserves the final-assistant loss contract; the GPU trainer must implement and test token masking.",
                                "Readiness and literal source checks do not establish legal correctness, sufficient sample size or model reliability."]}
    if qualification_entry is not None:
        portable["limitations"].append("Accepted source-version qualifications are included in statutory input metadata, not additional source evidence or a guarantee of model compliance/current-law coverage. Sidecar SHA-256: " + qualification_entry["sha256"])
    archive_files = {name: payloads[name] for name in ("train.jsonl", "dev.jsonl")}
    archive_files["bundle_manifest.json"] = (json.dumps(portable, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in archive_files.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100600 << 16
            archive.writestr(info, payload)
    archive_bytes = buffer.getvalue()
    output.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output.open("xb") as handle:
            created = True
            handle.write(archive_bytes)
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
    return {"schema_version": portable["schema_version"], "status": "packaged_approved_train_dev_only",
            "output": str(output.relative_to(root)), "sha256": digest(archive_bytes), "bytes": len(archive_bytes),
            "counts": {split: len(rows[split]) for split in ("train", "dev")},
            "evaluation_included": False, "quarantine_included": False, "training_performed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Prepared export manifest under data/processed")
    parser.add_argument("--output", required=True, help="New .zip under data/processed; never overwritten")
    args = parser.parse_args(argv)
    try:
        result = package_dataset(root=ROOT, manifest_path=args.manifest, output=args.output)
    except DatasetNotReady as error:
        print(json.dumps({"status": "not_ready", "detail": str(error), "archive_created": False, "training_performed": False}))
        return 2
    except (BundleError, PreparationError, OSError, TypeError, ValueError) as error:
        print(json.dumps({"status": "failed", "detail": str(error), "training_performed": False}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
