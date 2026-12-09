#!/usr/bin/env python3
"""Verify local reference PDFs against their download manifests; write an inventory."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PDFINFO = "/usr/bin/pdfinfo" if Path("/usr/bin/pdfinfo").is_file() else "pdfinfo"
COLLECTIONS = {
    "housing": "data/raw/consumer_cases/housing/manifest.json",
    "goods_warranty": "data/raw/consumer_cases/goods_warranty/source_manifest.json",
    "insurance": "data/raw/consumer_cases/insurance/source_manifest.json",
    "statutes": "data/raw/statutes/manifest.json",
}


def main():
    inventory = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Raw data for a local Indian consumer-dispute research prototype",
        "collections": {},
        "errors": [],
    }
    recorded_files = set()
    total_bytes = 0
    for name, relative_manifest in COLLECTIONS.items():
        manifest_path = ROOT / relative_manifest
        if not manifest_path.is_file():
            inventory["errors"].append(f"Missing manifest: {relative_manifest}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("documents", manifest.get("records", []))
        verified = 0
        pages = 0
        collection_bytes = 0
        for record in records:
            if record.get("status") not in (None, "downloaded"):
                continue
            filename = record.get("local_filename")
            if not filename:
                inventory["errors"].append(f"Missing filename in {relative_manifest}")
                continue
            path = manifest_path.parent / filename
            recorded_files.add(path.resolve())
            try:
                content = path.read_bytes()
                if not content.startswith(b"%PDF-"):
                    raise ValueError("Not a PDF")
                if hashlib.sha256(content).hexdigest() != record["sha256"]:
                    raise ValueError("SHA-256 mismatch")
                expected_size = record.get("bytes", record.get("size_bytes"))
                if expected_size is not None and len(content) != expected_size:
                    raise ValueError("File size mismatch")
                result = subprocess.run(
                    [PDFINFO, str(path)], capture_output=True, text=True,
                    timeout=30, check=True,
                )
                actual_pages = next(
                    int(line.split(":", 1)[1].strip())
                    for line in result.stdout.splitlines() if line.startswith("Pages:")
                )
                expected_pages = record.get("pages", record.get("page_count"))
                if expected_pages is not None and actual_pages != expected_pages:
                    raise ValueError("PDF page count mismatch")
                if not record.get("source_url"):
                    raise ValueError("Missing source URL")
                verified += 1
                pages += actual_pages
                collection_bytes += len(content)
            except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as error:
                inventory["errors"].append(f"{path.relative_to(ROOT)}: {type(error).__name__}: {error}")
        inventory["collections"][name] = {
            "purpose": "statutory_reference" if name == "statutes" else "curated_judgment_retrieval_corpus",
            "manifest": relative_manifest,
            "verified_documents": verified,
            "pages": pages,
            "bytes": collection_bytes,
            "outcome_training_labels_supplied": False,
        }
        total_bytes += collection_bytes

    for folder in (ROOT / "data/raw/consumer_cases", ROOT / "data/raw/statutes"):
        for path in folder.rglob("*.pdf"):
            if path.resolve() not in recorded_files:
                inventory["errors"].append(f"PDF has no manifest entry: {path.relative_to(ROOT)}")

    build_path = ROOT / "data/raw/build/source_manifest.json"
    if build_path.is_file():
        build = json.loads(build_path.read_text(encoding="utf-8"))
        splits = build.get("splits", {})
        inventory["training_dataset"] = {
            "name": build["dataset"],
            "manifest": str(build_path.relative_to(ROOT)),
            "purpose": "supervised_rhetorical_role_classification",
            "judgments": sum(s["judgments"] for s in splits.values()),
            "labelled_spans": sum(s["labelled_spans"] for s in splits.values()),
            "roles": sorted({label for s in splits.values() for label in s["label_counts"]}),
            "all_publisher_checksums_verified": len(splits) == 3 and all(
                s.get("publisher_checksum_verification", {}).get("matches") for s in splits.values()
            ),
            "quality_warnings": build.get("quality_warnings", []),
            "cross_split_duplicate_text_counts": build.get("cross_split_duplicate_text_counts"),
            "license_note": build.get("license_note"),
        }
        total_bytes += sum(s["bytes"] for s in splits.values())
        if not inventory["training_dataset"]["all_publisher_checksums_verified"]:
            inventory["errors"].append("BUILD publisher checksum verification is incomplete")
    else:
        inventory["errors"].append("BUILD source manifest is missing")

    inventory["total_data_file_bytes"] = total_bytes
    inventory["status"] = "verified_with_documented_source_quality_warnings" if not inventory["errors"] else "verification_failed"
    inventory["coverage_note"] = "Selected judgments support prototype research and evaluation. The collection is not exhaustive and supplies no expert legal-outcome labels."
    output = ROOT / "data/dataset_inventory.json"
    output.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    for name, summary in inventory["collections"].items():
        print(f"{name}: {summary['verified_documents']} verified PDFs, {summary['pages']} pages")
    print(f"Inventory: {output}")
    for error in inventory["errors"]:
        print(f"ERROR: {error}")
    return 1 if inventory["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
