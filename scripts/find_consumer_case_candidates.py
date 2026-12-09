#!/usr/bin/env python3
"""Discover bounded review candidates from AWS metadata; create no gold labels."""
import argparse
from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "consumer_reference": r"\b(?:consumer|ncdrc|district forum|state commission)\b",
    "housing": r"\b(?:builder|builders|developer|developers|housing|apartment|apartments|real estate|flat|flats|possession)\b",
    "insurance": r"\b(?:insurance|assurance|lic|policyholder|mediclaim)\b",
    "goods_warranty": r"\b(?:warranty|warranties|defective|manufacturer|manufacturers|national seeds|maruti|hyundai|honda|whirlpool|samsung|voltas|godrej|mahindra|tata motors|bajaj auto|l\.?g\.? electronics)\b",
}
SEARCH_COLUMNS = ["title", "petitioner", "respondent", "description"]
KEEP_COLUMNS = SEARCH_COLUMNS + ["case_id", "cnr", "decision_date", "citation", "path", "court", "disposal_nature"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def serial(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def chronological_key(value):
    # The inspected source is day-month-year; lexical ordering would rank day 31
    # in an old year ahead of a recent decision. Preserve the original field.
    for format in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(value), format).date().isoformat()
        except ValueError:
            pass
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/indian_case_metadata")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/corpus_expansion")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/corpus_expansion/metadata_candidates.json")
    parser.add_argument("--limit", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000:
        parser.error("--limit must be between 1 and 1000")
    sys.path.insert(0, str(ROOT / ".cache/metadata-python"))
    try:
        import pyarrow
        import pyarrow.parquet as pq
    except ImportError:
        parser.error("Install requirements-metadata.txt into .cache/metadata-python; leave the ML environment unchanged")
    manifest_path = args.source / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expressions = {key: re.compile(pattern, re.IGNORECASE) for key, pattern in PATTERNS.items()}
    candidates, source_rows, matches, schemas = [], [], Counter(), {}
    for item in manifest["objects"]:
        path = ROOT / item["local_path"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Metadata integrity failed: {path}")
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        schemas[str(parquet.schema_arrow)] = schemas.get(str(parquet.schema_arrow), 0) + 1
        available = [name for name in KEEP_COLUMNS if name in names]
        if not any(name in names for name in SEARCH_COLUMNS):
            raise RuntimeError(f"No supported candidate-discovery fields in {path}")
        row_index, file_matches = 0, 0
        for batch in parquet.iter_batches(columns=available, batch_size=4096):
            for row in batch.to_pylist():
                combined = " ".join(str(row.get(name) or "") for name in SEARCH_COLUMNS)
                signals = [key for key, expression in expressions.items() if expression.search(combined)]
                if signals:
                    file_matches += 1
                    matches.update(signals)
                    metadata = {key: serial(row.get(key)) for key in available}
                    candidates.append({"metadata_object": item["key"], "metadata_row_index": row_index,
                        "metadata_object_sha256": item["sha256"], "metadata": metadata,
                        "discovery_signals": signals,
                        "priority": 2 if "consumer_reference" in signals else 1,
                        "review_status": "unreviewed_metadata_candidate"})
                row_index += 1
        source_rows.append({"key": item["key"], "rows": row_index, "candidate_rows": file_matches})
    candidates.sort(key=lambda row: (str(row["metadata"].get("case_id") or ""),
                                    row["metadata_object"], row["metadata_row_index"]))
    candidates.sort(key=lambda row: chronological_key(row["metadata"].get("decision_date")), reverse=True)
    candidates.sort(key=lambda row: row["priority"], reverse=True)
    # Stable round-robin selection prevents insurance-party names consuming every slot.
    buckets = {key: [row for row in candidates if key in row["discovery_signals"]]
               for key in ["consumer_reference", "housing", "goods_warranty", "insurance"]}
    positions, selected, seen = Counter(), [], set()
    while len(selected) < args.limit:
        added = False
        for key, rows in buckets.items():
            while positions[key] < len(rows):
                row = rows[positions[key]]
                positions[key] += 1
                identity = (row["metadata_object"], row["metadata_row_index"])
                if identity not in seen:
                    selected.append(row)
                    seen.add(identity)
                    added = True
                    break
            if len(selected) >= args.limit:
                break
        if not added:
            break
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "consumer_candidates.jsonl"
    destination.write_text("".join(json.dumps(row, ensure_ascii=False, default=serial) + "\n" for row in selected))
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Metadata-only discovery queue for human relevance/source review, not a labelled training or evaluation corpus",
        "input_manifest_sha256": sha256(manifest_path), "reader": {"pyarrow": pyarrow.__version__, "location": ".cache/metadata-python (isolated optional dependency)"},
        "script_sha256": sha256(Path(__file__)),
        "search_columns": SEARCH_COLUMNS, "patterns": PATTERNS,
        "selection": "Consumer-reference priority then descending recorded date; deterministic round-robin over consumer/housing/goods/insurance signals, no semantic or legal relevance guarantee",
        "metadata_objects": len(source_rows), "metadata_rows": sum(row["rows"] for row in source_rows),
        "matched_rows": len(candidates), "matched_signals": dict(matches), "selected_rows": len(selected),
        "selected_signals": dict(Counter(signal for row in selected for signal in row["discovery_signals"])),
        "candidate_dates_unparsed_or_missing": sum(not chronological_key(row["metadata"].get("decision_date")) for row in candidates),
        "candidate_path": destination.relative_to(ROOT).as_posix(), "candidate_sha256": sha256(destination),
        "schemas": [{"schema": schema, "objects": count} for schema, count in schemas.items()], "files": source_rows,
        "limitations": ["Insurance and vehicle manufacturers often identify motor-accident or commercial litigation rather than consumer disputes.",
            "Some descriptions contain clipped report headnotes; these are not judgment-body text or exact page-linked source quotations.",
            "A state commission can also be a regulatory commission; this discovery signal does not establish a consumer case.",
            "Repeated case IDs, related litigation, mixed subject matter and metadata revisions need review before ingestion or splitting.",
            "No document PDFs or text were downloaded; existing 55-document application corpus and model remain unchanged.",
            "Disposal metadata and keyword discovery signals are not outcome/explanation gold labels or verified consumer-domain category labels."],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: report[key] for key in ["metadata_objects", "metadata_rows", "matched_rows", "matched_signals", "selected_rows", "selected_signals", "candidate_path"]}, indent=2))


if __name__ == "__main__":
    main()
