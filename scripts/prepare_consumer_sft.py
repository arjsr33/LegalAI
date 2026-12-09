#!/usr/bin/env python3
"""Prepare source-linked, explicitly reviewed consumer answer data; no training.

Example:
  .venv/bin/python scripts/prepare_consumer_sft.py \
    --candidates data/raw/consumer_sft_review/candidates.jsonl \
    --sources data/raw/consumer_sft_review/sources.json \
    --policy experiments/consumer_sft_split_policy_v1.json \
    --output data/processed/consumer_sft/v1 --require-ready

Input record schema and approval hashing are implemented in
bharat_legal_ai.sft_data. A raw FAQ or unreviewed draft is not a training target.
Output messages use the current grounded JSON protocol and final-assistant-only
loss metadata. Printed output contains counts/hashes only, not candidate text.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bharat_legal_ai.sft_data import PreparationError, prepare_dataset, read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", action="append", required=True, help="Project-relative strict JSONL; repeat for multiple reviewed sources")
    parser.add_argument("--sources", required=True, help="Source registry with contained paths, SHA-256s, original metadata and page offsets")
    parser.add_argument("--policy", help="Predeclared grouped-split policy JSON; omitted uses recorded v1 defaults")
    parser.add_argument("--version-qualifications", help="Optional content-bound accepted version-qualification sidecar; selects the qualified v2 preparation protocol without changing approved targets")
    parser.add_argument("--output", required=True, help="New immutable directory beneath data/processed")
    parser.add_argument("--require-ready", action="store_true", help="Exit 2 if approved split counts do not pass the declared readiness gate")
    args = parser.parse_args(argv)
    try:
        report = prepare_dataset(root=ROOT, candidate_paths=[ROOT / path for path in args.candidates],
                                 source_registry=ROOT / args.sources, output=ROOT / args.output,
                                 policy=read_json(ROOT / args.policy) if args.policy else None,
                                 version_qualifications=ROOT / args.version_qualifications if args.version_qualifications else None)
    except (PreparationError, OSError, UnicodeError) as error:
        print(json.dumps({"status": "failed", "detail": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps({"status": report["status"], "training_ready": report["training_ready"],
                      "counts": report["counts"], "readiness_reasons": report["readiness_reasons"],
                      "input_fingerprint_sha256": report["input_fingerprint_sha256"],
                      "reused_existing": report["reused_existing"], "training_performed": False}, indent=2))
    return 2 if args.require_ready and not report["training_ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
