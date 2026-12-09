#!/usr/bin/env python3
"""Extract all manifested reference PDFs with traceable pages and passages."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bharat_legal_ai.ingestion import build_corpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-chars", type=int, default=100, help="Soft lower chunk target")
    parser.add_argument("--max-chars", type=int, default=1200, help="Maximum chunk length")
    args = parser.parse_args(argv)
    if not 1 <= args.min_chars <= args.max_chars:
        parser.error("Require 1 <= --min-chars <= --max-chars")
    result = build_corpus(ROOT, min_chars=args.min_chars, max_chars=args.max_chars)
    print(json.dumps({"status": result["status"], "counts": result["counts"],
                      "failures": result["failures"]}, indent=2))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
