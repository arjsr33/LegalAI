#!/usr/bin/env python3
"""Launch the local research website, indexing the saved corpus on first use."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--database", type=Path, default=ROOT / "data/app/research.db")
    parser.add_argument("--reindex", action="store_true", help="Revalidate/reindex, preserving edits or refusing an incompatible corpus change")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    os.environ["BHARAT_DB_PATH"] = str(args.database.resolve())
    if args.reindex or not args.database.exists():
        from build_index import build_index
        build_index(database_path=args.database)
    import uvicorn
    print(f"Bharat Legal AI: http://{args.host}:{args.port}", flush=True)
    uvicorn.run("bharat_legal_ai.app:app", host=args.host, port=args.port, workers=1, reload=False)


if __name__ == "__main__":
    main()
