#!/usr/bin/env python3
"""Run frozen, developer-curated known-target checks against the local search API.

This uses no ML training, generative model, external API or BUILD test data.
Expected cases are not exhaustive relevance judgments. See the query-set protocol.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib.parse import urlencode, unquote, urlparse
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = ROOT / "data/evaluation/retrieval_queries.json"
CATEGORIES = ("housing", "goods_warranty", "insurance")
SPLITS = ("development", "evaluation")
K = 5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def filename(value):
    """Compare stable PDF basenames, independent of absolute/relative roots."""
    return Path(unquote(str(value)).split("?", 1)[0].replace("\\", "/")).name


def within_project(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Source is outside the project: {relative}")
    return path


def load_queries(path, verify_anchors=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = data["queries"]
    if len(queries) != 30 or len({q["id"] for q in queries}) != 30:
        raise ValueError("Expected 30 queries with unique IDs")
    counts = Counter((q["category"], q["split"]) for q in queries)
    if counts != Counter({(c, s): 5 for c in CATEGORIES for s in SPLITS}):
        raise ValueError("Require five queries per category and split")
    if data.get("status") != "frozen_before_search_results_inspection":
        raise ValueError("Query set is not marked frozen before search inspection")
    for relative, expected in data["source_manifest_sha256"].items():
        if sha256(within_project(relative)) != expected:
            raise ValueError(f"Source manifest hash mismatch: {relative}")
    pages_cache, source_hashes, seen_targets = {}, {}, {}
    for q in queries:
        if not q["query"].strip() or not q["expected_files"]:
            raise ValueError(f"Empty query or targets: {q['id']}")
        targets = {filename(x) for x in q["expected_files"]}
        documents = q["expected_documents"]
        if targets != {d["local_filename"] for d in documents}:
            raise ValueError(f"Inconsistent expected file references: {q['id']}")
        for target in targets:
            if target in seen_targets:
                raise ValueError(f"Target case repeated in {q['id']} and {seen_targets[target]}")
            seen_targets[target] = q["id"]
        for document in documents:
            path = within_project(document["relative_path"])
            if path.name != document["local_filename"]:
                raise ValueError(f"Filename/path disagreement: {q['id']}")
            actual = source_hashes.setdefault(str(path), sha256(path))
            if actual != document["source_sha256"]:
                raise ValueError(f"Source PDF hash mismatch: {q['id']}")
            if not document.get("source_url") or not document.get("evidence"):
                raise ValueError(f"Missing source or evidence: {q['id']}")
            for anchor in document["evidence"]:
                if (anchor["pdf_page"] < 1 or not anchor["source_quote"]
                        or anchor.get("verified_against_local_pdf") is not True):
                    raise ValueError(f"Invalid source anchor: {q['id']}")
                if verify_anchors:
                    if str(path) not in pages_cache:
                        result = subprocess.run(
                            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
                            capture_output=True, check=True, timeout=60,
                            encoding="utf-8", errors="strict",
                        )
                        pages_cache[str(path)] = result.stdout.split("\f")
                    page = " ".join(pages_cache[str(path)][anchor["pdf_page"] - 1].split())
                    quote = anchor["source_quote"]
                    if page[anchor["normalized_page_start"]:anchor["normalized_page_end"]] != quote:
                        raise ValueError(f"Source quote/page/offset mismatch: {q['id']}")
    return data


def load_document_map(path):
    if path is None or not Path(path).exists():
        return {}
    documents = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {d["id"]: filename(d["local_pdf"]) for d in documents}


def result_file(result, documents):
    document = result.get("document") or {}
    local_pdf = document.get("local_pdf") or result.get("local_pdf")
    if local_pdf:
        return filename(local_pdf)
    identifier = result.get("document_id") or document.get("id")
    if identifier in documents:
        return documents[identifier]
    raise ValueError("Search result needs document.local_pdf, local_pdf or a mapped document_id")


def rank_targets(cases, expected_files):
    targets = {filename(x) for x in expected_files}
    rank = next((i for i, case in enumerate(cases[:K], 1) if case["local_filename"] in targets), None)
    return {"known_target_rank": rank, "hit_at_5": int(rank is not None),
            "reciprocal_rank_at_5": 1.0 / rank if rank else 0.0}


def get_json(url, timeout):
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def evaluate_query(query, base_url, documents, timeout=15, page_size=50, max_pages=100):
    """Deduplicate passage rankings into case rankings, retaining order.

    Pagination matters: the first five passages may all belong to one judgment.
    No request is made beyond the point at which five distinct cases are found.
    """
    started = time.perf_counter()
    row = {"id": query["id"], "split": query["split"], "category": query["category"],
           "query": query["query"], "expected_files": query["expected_files"],
           "status": "ok", "cases": [], "requests": 0, "passages_examined": 0,
           "ranking_complete": False}
    seen, seen_pages, offset, total = set(), set(), 0, None
    try:
        for _ in range(max_pages):
            parameters = urlencode({"q": query["query"], "category": query["category"],
                                    "limit": page_size, "offset": offset})
            row["requests"] += 1
            payload = get_json(base_url.rstrip("/") + "/api/search?" + parameters, timeout)
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise ValueError("API did not return an object containing a results list")
            results = payload["results"]
            total = payload.get("total")
            if total is not None and (not isinstance(total, int) or total < 0):
                raise ValueError("API total must be a non-negative integer")
            signature = json.dumps(results, sort_keys=True)
            if results and signature in seen_pages:
                raise ValueError("API repeated a page; offset pagination may not be supported")
            seen_pages.add(signature)
            for result in results:
                row["passages_examined"] += 1
                local_filename = result_file(result, documents)
                if local_filename not in seen:
                    seen.add(local_filename)
                    row["cases"].append({
                        "case_rank": len(row["cases"]) + 1, "local_filename": local_filename,
                        "document_id": result.get("document_id") or (result.get("document") or {}).get("id"),
                        "passage_id": result.get("passage_id"),
                        "page_number": result.get("page_number"),
                        "raw_passage_rank": row["passages_examined"],
                        "excerpt": str(result.get("text", ""))[:320],
                    })
                    if len(row["cases"]) == K:
                        row["ranking_complete"] = True
                        break
            offset += len(results)
            if row["ranking_complete"] or not results or (total is not None and offset >= total):
                row["ranking_complete"] = True
                break
            if total is None and len(results) < page_size:
                row["ranking_complete"] = True
                break
        if not row["ranking_complete"]:
            raise ValueError("Pagination cap reached before five distinct cases or exhaustion; increase --max-pages")
        row.update(rank_targets(row["cases"], query["expected_files"]))
    except Exception as error:
        row.update(status="error", error=f"{type(error).__name__}: {error}",
                   known_target_rank=None, hit_at_5=0, reciprocal_rank_at_5=0.0)
    row["total_matching_passages"] = total
    row["latency_seconds"] = time.perf_counter() - started
    return row


def summarize(rows):
    latencies = sorted(row["latency_seconds"] for row in rows)
    n = len(rows)
    return {"queries": n, "errors": sum(row["status"] != "ok" for row in rows),
            "known_target_case_hit_at_5": sum(row["hit_at_5"] for row in rows) / n if n else None,
            "known_target_case_mrr_at_5": sum(row["reciprocal_rank_at_5"] for row in rows) / n if n else None,
            "latency_median_seconds": statistics.median(latencies) if n else None,
            "latency_p95_seconds": latencies[math.ceil(.95 * n) - 1] if n else None,
            "latency_max_seconds": max(latencies) if n else None,
            "http_requests": sum(row["requests"] for row in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="development")
    parser.add_argument("--documents", type=Path, default=ROOT / "data/processed/corpus/documents.jsonl")
    parser.add_argument("--output", type=Path, help="Fresh result JSON path; existing reports are preserved")
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--page-size", type=int, default=50, help="Passages per API request (1–100)")
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--validate-only", action="store_true", help="Check frozen sources without making HTTP requests")
    parser.add_argument("--verify-anchors", action="store_true", help="Recheck source quotes/pages with local pdftotext")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or not 1 <= args.page_size <= 100 or args.max_pages < 1:
        parser.error("Require positive timeout/max-pages and page-size between 1 and 100")
    if urlparse(args.base_url).scheme not in ("http", "https"):
        parser.error("--base-url must use http or https")
    try:
        data = load_queries(args.queries, args.verify_anchors)
        query_sha = sha256(args.queries)
        if args.validate_only:
            print(json.dumps({"status": "validated", "query_set_sha256": query_sha,
                              "queries": len(data["queries"]), "sources_hash_checked": True,
                              "anchors_rechecked": args.verify_anchors, "http_requests": 0}, indent=2))
            return 0
        if args.output is None:
            parser.error("--output is required for an API evaluation run")
        if args.output.exists():
            raise ValueError(f"Preserve existing result; choose a new --output path: {args.output}")
        documents = load_document_map(args.documents)
        selected = [q for q in data["queries"] if args.split == "all" or q["split"] == args.split]
        rows = [evaluate_query(q, args.base_url, documents, args.timeout, args.page_size, args.max_pages) for q in selected]
        report = {
            "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "query_set": str(args.queries), "query_set_sha256": query_sha,
            "query_set_frozen_at_utc": data["frozen_at_utc"], "origin": data["origin"],
            "split_requested": args.split, "base_url": args.base_url,
            "evaluator_sha256": sha256(__file__),
            "local_implementation_sha256": {
                relative: sha256(ROOT / relative)
                for relative in ("bharat_legal_ai/search.py", "bharat_legal_ai/database.py", "bharat_legal_ai/app.py",
                                 "data/processed/corpus/manifest.json", "models/current_model.json")
                if (ROOT / relative).exists()
            },
            "protocol": {**data["protocol"], "k": K, "page_size": args.page_size,
                         "max_pages": args.max_pages,
                         "ranking_unit": "Distinct case PDFs, preserving passage order; paginate until five cases or exhaustion.",
                         "latency_scope": "Complete sequential HTTP search including pagination/JSON parsing; excludes source validation, model training, UI rendering and user interaction.",
                         "error_policy": "All selected queries stay in denominator. API/schema/pagination errors score zero and are reported separately.",
                         "p95_method": "Nearest-rank percentile; small query-set latency is descriptive.",
                         "runtime_note": "No classifier training, BUILD test evaluation or independent user study is performed."},
            "summary_by_split": {
                split: {"overall": summarize([r for r in rows if r["split"] == split]),
                        "by_category": {category: summarize([r for r in rows if r["split"] == split and r["category"] == category])
                                        for category in CATEGORIES}}
                for split in SPLITS if any(r["split"] == split for r in rows)
            }, "results": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps({"output": str(args.output), "query_set_sha256": query_sha,
                          "summary_by_split": report["summary_by_split"]}, indent=2))
        return 2 if any(r["status"] != "ok" for r in rows) else 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
