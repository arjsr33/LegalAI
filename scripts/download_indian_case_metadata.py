#!/usr/bin/env python3
"""Download only the public AWS Supreme Court metadata, never judgment archives."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com/"
PREFIX = "metadata/parquet/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def listed_objects():
    result, token = [], None
    while True:
        params = {"list-type": "2", "prefix": PREFIX, "max-keys": 1000}
        if token:
            params["continuation-token"] = token
        with urlopen(BASE + "?" + urlencode(params), timeout=45) as response:
            page = ET.fromstring(response.read())
        for row in page.findall("s:Contents", NS):
            key = row.findtext("s:Key", namespaces=NS)
            if not re.fullmatch(r"metadata/parquet/year=\d{4}/metadata\.parquet", key or ""):
                continue
            result.append({"key": key, "bytes": int(row.findtext("s:Size", namespaces=NS)),
                           "etag": row.findtext("s:ETag", namespaces=NS),
                           "last_modified": row.findtext("s:LastModified", namespaces=NS)})
        if page.findtext("s:IsTruncated", namespaces=NS) != "true":
            break
        token = page.findtext("s:NextContinuationToken", namespaces=NS)
        if not token:
            raise RuntimeError("Truncated S3 listing omitted its continuation token")
    return sorted(result, key=lambda row: row["key"])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/indian_case_metadata")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "source_manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    previous = {row["key"]: row for row in old.get("objects", [])}
    objects = listed_objects()
    if not objects:
        raise RuntimeError("No metadata objects listed; no download attempted")

    def download(row):
        target = args.output / row["key"].removeprefix(PREFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = BASE + quote(row["key"], safe="/=")
        local_path = target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else str(target)
        known = previous.get(row["key"])
        if (target.exists() and known and target.stat().st_size == row["bytes"]
                and known.get("etag") == row["etag"] and digest(target) == known.get("sha256")):
            return {**row, "url": url, "local_path": local_path,
                    "sha256": known["sha256"]}
        temporary = target.with_suffix(".parquet.part")
        try:
            request = Request(url, headers={"User-Agent": "Bharat-Legal-AI academic metadata research"})
            with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    output.write(chunk)
            if temporary.stat().st_size != row["bytes"]:
                raise RuntimeError(f"Size mismatch for {row['key']}")
            checksum = digest(temporary)
            temporary.replace(target)
            return {**row, "url": url, "local_path": local_path, "sha256": checksum}
        finally:
            temporary.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(download, objects))
    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Indian Supreme Court Judgments — public metadata only",
        "publisher": "Dattam Labs", "registry_url": "https://registry.opendata.aws/indian-supreme-court-judgments/",
        "documentation_url": "https://github.com/vanga/indian-supreme-court-judgments",
        "license": "CC-BY-4.0", "attribution": "Indian Supreme Court Judgments, Dattam Labs / AWS Open Data; judgments sourced from eCourts / Supreme Court of India.",
        "rights_notes": ["Publisher registry and repository identify CC BY 4.0. Preserve attribution, source URLs and retrieval date.",
                        "Metadata download is not verified current law, relevance annotation or ground truth for scenario explanations.",
                        "Source labels and disposal metadata are not independent legal advice or predicted entitlement.",
                        "No judgment PDF, TAR archive, website workspace or frozen training artifact is modified by this script."],
        "scope": "metadata/parquet/*.parquet only; English and regional PDF archives excluded",
        "object_count": len(records), "total_bytes": sum(row["bytes"] for row in records), "objects": records,
    }
    temporary = manifest_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(manifest_path)
    print(json.dumps({"objects": len(records), "bytes": manifest["total_bytes"], "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
