#!/usr/bin/env python3
"""Validate the extracted corpus, build SQLite FTS5 and cache supplied-span roles."""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

from bharat_legal_ai.database import DEFAULT_DATABASE, ResearchStore, sha256


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_path(root, relative, folder):
    path = (root / relative).resolve()
    if not path.is_relative_to((root / folder).resolve()):
        raise ValueError(f"Source path is outside {folder}: {relative}")
    return path


def validate_corpus(documents, pages, passages, project_root):
    document_map = {document["id"]: document for document in documents}
    if len(document_map) != len(documents):
        raise ValueError("Duplicate document identifiers")
    texts, page_map = {}, {}
    for document in documents:
        pdf = source_path(project_root, document["local_pdf"], "data/raw")
        if sha256(pdf.read_bytes()) != document["sha256"]:
            raise ValueError(f"Source PDF checksum changed: {document['id']}")
        text_path = source_path(project_root, document["text_path"], "data/processed/corpus")
        text = text_path.read_text(encoding="utf-8")
        if len(text) != document["char_count"]:
            raise ValueError(f"Document character count changed: {document['id']}")
        texts[document["id"]] = text
    for page in pages:
        if page["id"] in page_map or page["document_id"] not in document_map:
            raise ValueError("Duplicate page or unknown page document")
        source = texts[page["document_id"]]
        if not 0 <= page["start"] <= page["end"] <= len(source) or source[page["start"]:page["end"]] != page["text"]:
            raise ValueError(f"Page/source mismatch: {page['id']}")
        page_map[page["id"]] = page
    page_counts = Counter(page["document_id"] for page in pages)
    for document in documents:
        if page_counts[document["id"]] != document["page_count"]:
            raise ValueError(f"Page count mismatch: {document['id']}")
    page_coordinates = {(page["document_id"], page["page_number"]): page for page in pages}
    identifiers = set()
    for passage in passages:
        if passage["id"] in identifiers or passage["document_id"] not in document_map:
            raise ValueError("Duplicate passage or unknown passage document")
        identifiers.add(passage["id"])
        page = page_coordinates[(passage["document_id"], passage["page_number"])]
        if passage["region"] not in ("judgment", "report_material", "statute", "unclassified"):
            raise ValueError(f"Unknown passage region: {passage['id']}")
        if (not 0 <= passage["page_start"] < passage["page_end"] <= len(page["text"])
                or page["text"][passage["page_start"]:passage["page_end"]] != passage["text"]
                or passage["start"] != page["start"] + passage["page_start"]
                or passage["end"] != page["start"] + passage["page_end"]
                or texts[passage["document_id"]][passage["start"]:passage["end"]] != passage["text"]):
            raise ValueError(f"Passage/page/source mismatch: {passage['id']}")
    return texts


def build_index(corpus_dir=None, database_path=None, project_root=ROOT, predictions=True):
    started = time.perf_counter()
    project_root = Path(project_root)
    folder = Path(corpus_dir or project_root / "data/processed/corpus")
    files = [folder / name for name in ("documents.jsonl", "pages.jsonl", "passages.jsonl")]
    documents, pages, passages = [load_jsonl(path) for path in files]
    texts = validate_corpus(documents, pages, passages, project_root)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    fingerprint = sha256("".join(sha256(path.read_bytes()) for path in files).encode())
    store = ResearchStore(database_path or project_root / "data/app/research.db")
    changed = store.import_corpus(documents, pages, passages, fingerprint, manifest)
    classified_documents = 0
    if predictions:
        from bharat_legal_ai.app import ModelManager
        manager = ModelManager(project_root)
        registry = manager.registry()
        if not registry:
            raise ValueError("No current-model registry is available")
        cached = store.prediction_ids(registry["sha256"])
        by_document = defaultdict(list)
        for passage in passages:
            if passage["region"] == "judgment":
                by_document[passage["document_id"]].append(passage)
        model = None
        for identifier, spans in by_document.items():
            if all(span["id"] in cached for span in spans):
                continue
            if model is None:
                model = manager.load()
            spans = sorted(spans, key=lambda span: (span["start"], span["end"]))
            results = model.predict_spans(texts[identifier], spans)
            if len(results) != len(spans):
                raise ValueError(f"Model omitted passages in {identifier}")
            store.set_predictions([(result["id"], result["predicted_role"]) for result in results],
                                  registry["sha256"], registry["experiment"])
            classified_documents += 1
            print(f"Cached roles: {classified_documents} document(s), latest {identifier}", flush=True)
        store.put_metadata("prediction_model", manager.info())
    result = {**store.stats(), "pages": len(pages), "corpus_changed": changed,
              "newly_classified_documents": classified_documents, "seconds": time.perf_counter() - started,
              "database": str(store.path), "corpus_fingerprint": fingerprint,
              "prediction_scope": "Only judgment-body regions; report material, statutes and unclassified regions are unlabelled. Consumer-domain predictions require review."}
    store.put_metadata("last_build", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/processed/corpus")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--skip-predictions", action="store_true", help="Index source evidence without model inference")
    args = parser.parse_args()
    result = build_index(args.corpus, args.database, predictions=not args.skip_predictions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
