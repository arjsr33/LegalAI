"""Reproducible, source-located PDF extraction for the reference collection.

Offsets address Python Unicode strings from Poppler, not PDF glyph positions.
No spelling, whitespace or OCR correction is applied to the quoted text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


PAGE_SEPARATOR = "\n\f\n"
SCHEMA_VERSION = 1
PDFTOTEXT = "/usr/bin/pdftotext"
PDFINFO = "/usr/bin/pdfinfo"
COLLECTIONS = (
    ("housing", "data/raw/consumer_cases/housing/manifest.json"),
    ("goods_warranty", "data/raw/consumer_cases/goods_warranty/source_manifest.json"),
    ("insurance", "data/raw/consumer_cases/insurance/source_manifest.json"),
    ("statute", "data/raw/statutes/manifest.json"),
)


@dataclass(frozen=True)
class Source:
    category: str
    manifest_path: str
    local_pdf: str
    record: dict


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_id(sha256: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Source manifest must contain a lowercase SHA-256 digest")
    return "doc_" + sha256[:20]


def load_sources(root: Path, collections=COLLECTIONS) -> tuple[list[Source], list[dict]]:
    """Read only the downloaded-record lists, retaining their original provenance."""
    root = root.resolve()
    sources, manifests, seen = [], [], set()
    for category, relative in collections:
        path = root / relative
        raw = path.read_bytes()
        manifest = json.loads(raw)
        records = manifest.get("documents", manifest.get("records"))
        if not isinstance(records, list):
            raise ValueError(f"No document record list in {relative}")
        manifests.append({"path": relative, "sha256": digest(raw), "records": len(records)})
        for record in records:
            if record.get("status") not in (None, "downloaded"):
                raise ValueError(f"Non-downloaded record in document list: {relative}")
            filename = record["local_filename"]
            pdf = (path.parent / filename).resolve()
            if pdf.parent != path.parent.resolve():
                raise ValueError(f"Unsafe local_filename in {relative}: {filename}")
            identifier = source_id(record["sha256"])
            if identifier in seen:
                raise ValueError(f"Duplicate source SHA/identifier: {identifier}")
            seen.add(identifier)
            sources.append(Source(category, relative, pdf.relative_to(root).as_posix(), record))
        unlisted = {p.name for p in path.parent.glob("*.pdf")} - {
            record["local_filename"] for record in records
        }
        if unlisted:
            raise ValueError(f"PDFs absent from {relative}: {sorted(unlisted)}")
    return sorted(sources, key=lambda s: (s.category, s.record["sha256"])), manifests


def extract_pdf(path: Path, expected_sha256: str, expected_pages: int | None = None):
    raw = path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        raise ValueError("Source does not have a PDF signature")
    if digest(raw) != expected_sha256:
        raise ValueError("Source SHA-256 does not match the provenance manifest")
    info = subprocess.run(
        [PDFINFO, str(path)], capture_output=True, check=True, timeout=60,
        encoding="utf-8", errors="replace",
    )
    match = re.search(r"^Pages:\s*(\d+)\s*$", info.stdout, re.MULTILINE)
    if not match:
        raise ValueError("pdfinfo did not provide a page count")
    count = int(match.group(1))
    if expected_pages is not None and count != expected_pages:
        raise ValueError(f"Source page count mismatch: manifest={expected_pages}, PDF={count}")
    result = subprocess.run(
        [PDFTOTEXT, "-layout", "-enc", "UTF-8", "-eol", "unix", str(path), "-"],
        capture_output=True, check=True, timeout=120,
    )
    text = result.stdout.decode("utf-8", errors="strict")
    pages = text.split("\f")
    # Poppler terminates every physical page, including an empty final page.
    if pages and pages[-1] == "":
        pages.pop()
    if len(pages) != count:
        raise ValueError(f"Extracted page count mismatch: pdfinfo={count}, text={len(pages)}")
    warnings = (info.stderr + result.stderr.decode("utf-8", errors="replace")).strip()
    return pages, warnings


def assemble_pages(document_id: str, texts: list[str]) -> tuple[str, list[dict]]:
    pages, position = [], 0
    for number, text in enumerate(texts, 1):
        pages.append({"id": f"{document_id}:p{number:04d}", "document_id": document_id,
                      "page_number": number, "text": text, "start": position,
                      "end": position + len(text)})
        position += len(text) + len(PAGE_SEPARATOR)
    return PAGE_SEPARATOR.join(texts), pages


# These patterns were checked against captions in the saved reference PDFs.
# The delivery phrase tolerates observed OCR "de! ivered" and plural judgments.
_DELIVERY = re.compile(
    r"(?im)^[ \t]*(?:[A-H][ \t]+)?(?:The['’]?[ \t]+)?(?:following[ \t]+)?"
    r"(?:Judg(?:e)?ments?|Orders?)[ \t\n]+of[ \t\n]+(?:the[ \t\n]+)?Court"
    r"[ \t\n]+(?:was|were)[ \t\n]+(?:delivered|de![ \t]+ivered|passed|pronounced)\b"
)
_HEADING = re.compile(
    r"(?im)^[ \t]*(?:J[ \t]*U[ \t]*D[ \t]*G[ \t]*E?[ \t]*M[ \t]*E[ \t]*N[ \t]*T"
    r"|O[ \t]*R[ \t]*D[ \t]*E[ \t]*R)(?:[ \t]*/[ \t]*ORDER OF THE SUPREME COURT)?[ \t]*$"
)
_AUTHOR_OPENING = re.compile(
    r"(?m)^[ \t]*(?:[A-H][ \t]+)?[A-Z][A-Z .]{2,80},[ \t]*J\.[ \t]*Leave[ \t]+granted\."
)


def document_regions(text: str, pages: list[dict], kind: str, scr_report=False):
    """Locate a conservative body boundary, without labelling headnotes reasoning."""
    if kind == "statute":
        return [(0, len(text), "statute")], []
    matches = [m for pattern in (_DELIVERY, _HEADING) if (m := pattern.search(text))]
    if not matches and scr_report:
        jurisdiction = re.search(r"CIVIL APPELLATE JURISDICTION", text)
        if jurisdiction:
            # Verified fallback: court jurisdiction/counsel followed by an author
            # and "Leave granted."; a bare judge name in a headnote is insufficient.
            opening = _AUTHOR_OPENING.search(text, jurisdiction.end(), jurisdiction.end() + 3000)
            if opening:
                matches.append(opening)
    flags = []
    if matches:
        boundary = min(m.start() for m in matches)
        regions = [(0, boundary, "report_material"), (boundary, len(text), "judgment")]
    else:
        regions = [(0, len(text), "unclassified")]
        flags.append("judgment_boundary_not_found")
    for page in pages:
        if re.search(r"\bRECORD\s+OF\s+PROCEEDINGS\b", page["text"][:1800], re.I):
            boundary = page["start"]
            regions = [(a, min(b, boundary), region) for a, b, region in regions if a < boundary]
            regions.append((boundary, len(text), "report_material"))
            flags.append("appended_record_of_proceedings")
            break
    return [(a, b, region) for a, b, region in regions if a < b], flags


def _trim_span(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


_SENTENCE_END = re.compile(r"[.!?][\"'’”\)\]]*(?=\s)")
_ABBREVIATION = re.compile(r"(?:\b(?:v|vs|no|nos|ltd|pvt|dr|mr|mrs|ms|rs|co)|\b[A-Z])\.$", re.I)


def chunk_spans(text: str, start: int, end: int, min_chars=100, max_chars=1200):
    """Page-local paragraph/sentence windows, with exact offsets and a soft minimum.

    Long paragraphs fall back to whitespace cuts. Short captions and leftovers
    remain short instead of crossing a page or evidence-region boundary.
    """
    if not 1 <= min_chars <= max_chars:
        raise ValueError("Chunk limits must satisfy 1 <= minimum <= maximum")
    start, end = _trim_span(text, start, end)
    while start < end:
        if end - start <= max_chars:
            yield start, end
            return
        limit = start + max_chars
        paragraphs = [m.start() for m in re.finditer(r"\n[ \t]*\n", text[start:limit + 1])]
        cut = start + paragraphs[-1] if paragraphs and paragraphs[-1] >= min_chars else None
        if cut is None:
            sentences = []
            for match in _SENTENCE_END.finditer(text, start, limit):
                prefix = text[max(start, match.start() - 12):match.start() + 1]
                if match.end() - start >= min_chars and not _ABBREVIATION.search(prefix):
                    sentences.append(match.end())
            cut = sentences[-1] if sentences else None
        if cut is None:
            spaces = [m.start() for m in re.finditer(r"\s+", text[start:limit + 1])]
            cut = start + spaces[-1] if spaces and spaces[-1] > 0 else limit
        a, b = _trim_span(text, start, cut)
        if a < b:
            yield a, b
        start, end = _trim_span(text, cut, end)


def make_passages(document_id: str, text: str, pages: list[dict], regions, min_chars=100, max_chars=1200):
    passages = []
    for page in pages:
        page_ordinal = 0
        for a, b, region in regions:
            a, b = max(a, page["start"]), min(b, page["end"])
            if a >= b:
                continue
            for start, end in chunk_spans(text, a, b, min_chars, max_chars):
                page_ordinal += 1
                quote = text[start:end]
                passages.append({"id": f"{page['id']}:s{page_ordinal:06d}",
                                 "document_id": document_id, "page_number": page["page_number"],
                                 "start": start, "end": end,
                                 "page_start": start - page["start"], "page_end": end - page["start"],
                                 "text": quote, "search_text": " ".join(quote.split()),
                                 "region": region, "ordinal": len(passages)})
    return passages


def _terms(record):
    terms = dict(record.get("terms_availability", {}))
    for key in ("terms_status", "source_type", "dataset", "dataset_url", "dataset_license", "dataset_license_url"):
        if key in record:
            terms[key] = record[key]
    return terms


def _version_note(record, kind):
    notes = []
    if record.get("document_as_of"):
        notes.append(f"Printed as of {record['document_as_of']}; subsequent changes are not verified.")
    if record.get("historical_reference"):
        notes.append("Historical reference; not represented as consolidated current law.")
    if record.get("scope_note"):
        notes.append(record["scope_note"])
    if kind == "judgment":
        notes.append("Selected judgment snapshot; later treatment and current-law applicability require review.")
    return " ".join(notes)


def process_source(root: Path, source: Source, output: Path, min_chars=100, max_chars=1200):
    r = source.record
    identifier = source_id(r["sha256"])
    kind = "statute" if source.category == "statute" else "judgment"
    expected_pages = r.get("pages", r.get("page_count"))
    error, warning, flags = None, "", []
    try:
        texts, warning = extract_pdf(root / source.local_pdf, r["sha256"], expected_pages)
    except (OSError, ValueError, UnicodeError, subprocess.SubprocessError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        # Keep a visible failed document and declared page placeholders. Never
        # silently turn a bad PDF into a smaller apparently complete collection.
        texts = [""] * (expected_pages or 0)
        flags.append("extraction_failed")
    text, pages = assemble_pages(identifier, texts)
    scr = bool(r.get("dataset_path"))
    regions, region_flags = document_regions(text, pages, kind, scr)
    flags.extend(region_flags)
    if scr:
        flags.extend(["historical_ocr_may_contain_errors", "running_headers_and_footnotes_retained"])
    empty_pages = [p["page_number"] for p in pages if not p["text"].strip()]
    if empty_pages:
        flags.append("empty_pages")
    if any("\ufffd" in p["text"] for p in pages):
        flags.append("unicode_replacement_character")
    if any(0 < len(p["text"].strip()) < 100 for p in pages):
        flags.append("low_text_pages")
    if warning:
        flags.append("poppler_warning")
    if re.search(r"Signature Not Verified|Digitally signed by", text, re.I):
        flags.append("digital_signature_text_retained")
    if kind == "statute" and r.get("historical_reference"):
        flags.append("historical_statute_reference")
    text_file = output / "text" / f"{identifier}.txt"
    _write_text(text_file, text)
    status = "failed" if error else ("needs_review" if not text.strip() or "judgment_boundary_not_found" in flags else "extracted")
    document = {"id": identifier, "title": r["title"], "category": source.category, "kind": kind,
                "date": r.get("date", r.get("decision_date")), "source_url": r.get("source_url"),
                "download_url": r.get("download_url", r.get("final_url", r.get("source_url"))),
                "local_pdf": source.local_pdf, "sha256": r["sha256"], "page_count": len(pages),
                "char_count": len(text), "extraction_status": status, "quality_flags": sorted(set(flags)),
                "terms": _terms(r), "version_note": _version_note(r, kind),
                "text_path": text_file.relative_to(root).as_posix(),
                "text_sha256": digest(text.encode("utf-8")),
                "source_manifest": source.manifest_path, "court": r.get("court"),
                "document_as_of": r.get("document_as_of"),
                "historical_reference": bool(r.get("historical_reference")),
                "topic_tags": r.get("topic_tags", r.get("selection_tags", []))}
    passages = make_passages(identifier, text, pages, regions, min_chars, max_chars)
    diagnostics = {"document_id": identifier, "source_manifest": source.manifest_path,
                   "local_pdf": source.local_pdf, "empty_pages": empty_pages,
                   "poppler_warning": warning, "error": error}
    return document, pages, passages, diagnostics


def validate_document(document, text, pages, passages):
    failures = []
    if len(pages) != document["page_count"] or len(text) != document["char_count"]:
        failures.append("Document counts do not match extracted content")
    if text != PAGE_SEPARATOR.join(p["text"] for p in pages):
        failures.append("Document text is not the exact joined page text")
    if document.get("text_sha256") and digest(text.encode("utf-8")) != document["text_sha256"]:
        failures.append("Extracted document text SHA-256 mismatch")
    by_number, position = {}, 0
    for number, page in enumerate(pages, 1):
        by_number[number] = page
        if (page["document_id"] != document["id"] or page["page_number"] != number
                or page["start"] != position or page["end"] != position + len(page["text"])
                or text[page["start"]:page["end"]] != page["text"]):
            failures.append(f"Page mapping mismatch: {number}")
        position += len(page["text"]) + len(PAGE_SEPARATOR)
    previous_end = -1
    coverage = {n: [] for n in by_number}
    for ordinal, passage in enumerate(passages):
        page = by_number.get(passage["page_number"])
        if page is None:
            failures.append(f"Passage has no page: {passage['id']}")
            continue
        a, b = passage["start"], passage["end"]
        if (passage["document_id"] != document["id"] or passage["ordinal"] != ordinal
                or not page["start"] <= a < b <= page["end"] or a < previous_end
                or passage["page_start"] != a - page["start"]
                or passage["page_end"] != b - page["start"]
                or text[a:b] != passage["text"]
                or page["text"][passage["page_start"]:passage["page_end"]] != passage["text"]
                or passage["search_text"] != " ".join(passage["text"].split())):
            failures.append(f"Passage offset/content mismatch: {passage['id']}")
        coverage[page["page_number"]].append((passage["page_start"], passage["page_end"]))
        previous_end = b
    for number, page in by_number.items():
        last = 0
        for a, b in coverage[number] + [(len(page["text"]), len(page["text"]))]:
            if page["text"][last:a].strip():
                failures.append(f"Non-whitespace page text omitted from passages: {number}")
                break
            last = b
    return failures


def _write_text(path, text):
    # Readers must not observe truncated JSONL/text while a rebuild is running.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    _write_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _write_jsonl(path, records):
    _write_text(path, "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                              for record in records))


def _tool_version(tool):
    result = subprocess.run([tool, "-v"], capture_output=True, encoding="utf-8", errors="replace",
                            check=True, timeout=10)
    return (result.stdout + result.stderr).splitlines()[0]


def build_corpus(root: Path, output=None, report=None, collections=COLLECTIONS, min_chars=100, max_chars=1200):
    root = root.resolve()
    output = (output or root / "data/processed/corpus").resolve()
    report = (report or root / "reports/ingestion/validation.json").resolve()
    output.relative_to(root)
    report.relative_to(root)
    (output / "text").mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    documents, pages, passages, diagnostics, failures, source_manifests = [], [], [], [], [], []
    try:
        sources, source_manifests = load_sources(root, collections)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"schema_version": SCHEMA_VERSION, "status": "failed", "counts": {},
                  "failures": [{"error": f"{type(exc).__name__}: {exc}"}]}
        # Previous artifacts may still be useful for diagnosis, but cannot remain
        # advertised as a complete build after a source-manifest failure.
        _write_json(output / "manifest.json", {
            **result, "validation_report": report.relative_to(root).as_posix(),
            "note": "No successful build was published for the current sources; any previous JSONL is stale.",
        })
        _write_json(report, result)
        return result
    for source in sources:
        document, doc_pages, doc_passages, diagnostic = process_source(root, source, output, min_chars, max_chars)
        text = (root / document["text_path"]).read_text(encoding="utf-8")
        checks = validate_document(document, text, doc_pages, doc_passages)
        if diagnostic["error"]:
            checks.append(diagnostic["error"])
        if not text.strip():
            checks.append("Document contains no extracted non-whitespace text")
        failures.extend({"document_id": document["id"], "error": error} for error in checks)
        documents.append(document)
        pages.extend(doc_pages)
        passages.extend(doc_passages)
        diagnostics.append(diagnostic)
    identifiers = [r["id"] for rows in (documents, pages, passages) for r in rows]
    if len(set(identifiers)) != len(identifiers):
        failures.append({"error": "Duplicate document/page/passage identifiers"})
    counts = {"documents": len(documents), "judgments": sum(d["kind"] == "judgment" for d in documents),
              "statutes": sum(d["kind"] == "statute" for d in documents), "pages": len(pages),
              "passages": len(passages), "characters": sum(d["char_count"] for d in documents),
              "documents_by_category": dict(sorted(Counter(d["category"] for d in documents).items())),
              "passages_by_region": dict(sorted(Counter(p["region"] for p in passages).items())),
              "extraction_status": dict(sorted(Counter(d["extraction_status"] for d in documents).items()))}
    status = "failed" if failures else "complete"
    result = {"schema_version": SCHEMA_VERSION, "status": status, "counts": counts,
              "failures": failures, "checks": {"source_sha256_verified": not any(d["error"] for d in diagnostics),
              "all_source_records_represented": len(documents) == len(sources),
              "all_page_and_passage_offsets_valid": not failures,
              "unique_identifiers": len(set(identifiers)) == len(identifiers)},
              "quality_flags": {d["id"]: d["quality_flags"] for d in documents if d["quality_flags"]},
              "document_diagnostics": diagnostics,
              "limitations": ["Offsets reference extracted Unicode text, not PDF glyph coordinates.",
                              "Paragraph/sentence segmentation is heuristic and is not a gold rhetorical-role annotation.",
                              "Historical OCR, running headers and footnotes are retained; no OCR correction is invented.",
                              "Digital signature stamps and watermarks can interrupt extracted reading order; inspect the original PDF."]}
    for name, rows in (("documents", documents), ("pages", pages), ("passages", passages)):
        _write_jsonl(output / f"{name}.jsonl", rows)
    expected_texts = {Path(d["text_path"]).name for d in documents}
    for stale in (output / "text").glob("doc_*.txt"):
        if stale.name not in expected_texts:
            stale.unlink()
    artifacts = {name: {"path": (output / name).relative_to(root).as_posix(),
                        "sha256": digest((output / name).read_bytes())}
                 for name in ("documents.jsonl", "pages.jsonl", "passages.jsonl")}
    manifest = {"schema_version": SCHEMA_VERSION, "status": status, "counts": counts,
                "source_manifests": source_manifests, "artifacts": artifacts,
                "validation_report": report.relative_to(root).as_posix(),
                "builder": {"module_sha256": digest(Path(__file__).read_bytes()),
                            "python_version": sys.version.split()[0],
                            "pdftotext_version": _tool_version(PDFTOTEXT),
                            "pdfinfo_version": _tool_version(PDFINFO)},
                "extraction": {"tool": PDFTOTEXT, "arguments": ["-layout", "-enc", "UTF-8", "-eol", "unix"],
                               "offset_unit": "Python Unicode code points", "end_offsets": "exclusive",
                               "page_separator": PAGE_SEPARATOR, "normalization": "none on quoted text"},
                "segmentation": {"min_chars_soft": min_chars, "max_chars": max_chars,
                                 "page_local": True, "region_boundaries_preserved": True,
                                 "policy": "Paragraph then sentence boundaries, whitespace fallback; short captions retained."}}
    _write_json(output / "manifest.json", manifest)
    _write_json(report, result)
    return result
