"""Read the approved train/dev GPU bundle without Torch or source-file access.

No archive is extracted and no pickle is loaded. Checks bind bytes and declared
provenance; they do not authenticate reviewers or establish legal correctness.
Pass the locally recorded ZIP SHA-256 as ``expected_sha256`` to bind the cloud
input to its packaging receipt. A self-consistent unsigned ZIP is not proof of
approval. Evaluation and quarantine inputs are never accepted by this loader.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
import hashlib
import io
import json
import math
from pathlib import Path
import re
import stat
import zipfile


PROTOCOL = "grounded_json_v4"
BUNDLE_SCHEMA = "consumer_sft_training_bundle_v1"
_FILES = {"train.jsonl", "dev.jsonl", "bundle_manifest.json"}
_SPLITS = ("train", "dev")
_HEX = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}\Z")
_CITATION = re.compile(r"S[1-9]\d*\Z")
_CATEGORIES = {"housing", "goods_warranty", "insurance"}
_TASKS = {"grounded_explanation", "case_comparison", "missing_facts",
          "provision_explanation", "appropriate_abstention"}
_DIGEST_FIELDS = {"source_export_manifest_sha256", "input_fingerprint_sha256",
                  "preparation_module_sha256", "protocol_sha256",
                  "prompt_module_sha256", "packager_sha256"}
_CHECKS = {"original_approvals_and_source_quotes_revalidated": True,
           "all_three_splits_group_disjoint": True, "evaluation_included": False,
           "quarantine_included": False, "training_performed": False,
           "actual_token_masking_implemented_by_packager": False}
_MANIFEST_KEYS = {"schema_version", "training_ready", "response_protocol",
                  "loss_scope", "splits", "checks", "limitations", *_DIGEST_FIELDS}
_ROW_KEYS = {"id", "messages", "trainable_assistant_index", "loss_scope",
             "response_protocol", "category", "task", "group_ids", "source_ids",
             "as_of_date", "reviewed_record_sha256", "origin"}


class BundleValidationError(ValueError):
    """The portable training input failed its mechanical runtime contract."""


@dataclass(frozen=True)
class BundleLimits:
    max_archive_bytes: int = 130 * 1024 * 1024
    max_entry_bytes: int = 64 * 1024 * 1024
    max_manifest_bytes: int = 1024 * 1024
    max_total_uncompressed_bytes: int = 129 * 1024 * 1024
    max_rows_per_split: int = 100_000
    max_row_bytes: int = 2_000_000
    max_messages: int = 63

    def __post_init__(self):
        if any(type(getattr(self, field.name)) is not int or getattr(self, field.name) < 1
               for field in fields(self)):
            raise BundleValidationError("Bundle limits must be positive integer bounds")


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _fail(message):
    raise BundleValidationError(message)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("Duplicate JSON keys are not accepted")
        result[key] = value
    return result


def _float(value):
    result = float(value)
    if not math.isfinite(result):
        _fail("Nonfinite JSON numbers are not accepted")
    return result


def _json(payload):
    try:
        text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        result = json.loads(text, object_pairs_hook=_pairs, parse_float=_float,
                            parse_constant=lambda value: _fail("Nonfinite JSON numbers are not accepted"))
        # JSON escapes must not smuggle invalid Unicode scalar values.
        _canonical(result)
        return result
    except BundleValidationError:
        raise
    except (ValueError, UnicodeError, RecursionError, OverflowError) as error:
        raise BundleValidationError("Input must be bounded strict UTF-8 JSON") from error


def _identifier(value):
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _hash(value):
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


def _choice(value, allowed):
    return isinstance(value, str) and value in allowed


def _text(value, maximum):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= maximum


def _date(value, optional=False):
    if value is None:
        return optional
    try:
        return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _identifiers(value, *, empty=False):
    return (isinstance(value, list) and (empty or bool(value))
            and all(_identifier(item) for item in value) and len(value) == len(set(value)))


def _answer_text(value, maximum):
    return (_text(value, maximum) and not re.search(r"\[S\d+", value)
            and "[OUT_OF_SCOPE]" not in value)


def _prompt_and_answer(row):
    prompt = _json(row["messages"][-2]["content"])
    if (not isinstance(prompt, dict) or set(prompt) != {"scenario", "documents", "evidence"}
            or not _text(prompt["scenario"], 16000) or not isinstance(prompt["documents"], dict)
            or set(prompt["documents"]) != set(row["source_ids"])):
        _fail("The final user prompt has invalid scenario/source metadata")
    for identifier, document in prompt["documents"].items():
        if (not _identifier(identifier) or not isinstance(document, dict)
                or set(document) != {"title", "date", "kind", "version_note"}
                or not _text(document["title"], 500) or not _date(document["date"], optional=True)
                or not _choice(document["kind"], {"judgment", "statute"})
                or (document["version_note"] is not None and not _text(document["version_note"], 16000))):
            _fail("A prompt document has invalid provenance metadata")
    evidence = prompt["evidence"]
    if not isinstance(evidence, list) or len(evidence) > 12:
        _fail("The final user evidence must be a bounded list")
    citations, sources = {}, set()
    expected = {"citation", "document", "pdf_page", "kind", "region", "predicted_role",
                "section_number", "source_excerpt_whitespace_reflowed"}
    for item in evidence:
        if (not isinstance(item, dict) or set(item) != expected
                or not isinstance(item["citation"], str) or not _CITATION.fullmatch(item["citation"])
                or item["citation"] in citations or not _identifier(item["document"])
                or item["document"] not in prompt["documents"]
                or type(item["pdf_page"]) is not int or item["pdf_page"] < 1
                or item["kind"] != prompt["documents"][item["document"]]["kind"]
                or item["region"] != item["kind"]
                or not _text(item["source_excerpt_whitespace_reflowed"], 6000)
                or (item["predicted_role"] is not None and not _text(item["predicted_role"], 100))
                or (item["section_number"] is not None and
                    (not isinstance(item["section_number"], str) or not re.fullmatch(r"\d{1,4}[A-Za-z]?(?:\([A-Za-z0-9]+\))*", item["section_number"])))):
            _fail("A prompt evidence entry has invalid source/citation/page metadata")
        citations[item["citation"]] = item["source_excerpt_whitespace_reflowed"]
        sources.add(item["document"])
    if sources != set(row["source_ids"]):
        _fail("Prompt evidence and row source identifiers differ")
    answer = _json(row["messages"][-1]["content"])
    if (not isinstance(answer, dict) or set(answer) != {"status", "situation", "observations", "not_established", "missing_facts", "next_steps"}
            or not _choice(answer["status"], {"draft", "insufficient_evidence", "outside_collection"})
            or not _answer_text(answer["situation"], 320) or not _answer_text(answer["not_established"], 320)
            or not isinstance(answer["observations"], list) or len(answer["observations"]) > 4):
        _fail("The final assistant target violates the grounded JSON response schema")
    if bool(answer["observations"]) != (answer["status"] == "draft"):
        _fail("Draft/fallback target status disagrees with source observations")
    seen = set()
    for item in answer["observations"]:
        if (not isinstance(item, dict) or set(item) != {"source_id", "quote", "source_point", "comparison"}
                or not isinstance(item["source_id"], str) or item["source_id"] not in citations
                or item["source_id"] in seen or not _answer_text(item["quote"], 200) or len(item["quote"].strip()) < 8
                or " ".join(item["quote"].split()) not in " ".join(citations[item["source_id"]].split())
                or not _answer_text(item["source_point"], 280) or not _answer_text(item["comparison"], 280)):
            _fail("A target observation has an invalid source or unmatched literal quotation")
        seen.add(item["source_id"])
    for field in ("missing_facts", "next_steps"):
        if not isinstance(answer[field], list) or len(answer[field]) > 3 or any(not _answer_text(value, 160) for value in answer[field]):
            _fail("The final assistant target has invalid bounded text lists")
    # Mirrors the preparation question grouping, using visible scenario/history.
    question = {"scenario": " ".join(prompt["scenario"].casefold().split()),
                "as_of_date": row["as_of_date"],
                "history": [{"role": message["role"], "content": " ".join(message["content"].casefold().split())}
                            for message in row["messages"][1:-2]]}
    return _digest(_canonical(question)), prompt["scenario"]


def _validate_row(row, split, limits):
    if (not isinstance(row, dict) or set(row) != _ROW_KEYS or not _identifier(row["id"])
            or row["response_protocol"] != PROTOCOL or row["loss_scope"] != "final_assistant_only"
            or not _choice(row["category"], _CATEGORIES) or not _choice(row["task"], _TASKS)
            or not _identifiers(row["group_ids"]) or not _identifiers(row["source_ids"], empty=True)
            or not _date(row["as_of_date"]) or not _hash(row["reviewed_record_sha256"])):
        _fail("An exported row has invalid schema, identifiers, groups, protocol or review binding")
    origin = row["origin"]
    if (not isinstance(origin, dict) or set(origin) != {"dataset", "record_id", "original_split"}
            or not _text(origin["dataset"], 200) or not _text(origin["record_id"], 300)
            or not _choice(origin["original_split"], {"unknown", "train", "dev", "test", "evaluation"})
            or any(marker in origin["dataset"].casefold() for marker in ("build", "inrhetoricalroles"))):
        _fail("An exported row has invalid or excluded source provenance")
    if origin["original_split"] in {"test", "evaluation"} or (split == "train" and origin["original_split"] == "dev"):
        _fail("Original evaluation/development provenance cannot enter this training split")
    messages = row["messages"]
    if not isinstance(messages, list) or not 3 <= len(messages) <= limits.max_messages or len(messages) % 2 != 1:
        _fail("An exported conversation has invalid message count")
    for index, message in enumerate(messages):
        role = "system" if index == 0 else "user" if index % 2 else "assistant"
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] != role or not _text(message["content"], limits.max_row_bytes)):
            _fail("An exported message has invalid roles or contents")
    if type(row["trainable_assistant_index"]) is not int or row["trainable_assistant_index"] != len(messages) - 1:
        _fail("Only the final assistant response may be a training target")
    question, scenario = _prompt_and_answer(row)
    normalized = " ".join(scenario.casefold().split())
    if split == "train" and ("kettle" in row["id"].casefold() or "pigeon water kettle" in normalized or "pigeon kettle" in normalized):
        _fail("The inspected kettle scenario is development-only")
    return question


def load_training_bundle(path, *, expected_sha256=None, limits=None):
    """Return ``{train, dev, manifest, identity}`` after bounded validation.

    ``identity`` binds the original bundle/manifest/provenance/split bytes and is
    suitable for a training configuration/checkpoint fingerprint. The producer
    already revalidates original local approvals/source files; those originals
    are deliberately absent here and cannot be reauthenticated in the cloud.
    """
    limits = BundleLimits() if limits is None else limits
    if not isinstance(limits, BundleLimits):
        _fail("Use an explicit BundleLimits instance")
    if expected_sha256 is not None and not _hash(expected_sha256):
        _fail("Expected bundle SHA-256 must be a lowercase 64-character digest")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        _fail("Training bundle must be a regular file, not a symbolic link")
    if path.stat().st_size > limits.max_archive_bytes:
        _fail("Training bundle exceeds the archive byte bound")
    with path.open("rb") as handle:
        payload = handle.read(limits.max_archive_bytes + 1)
    if len(payload) > limits.max_archive_bytes:
        _fail("Training bundle exceeds the archive byte bound")
    bundle_hash = _digest(payload)
    if expected_sha256 is not None and bundle_hash != expected_sha256:
        _fail("Training bundle checksum differs from the locally recorded receipt")
    members = {}
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            inventory = archive.infolist()
            if len(inventory) != len(_FILES) or {item.filename for item in inventory} != _FILES:
                _fail("Bundle must contain exactly train/dev JSONL and its manifest; no extra or duplicate paths")
            total = 0
            for item in inventory:
                if item.orig_filename != item.filename:
                    _fail("Original ZIP member paths must not contain hidden NUL suffixes")
                mode = item.external_attr >> 16
                bound = limits.max_manifest_bytes if item.filename == "bundle_manifest.json" else limits.max_entry_bytes
                if (item.is_dir() or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                        or item.flag_bits & 1 or item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}):
                    _fail("Bundle entries must be unencrypted regular files with supported compression")
                if item.file_size > bound:
                    _fail("A bundle member exceeds its uncompressed byte bound")
                total += item.file_size
                if total > limits.max_total_uncompressed_bytes:
                    _fail("Bundle exceeds its total uncompressed byte bound")
                with archive.open(item, "r") as handle:
                    content = handle.read(bound + 1)
                if len(content) > bound or len(content) != item.file_size:
                    _fail("A bundle member violates its declared size or byte bound")
                members[item.filename] = content
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as error:
        raise BundleValidationError("Invalid, corrupt or unsupported training ZIP") from error
    manifest = _json(members["bundle_manifest.json"])
    if (not isinstance(manifest, dict) or set(manifest) != _MANIFEST_KEYS
            or manifest["schema_version"] != BUNDLE_SCHEMA or manifest["training_ready"] is not True
            or manifest["response_protocol"] != PROTOCOL or manifest["loss_scope"] != "final_assistant_only"
            or any(not _hash(manifest[name]) for name in _DIGEST_FIELDS)
            or not isinstance(manifest["checks"], dict) or set(manifest["checks"]) != set(_CHECKS)
            or any(manifest["checks"][name] is not value for name, value in _CHECKS.items())
            or not isinstance(manifest["limitations"], list) or not manifest["limitations"]
            or any(not _text(value, 2000) for value in manifest["limitations"])):
        _fail("Bundle manifest has invalid schema, readiness, provenance hashes or preparation checks")
    if not isinstance(manifest["splits"], dict) or set(manifest["splits"]) != set(_SPLITS):
        _fail("Bundle manifest must identify train and dev only")
    rows, all_ids, group_sets, question_sets, identities = {}, set(), {}, {}, {}
    for split in _SPLITS:
        meta, name = manifest["splits"][split], split + ".jsonl"
        if (not isinstance(meta, dict) or set(meta) != {"path", "rows", "sha256"} or meta["path"] != name
                or type(meta["rows"]) is not int or not 1 <= meta["rows"] <= limits.max_rows_per_split
                or not _hash(meta["sha256"]) or _digest(members[name]) != meta["sha256"]):
            _fail("A split has invalid path, count or checksum metadata")
        rows[split], group_sets[split], question_sets[split] = [], set(), set()
        for line in members[name].splitlines():
            if not line.strip():
                continue
            if len(line) > limits.max_row_bytes:
                _fail("A JSONL row exceeds its byte bound")
            if len(rows[split]) >= limits.max_rows_per_split:
                _fail("A split exceeds its row bound")
            row = _json(line)
            question = _validate_row(row, split, limits)
            if row["id"] in all_ids:
                _fail("Record identifiers must be unique across both splits")
            all_ids.add(row["id"])
            group_sets[split].update(row["group_ids"])
            question_sets[split].add(question)
            rows[split].append(row)
        if len(rows[split]) != meta["rows"]:
            _fail("A split row count differs from its manifest")
        identities[split] = {"rows": len(rows[split]), "bytes": len(members[name]), "sha256": meta["sha256"]}
    if group_sets["train"] & group_sets["dev"]:
        _fail("Original case/conversation groups overlap between train and dev")
    if question_sets["train"] & question_sets["dev"]:
        _fail("Normalized scenario/history questions overlap between train and dev")
    identity = {"schema_version": BUNDLE_SCHEMA, "bundle_sha256": bundle_hash,
                "bundle_manifest_sha256": _digest(members["bundle_manifest.json"]),
                **{key: manifest[key] for key in sorted(_DIGEST_FIELDS)}, "splits": identities}
    identity["identity_sha256"] = _digest(_canonical(identity))
    return {"train": rows["train"], "dev": rows["dev"], "manifest": manifest, "identity": identity}
