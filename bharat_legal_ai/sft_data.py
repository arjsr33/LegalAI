"""Prepare reviewed consumer answer examples; never fit or manufacture legal labels.

Mechanical source/protocol checks are separate from substantive human review.
Output is local JSONL with final-assistant-only loss metadata for a future trainer.
"""
from __future__ import annotations

from collections import defaultdict
import copy
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urlsplit

from .answers import build_messages
from .grounded_protocol import PROTOCOL, DraftProtocolError, render_draft

SCHEMA = "consumer_sft_v1"
SOURCE_SCHEMA = "consumer_sft_sources_v1"
POLICY_SCHEMA = "consumer_sft_split_policy_v1"
SPLITS = ("train", "dev", "evaluation")
CATEGORIES = {"housing", "goods_warranty", "insurance"}
TASKS = {"grounded_explanation", "case_comparison", "missing_facts", "provision_explanation", "appropriate_abstention"}
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}$")
HEX = re.compile(r"^[a-f0-9]{64}$")
DEFAULT_POLICY = {"schema_version": POLICY_SCHEMA, "seed": "consumer-sft-v1",
                  "fractions": {"train": 0.7, "dev": 0.15, "evaluation": 0.15},
                  "assignments": {}, "minimum_counts": {"train": 20, "dev": 5, "evaluation": 5}}
QUALIFICATION_SCHEMA = "consumer_accepted_version_qualifications_v1"
QUALIFIED_PREPARATION_PROTOCOL = "consumer_sft_preparation_qualified_v2"
# The preserved v1 implementation is identified by saved preparation reports.
# Compatibility verifies its exact other provenance and all output bytes; it
# never rewrites those reports or treats an arbitrary old module as supported.
LEGACY_PREPARATION_MODULE_SHA256 = "fa2aaba00a037a123ba7f016c3b5ff3d0fc1ddf8f36014c8712d81d09708ede5"


class PreparationError(ValueError):
    """Invalid source/provenance configuration; no usable export was made."""


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def record_digest(record):
    """Bind approval to the complete reviewed record, excluding approval metadata."""
    return digest(canonical_json({k: v for k, v in record.items() if k not in {"review", "source_check"}}).encode())


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PreparationError("Duplicate JSON object key")
        result[key] = value
    return result


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_json_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(PreparationError("Nonfinite JSON number")))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PreparationError("Cannot read a valid UTF-8 JSON configuration") from error


def _text(value, maximum=1000):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= maximum


def _identifier(value):
    return isinstance(value, str) and bool(IDENTIFIER.fullmatch(value))


def _date(value, optional=False):
    if value is None and optional:
        return True
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _safe_file(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise PreparationError("Source paths must be contained relative paths")
    candidate = root / relative
    if any(part.is_symlink() for part in (candidate, *candidate.parents) if part != root.parent):
        raise PreparationError("Symbolic links are not accepted as source paths")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise PreparationError("Source path is missing or outside the project")
    return resolved


def _candidate_records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                if len(line.encode()) > 2_000_000:
                    raise PreparationError("Candidate line exceeds 2 MB")
                try:
                    row = json.loads(line, object_pairs_hook=_json_pairs,
                                     parse_constant=lambda _: (_ for _ in ()).throw(PreparationError("Nonfinite JSON number")))
                except (json.JSONDecodeError, PreparationError) as error:
                    raise PreparationError("A candidate line is not valid strict JSON") from error
                yield path, line_number, row


def adjacent_version_qualifications(candidate_paths):
    """Find accepted sidecars without interpreting or applying their contents."""
    adjacent = {path.parent / "statutory_qualifications.json" for path in map(Path, candidate_paths)}
    return sorted((path for path in adjacent if path.exists() or path.is_symlink()), key=str)


def load_version_qualifications(path, root, records, sources):
    """Verify a content-bound acceptance sidecar without approving any record.

    Extra top-level ancestry metadata is fingerprinted but never inserted into
    model context. Acceptance fields record assertions, not authenticated identity
    or expert/current-law certification. Targets and original sources stay intact.
    """
    root = Path(root).resolve()
    path = Path(path)
    relative = str(path.relative_to(root)) if path.is_absolute() and path.is_relative_to(root) else str(path)
    path = _safe_file(root, relative)
    if path.stat().st_size > 4_000_000:
        raise PreparationError("Version qualifications exceed the 4 MB bound")
    value = read_json(path)
    if (not isinstance(value, dict) or value.get("schema_version") != QUALIFICATION_SCHEMA
            or not _text(value.get("accepted_by"), 200) or not _date(value.get("accepted_on"))
            or not _text(value.get("scope"), 2000)
            or value.get("no_blanket_current_law_certification") is not True
            or value.get("source_reuse_permission_inferred") is not False):
        raise PreparationError("Invalid accepted version-qualification schema or scope")
    report = value.get("source_report")
    if (not isinstance(report, dict) or set(report) != {"path", "sha256"}
            or not isinstance(report["sha256"], str) or not HEX.fullmatch(report["sha256"])):
        raise PreparationError("Version qualifications require a bound source report")
    report_path = _safe_file(root, report["path"])
    if report_path.stat().st_size > 4_000_000 or digest(report_path.read_bytes()) != report["sha256"]:
        raise PreparationError("Version-qualification source report checksum differs")

    def link(item):
        if (not isinstance(item, dict) or set(item) != {"example_number", "candidate_id", "record_sha256"}
                or type(item["example_number"]) is not int or item["example_number"] < 1
                or not _identifier(item["candidate_id"]) or not isinstance(item["record_sha256"], str)
                or not HEX.fullmatch(item["record_sha256"])):
            raise PreparationError("Invalid version-qualification record link")
        return item["candidate_id"]

    applies = value.get("applies_to")
    if not isinstance(applies, list) or not 1 <= len(applies) <= 10000:
        raise PreparationError("Version qualifications require bounded record links")
    links, numbers = {}, set()
    for item in applies:
        identifier = link(item)
        if identifier in links or item["example_number"] in numbers:
            raise PreparationError("Repeated version-qualification ID or example number")
        links[identifier] = item
        numbers.add(item["example_number"])
    matched = {}
    for row in records:
        if not isinstance(row, dict) or row.get("id") not in links:
            continue
        identifier = row["id"]
        if identifier in matched:
            raise PreparationError("A qualified record occurs more than once")
        binding = record_digest(row)
        review = row.get("review")
        if (binding != links[identifier]["record_sha256"] or not isinstance(review, dict)
                or _review_state(review, binding)[0] != "approved"
                or review.get("reviewer") != value["accepted_by"]
                or review.get("checked_at") > value["accepted_on"]):
            raise PreparationError("Version qualifications require matching content-approved record/reviewer/date hashes")
        evidence = row.get("evidence")
        if (not isinstance(evidence, list)
                or not any(sources.get(e.get("source_id"), {}).get("metadata", {}).get("kind") == "statute"
                           for e in evidence if isinstance(e, dict))):
            raise PreparationError("Version qualifications must link original statutory evidence")
        matched[identifier] = binding
    if set(matched) != set(links):
        raise PreparationError("Version qualifications reference missing or unknown candidate IDs")
    notes = {identifier: [value["scope"]] for identifier in links}
    specific = value.get("qualifications")
    if not isinstance(specific, list) or len(specific) > 10000:
        raise PreparationError("Invalid version-qualification requirements")
    for qualification in specific:
        if (not isinstance(qualification, dict) or not _text(qualification.get("requirement"), 2000)
                or qualification.get("current_answer_fields_changed") is not False
                or not isinstance(qualification.get("examples"), list) or not qualification["examples"]):
            raise PreparationError("Version qualifications cannot modify approved answer fields")
        text = qualification["requirement"]
        if "future_amendment_effective_from" in qualification:
            if not _date(qualification["future_amendment_effective_from"]):
                raise PreparationError("Invalid future-amendment effective date")
            text += "\nFuture amendment effective from: " + qualification["future_amendment_effective_from"] + ". Distinguish this from the selected existing source version."
        if "commencement_position" in qualification:
            if qualification["commencement_position"] != "not_conclusively_verified":
                raise PreparationError("Unverified commencement qualification cannot certify current law")
            text += "\nCommencement is not conclusively verified; keep the explanation bound to the supplied source."
        seen = set()
        for item in qualification["examples"]:
            identifier = link(item)
            if identifier in seen or links.get(identifier) != item:
                raise PreparationError("A requirement differs from its version-qualification record link")
            notes[identifier].append(text)
            seen.add(identifier)
    by_record = {}
    for identifier, parts in notes.items():
        note = "Accepted source-version qualification (context metadata, not additional source evidence):\n" + "\n".join(parts)
        if len(note) > 12000:
            raise PreparationError("Version-qualification context exceeds its text bound")
        by_record[identifier] = {"record_sha256": matched[identifier], "note": note}
    return {"by_record": by_record,
            "provenance": {"path": str(path.relative_to(root)), "sha256": digest(path.read_bytes()),
                           "source_report": report, "accepted_by": value["accepted_by"], "accepted_on": value["accepted_on"]}}


def apply_version_qualifications(example, qualifications):
    """Return a qualified prompt copy; the final assistant answer never changes."""
    if qualifications is None or example["id"] not in qualifications["by_record"]:
        return example
    qualification = qualifications["by_record"][example["id"]]
    if example["reviewed_record_sha256"] != qualification["record_sha256"]:
        raise PreparationError("Qualified prompt record hash is stale")
    result = copy.deepcopy(example)
    prompt = json.loads(result["messages"][-2]["content"], object_pairs_hook=_json_pairs)
    changed = False
    for document in prompt["documents"].values():
        if document["kind"] != "statute":
            continue
        original = document.get("version_note")
        if original is not None and not _text(original, 16000):
            raise PreparationError("A statutory source has invalid version-note metadata")
        note = (original + "\n" if original else "") + qualification["note"]
        if len(note) > 16000:
            raise PreparationError("Combined statutory version context exceeds its text bound")
        document["version_note"] = note
        changed = True
    if not changed:
        raise PreparationError("Qualified prompt has no statutory document")
    result["messages"][-2]["content"] = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    return result


def load_sources(registry_path, root):
    registry = read_json(registry_path)
    if not isinstance(registry, dict) or registry.get("schema_version") != SOURCE_SCHEMA or not isinstance(registry.get("sources"), list):
        raise PreparationError("Invalid source registry schema")
    sources = {}
    for source in registry["sources"]:
        if not isinstance(source, dict):
            raise PreparationError("Invalid source registry entry")
        identifier = source.get("source_id")
        if not _identifier(identifier) or identifier in sources:
            raise PreparationError("Invalid or repeated source identifier")
        if source.get("kind") not in {"judgment", "statute"} or not _text(source.get("title"), 500):
            raise PreparationError("A source must identify an original judgment or statutory instrument")
        if source["kind"] == "judgment" and not _identifier(source.get("group_id")):
            raise PreparationError("Judgment sources require a case/related-proceeding group")
        if not isinstance(source.get("url"), str):
            raise PreparationError("Sources require an HTTPS provenance URL without credentials")
        try:
            url = urlsplit(source["url"])
        except ValueError as error:
            raise PreparationError("Sources require a valid HTTPS provenance URL") from error
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise PreparationError("Sources require an HTTPS provenance URL without credentials")
        for field in ("date", "effective_from", "effective_to"):
            if not _date(source.get(field), optional=True):
                raise PreparationError("Source dates must be ISO dates or null")
        if source.get("effective_from") and source.get("effective_to") and source["effective_from"] > source["effective_to"]:
            raise PreparationError("Source effective-date interval is reversed")
        payloads = {}
        for field, hash_field in (("path", "sha256"), ("text_path", "text_sha256")):
            if not isinstance(source.get(hash_field), str) or not HEX.fullmatch(source[hash_field]):
                raise PreparationError("Sources require SHA-256 provenance")
            path = _safe_file(root, source.get(field))
            payloads[field] = path.read_bytes()
            if digest(payloads[field]) != source[hash_field]:
                raise PreparationError("A registered source checksum does not match its file")
        try:
            text = payloads["text_path"].decode("utf-8")
        except UnicodeError as error:
            raise PreparationError("Source text must be UTF-8") from error
        pages = source.get("pages")
        if not isinstance(pages, list) or not pages:
            raise PreparationError("Sources require verified page/character intervals")
        page_map = {}
        for page in pages:
            if (not isinstance(page, dict) or type(page.get("page_number")) is not int or page["page_number"] < 1
                    or page["page_number"] in page_map or type(page.get("start")) is not int
                    or type(page.get("end")) is not int or not 0 <= page["start"] <= page["end"] <= len(text)):
                raise PreparationError("Invalid or duplicate source page interval")
            page_map[page["page_number"]] = page
        ordered = sorted(pages, key=lambda item: item["page_number"])
        if any(left["end"] > right["start"] for left, right in zip(ordered, ordered[1:])):
            raise PreparationError("Source page intervals overlap or run backwards")
        sources[identifier] = {"metadata": source, "text": text, "pages": page_map}
    return sources


def validate_policy(policy):
    if not isinstance(policy, dict) or policy.get("schema_version") != POLICY_SCHEMA or not _text(policy.get("seed"), 200):
        raise PreparationError("Invalid split policy schema/seed")
    fractions = policy.get("fractions")
    if (not isinstance(fractions, dict) or set(fractions) != set(SPLITS)
            or any(type(value) not in (float, int) or not 0 < value < 1 for value in fractions.values())
            or abs(sum(fractions.values()) - 1) > 1e-10):
        raise PreparationError("Split fractions must be positive and sum to one")
    assignments = policy.get("assignments")
    if not isinstance(assignments, dict) or any(not _identifier(group) or split not in SPLITS for group, split in assignments.items()):
        raise PreparationError("Invalid predeclared group assignments")
    minimum = policy.get("minimum_counts")
    if not isinstance(minimum, dict) or set(minimum) != set(SPLITS) or any(type(count) is not int or count < 1 for count in minimum.values()):
        raise PreparationError("Each split requires a positive readiness count")
    return policy


def _review_state(review, expected_digest):
    if not isinstance(review, dict) or review.get("status") not in {"approved", "pending", "rejected"}:
        return "pending", "approval_missing"
    if review["status"] != "approved":
        return review["status"], "approval_" + review["status"]
    if not _text(review.get("reviewer"), 200) or not _date(review.get("checked_at")):
        return "pending", "approval_reviewer_or_date_missing"
    if review.get("content_sha256") != expected_digest:
        return "pending", "approval_content_binding_mismatch"
    return "approved", None


def validate_record(record, sources, registry_sha256):
    """Return eligibility, reason codes, exported example and linked source groups."""
    rejected, pending = [], []
    if not isinstance(record, dict):
        return "rejected", ["record_not_object"], None, set()
    # Acquisition queues deliberately lack verified source links and targets.
    # Preserve these as pending review, never infer approval from their prose.
    if (record.get("training_eligible") is False and record.get("rights_status") == "unknown"
            and record.get("review_status") == "pending" and _text(record.get("candidate_id"), 200)):
        return "pending", ["candidate_requires_source_linked_review_schema"], None, set()
    required = {"schema_version", "id", "category", "task", "scenario", "answer", "as_of_date", "group_ids",
                "rights", "review", "source_check", "evidence", "evaluation_history", "origin", "source_registry_sha256"}
    if not required.issubset(record) or set(record) - required - {"history"}:
        return "rejected", ["record_fields_invalid"], None, set()
    if record["schema_version"] != SCHEMA or not _identifier(record["id"]):
        rejected.append("schema_or_identifier_invalid")
    if not isinstance(record["category"], str) or record["category"] not in CATEGORIES or not isinstance(record["task"], str) or record["task"] not in TASKS:
        rejected.append("outside_consumer_answer_scope")
    if not _text(record["scenario"], 12000) or not _date(record["as_of_date"]):
        rejected.append("scenario_or_date_invalid")
    groups = record["group_ids"]
    if not isinstance(groups, list) or not groups or len(groups) != len(set(str(x) for x in groups)) or any(not _identifier(x) for x in groups):
        return "rejected", [*rejected, "original_groups_invalid"], None, set()
    groups = set(groups)
    if record["source_registry_sha256"] != registry_sha256:
        rejected.append("source_registry_binding_mismatch")
    origin = record["origin"]
    if (not isinstance(origin, dict) or set(origin) != {"dataset", "record_id", "original_split"}
            or not _text(origin.get("dataset"), 200) or not _text(origin.get("record_id"), 300)
            or origin.get("original_split") not in {"unknown", "train", "dev", "test", "evaluation"}):
        rejected.append("original_provenance_invalid")
    elif any(marker in origin["dataset"].lower() for marker in ("build", "inrhetoricalroles")):
        rejected.append("BUILD_excluded_from_initial_answer_training")
    rights = record["rights"]
    if not isinstance(rights, dict) or rights.get("status") not in {"allowed", "pending", "denied"}:
        pending.append("reuse_terms_unreviewed")
    elif rights["status"] == "denied":
        rejected.append("reuse_not_allowed")
    elif rights["status"] == "pending" or not _text(rights.get("basis"), 1500) or not _text(rights.get("reviewer"), 200):
        pending.append("reuse_terms_pending")
    try:
        binding = record_digest(record)
    except (TypeError, ValueError):
        return "rejected", [*rejected, "record_not_canonical_JSON"], None, groups
    for field in ("review", "source_check"):
        state, reason = _review_state(record[field], binding)
        if state == "rejected": rejected.append(field + ":" + reason)
        elif state != "approved": pending.append(field + ":" + reason)
    evaluation = record["evaluation_history"]
    if (not isinstance(evaluation, dict) or set(evaluation) != {"published_test", "previously_inspected", "used_for_tuning"}
            or any(type(value) is not bool for value in evaluation.values())):
        rejected.append("evaluation_history_invalid")
    built_evidence, source_ids, citations = [], set(), set()
    evidence_rows = record["evidence"]
    if not isinstance(evidence_rows, list) or len(evidence_rows) > 12:
        rejected.append("evidence_invalid")
        evidence_rows = []
    for item in evidence_rows:
        if (not isinstance(item, dict) or set(item) - {"source_id", "source_sha256", "citation", "start", "end", "page_number", "section_number"}
                or not {"source_id", "source_sha256", "citation", "start", "end", "page_number"}.issubset(item)):
            rejected.append("evidence_fields_invalid"); continue
        identifier = item["source_id"]
        if not isinstance(identifier, str) or identifier not in sources:
            rejected.append("unknown_source"); continue
        source = sources[identifier]
        meta = source["metadata"]
        source_ids.add(identifier)
        if meta["kind"] == "judgment": groups.add(meta["group_id"])
        citation = item["citation"]
        if not isinstance(citation, str) or not re.fullmatch(r"S[1-9]\d*", citation) or citation in citations:
            rejected.append("evidence_citation_invalid"); continue
        citations.add(citation)
        start, end, page_number = item["start"], item["end"], item["page_number"]
        page = source["pages"].get(page_number) if type(page_number) is int else None
        if (item["source_sha256"] != meta["sha256"] or type(start) is not int or type(end) is not int
                or page is None or not page["start"] <= start < end <= page["end"]):
            rejected.append("evidence_source_or_page_mismatch"); continue
        excerpt = source["text"][start:end]
        if len(excerpt) > 6000 or not excerpt.strip():
            rejected.append("evidence_excerpt_invalid"); continue
        section = item.get("section_number")
        if section is not None and (not isinstance(section, str) or not re.fullmatch(r"\d{1,4}[A-Za-z]?(?:\([A-Za-z0-9]+\))*", section)):
            rejected.append("section_anchor_invalid"); continue
        built_evidence.append({"citation": citation, "context_excerpt": excerpt,
                               "document_id": identifier, "document": {"title": meta["title"], "date": meta.get("date"),
                                   "kind": meta["kind"], "version_note": meta.get("version_note")},
                               "region": "judgment" if meta["kind"] == "judgment" else "statute",
                               "page_number": page_number, "section_number": section})
    history = record.get("history", [])
    history_messages = []
    if not isinstance(history, list) or len(history) > 60 or len(history) % 2:
        rejected.append("history_invalid"); history = []
    for index, turn in enumerate(history):
        if (not isinstance(turn, dict) or set(turn) != {"role", "content", "group_ids", "source_ids"}
                or turn.get("role") != ("user" if index % 2 == 0 else "assistant") or not _text(turn.get("content"), 16000)
                or not isinstance(turn.get("group_ids"), list) or not turn["group_ids"]
                or any(not _identifier(group) for group in turn["group_ids"])
                or not isinstance(turn.get("source_ids"), list) or any(not isinstance(source, str) or source not in sources for source in turn["source_ids"])):
            rejected.append("history_fields_or_sources_invalid"); continue
        groups.update(turn["group_ids"])
        for identifier in turn["source_ids"]:
            if identifier not in source_ids: rejected.append("history_source_missing_from_evidence")
            if sources[identifier]["metadata"]["kind"] == "judgment": groups.add(sources[identifier]["metadata"]["group_id"])
        history_messages.append({"role": turn["role"], "content": turn["content"]})
    answer = record["answer"]
    if not isinstance(answer, dict):
        rejected.append("answer_requires_grounded_JSON_object")
    else:
        try:
            if answer.get("status") in {"outside_collection", "insufficient_evidence"} and answer.get("observations"):
                raise DraftProtocolError("Fallback statuses require empty observations")
            render_draft(canonical_json(answer), built_evidence)
        except (DraftProtocolError, TypeError, ValueError, KeyError):
            rejected.append("answer_protocol_or_literal_quote_invalid")
    if rejected:
        return "rejected", sorted(set(rejected + pending)), None, groups
    if pending:
        return "pending", sorted(set(pending)), None, groups
    prompt = build_messages(record["scenario"], built_evidence)
    messages = [prompt[0], *history_messages, prompt[1], {"role": "assistant", "content": canonical_json(answer)}]
    example = {"id": record["id"], "messages": messages, "trainable_assistant_index": len(messages) - 1,
               "loss_scope": "final_assistant_only", "response_protocol": PROTOCOL,
               "category": record["category"], "task": record["task"], "group_ids": sorted(groups),
               "source_ids": sorted(source_ids), "as_of_date": record["as_of_date"],
               "reviewed_record_sha256": binding, "origin": origin}
    return "approved", [], example, groups


class _Groups:
    def __init__(self): self.parent = {}
    def find(self, value):
        self.parent.setdefault(value, value)
        if self.parent[value] != value: self.parent[value] = self.find(self.parent[value])
        return self.parent[value]
    def link(self, values):
        values = sorted(values)
        if not values: return
        for value in values: self.parent[self.find(value)] = self.find(values[0])


def _normal(value):
    return " ".join(value.casefold().split())


def _question_key(row):
    return digest(canonical_json({"scenario": _normal(row.get("scenario", "")), "as_of_date": row.get("as_of_date"),
                                  "history": [{"role": turn.get("role"), "content": _normal(turn.get("content", ""))}
                                              for turn in row.get("history", []) if isinstance(turn, dict)]}).encode())


def _forced_splits(row):
    values = set()
    history = row.get("evaluation_history", {})
    origin = row.get("origin", {})
    if history.get("published_test") or origin.get("original_split") in {"test", "evaluation"}:
        values.add("evaluation")
    if (history.get("previously_inspected") or history.get("used_for_tuning") or origin.get("original_split") == "dev"
            or "kettle" in str(row.get("id", "")).lower()
            or "pigeon water kettle" in _normal(str(row.get("scenario", "")))
            or "pigeon kettle" in _normal(str(row.get("scenario", "")))):
        values.add("dev")
    return values


def _jsonl(rows):
    return "".join(canonical_json(row) + "\n" for row in rows).encode()


def prepare_dataset(*, root, candidate_paths, source_registry, output, policy=None, version_qualifications=None):
    """Validate local candidates, preserve groups and write an immutable export.

    ``training_ready`` means mechanical data prerequisites passed, not legal
    accuracy or adequate statistical power. No model training occurs here.
    """
    root = Path(root).resolve()
    input_paths = [Path(source_registry), *(Path(path) for path in candidate_paths)]
    for path in input_paths:
        # Inspect before resolve(), which otherwise hides an input symlink.
        if any(part.is_symlink() for part in (path, *path.parents) if part != root.parent):
            raise PreparationError("Input files must not use symbolic links")
    source_registry = input_paths[0].resolve()
    candidate_paths = [path.resolve() for path in input_paths[1:]]
    output = Path(output)
    if output.is_symlink() or not output.resolve().is_relative_to(root / "data/processed"):
        raise PreparationError("Write exports only under the project's data/processed directory")
    for path in [source_registry, *candidate_paths]:
        if not path.is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise PreparationError("Input files must be regular files within the project")
    policy = validate_policy(DEFAULT_POLICY if policy is None else policy)
    registry_sha256 = digest(source_registry.read_bytes())
    sources = load_sources(source_registry, root)
    qualifications = (load_version_qualifications(version_qualifications, root,
                      (row for _, _, row in _candidate_records(candidate_paths)), sources)
                      if version_qualifications is not None else None)
    module_path = Path(__file__)
    provenance = {"candidates": [{"path": str(path.relative_to(root)), "sha256": digest(path.read_bytes())} for path in candidate_paths],
                  "source_registry": {"path": str(source_registry.relative_to(root)), "sha256": registry_sha256},
                  "source_files": [{"source_id": identifier, "sha256": source["metadata"]["sha256"],
                                    "text_sha256": source["metadata"]["text_sha256"]} for identifier, source in sorted(sources.items())],
                  "policy": policy, "preparation_module_sha256": digest(module_path.read_bytes()),
                  "protocol_sha256": digest((module_path.parent / "grounded_protocol.py").read_bytes()),
                  "prompt_module_sha256": digest((module_path.parent / "answers.py").read_bytes()),
                  "response_protocol": PROTOCOL}
    if qualifications is not None:
        provenance["preparation_protocol"] = QUALIFIED_PREPARATION_PROTOCOL
        provenance["version_qualifications"] = qualifications["provenance"]
    fingerprint = digest(canonical_json(provenance).encode())
    manifest_path = output / "manifest.json"
    if output.exists():
        if not manifest_path.is_file(): raise PreparationError("Existing output has no provenance manifest; use a new version directory")
        manifest = read_json(manifest_path)
        if not isinstance(manifest, dict) or manifest.get("schema_version") != "consumer_sft_export_v1":
            raise PreparationError("Existing output has an unsupported export schema")
        legacy_reuse = False
        if manifest.get("input_fingerprint_sha256") != fingerprint:
            legacy = {**provenance, "preparation_module_sha256": LEGACY_PREPARATION_MODULE_SHA256}
            if (qualifications is not None or manifest.get("provenance") != legacy
                    or manifest.get("input_fingerprint_sha256") != digest(canonical_json(legacy).encode())):
                raise PreparationError("Existing export provenance differs; use a new documented version")
            legacy_reuse = True
        elif manifest.get("provenance") != provenance:
            raise PreparationError("Existing export provenance differs from its fingerprint")
        files = manifest.get("files")
        expected_files = {split + ".jsonl" for split in SPLITS} | {"pending.jsonl", "rejected.jsonl", "group_assignments.json"}
        if (not isinstance(files, list) or len(files) != len(expected_files)
                or any(not isinstance(item, dict) or item.get("path") not in expected_files for item in files)
                or {item["path"] for item in files} != expected_files):
            raise PreparationError("An existing export has an invalid file inventory")
        for item in files:
            target = output / item["path"]
            if (target.is_symlink() or not target.is_file() or digest(target.read_bytes()) != item.get("sha256")
                    or type(item.get("bytes")) is not int or target.stat().st_size != item["bytes"]):
                raise PreparationError("An existing export file changed; do not overwrite it")
        return {**manifest, "reused_existing": True, "legacy_preparation_verified": legacy_reuse}
    adjacent = adjacent_version_qualifications(candidate_paths)
    if adjacent and qualifications is None:
        raise PreparationError("Candidates have accepted statutory_qualifications.json; new exports require --version-qualifications")
    for adjacent_path in adjacent:
        checked = _safe_file(root, str(adjacent_path.relative_to(root)))
        if digest(checked.read_bytes()) != qualifications["provenance"]["sha256"]:
            raise PreparationError("Explicit version qualifications differ from the candidate-adjacent accepted sidecar")
    entries, ids, groups = [], defaultdict(list), _Groups()
    for path, line_number, row in _candidate_records(candidate_paths):
        state, reasons, example, linked = validate_record(row, sources, registry_sha256)
        if example is not None:
            example = apply_version_qualifications(example, qualifications)
        entry = {"record": row, "state": state, "reasons": reasons, "example": example,
                 "groups": linked, "origin_file": str(path.relative_to(root)), "line": line_number}
        entries.append(entry)
        if isinstance(row, dict) and _identifier(row.get("id")): ids[row["id"]].append(entry)
        groups.link(linked)
    for repeated in ids.values():
        if len(repeated) > 1:
            for entry in repeated:
                entry["state"] = "rejected"; entry["reasons"].append("duplicate_record_identifier")
    # Same normalized scenario/context across unrelated groups is quarantined,
    # even if answers differ. Do not silently assign conflicting labels.
    questions = defaultdict(list)
    for entry in entries:
        if entry["state"] == "approved": questions[_question_key(entry["record"])].append(entry)
    for duplicates in questions.values():
        roots = {groups.find(group) for entry in duplicates for group in entry["groups"]}
        if len(duplicates) > 1 and len(roots) > 1:
            for entry in duplicates:
                entry["state"] = "rejected"; entry["reasons"].append("duplicate_question_across_source_groups")
    members = defaultdict(set)
    for group in list(groups.parent): members[groups.find(group)].add(group)
    forced = defaultdict(set)
    for component, linked in members.items():
        forced[component].update(policy["assignments"][group] for group in linked if group in policy["assignments"])
    for entry in entries:
        if isinstance(entry["record"], dict) and isinstance(entry["record"].get("evaluation_history"), dict) and isinstance(entry["record"].get("origin"), dict):
            for group in entry["groups"]: forced[groups.find(group)].update(_forced_splits(entry["record"]))
    assigned = {}
    for component, linked in members.items():
        if len(forced[component]) > 1: continue
        if forced[component]: assigned[component] = next(iter(forced[component])); continue
        fraction = int(digest((policy["seed"] + "\n" + "\n".join(sorted(linked))).encode()), 16) / 2**256
        assigned[component] = "train" if fraction < policy["fractions"]["train"] else "dev" if fraction < policy["fractions"]["train"] + policy["fractions"]["dev"] else "evaluation"
    split_rows = {split: [] for split in SPLITS}
    pending_rows, rejected_rows, assignment_rows = [], [], []
    for component, linked in sorted(members.items(), key=lambda item: sorted(item[1])):
        assignment_rows.append({"group_ids": sorted(linked), "split": assigned.get(component),
                                "conflict": len(forced[component]) > 1})
    for entry in entries:
        if entry["state"] == "approved":
            component = groups.find(next(iter(entry["groups"])))
            if component not in assigned:
                entry["state"] = "rejected"; entry["reasons"].append("conflicting_group_split_requirements")
            else:
                split_rows[assigned[component]].append(entry["example"])
                continue
        quarantined = {"record": entry["record"], "reasons": sorted(set(entry["reasons"])),
                       "candidate_file": entry["origin_file"], "line": entry["line"]}
        (pending_rows if entry["state"] == "pending" else rejected_rows).append(quarantined)
    counts = {split: len(rows) for split, rows in split_rows.items()}
    readiness = [split + "_below_minimum" for split in SPLITS if counts[split] < policy["minimum_counts"][split]]
    files = {split + ".jsonl": _jsonl(sorted(rows, key=lambda row: row["id"])) for split, rows in split_rows.items()}
    files.update({"pending.jsonl": _jsonl(pending_rows), "rejected.jsonl": _jsonl(rejected_rows),
                  "group_assignments.json": (canonical_json(assignment_rows) + "\n").encode()})
    manifest = {"schema_version": "consumer_sft_export_v1", "status": "ready" if not readiness else "not_ready",
                "training_ready": not readiness, "readiness_reasons": readiness, "response_protocol": PROTOCOL,
                "loss_scope": "final_assistant_only", "counts": {**counts, "pending": len(pending_rows), "rejected": len(rejected_rows), "input": len(entries)},
                "splits": {split: {"path": split + ".jsonl", "rows": counts[split], "sha256": digest(files[split + ".jsonl"])} for split in SPLITS},
                "files": [{"path": name, "bytes": len(content), "sha256": digest(content)} for name, content in sorted(files.items())],
                "input_fingerprint_sha256": fingerprint, "provenance": provenance,
                "checks": {"fitting_performed": False, "BUILD_role_training_included": False,
                           "group_split_conflicts_quarantined": sum(item["conflict"] for item in assignment_rows),
                           "human_review_not_replaced_by_literal_quote_check": True},
                "limitations": ["Readiness is a mechanical protocol gate, not a legal-quality or statistical-power result.",
                                "Reviewer assertions are recorded and content-bound; this tool does not authenticate or substitute for qualified legal reviewers.",
                                "Source checks validate hashes, declared pages and literal quotes, not legal entailment, complete amendment coverage or applicability.",
                                "Exact normalized questions and declared related groups are checked; undisclosed paraphrases/related litigation and LLM pretraining overlap are not ruled out.",
                                "Published or previously inspected material is not a fresh independent final benchmark."]}
    if qualifications is not None:
        manifest["checks"]["accepted_version_qualifications_in_statutory_input_context"] = True
        manifest["checks"]["version_qualified_records"] = len(qualifications["by_record"])
        manifest["limitations"].append("Accepted version qualifications are prompt context, not new source evidence, a guarantee of model compliance or a current-law certification.")
    files["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".consumer-sft-", dir=output.parent))
    try:
        for name, content in files.items(): (stage / name).write_bytes(content)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {**manifest, "reused_existing": False}
