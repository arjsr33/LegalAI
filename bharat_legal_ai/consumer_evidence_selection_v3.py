"""Post-V5 v3 evidence-selection prototype fixing deterministic segmentation & continuity gaps.

Preserves consumer_evidence_selection.py (v1) and consumer_evidence_selection_v2.py (v2)
byte-for-byte for historical V4/V5 audit replay.

Targeted deterministic fixes (all verified strictly from original UTF-8 bytes; zero
model-written prose):
1. Abbreviation-safe span merging: prevents mid-sentence splits after Indian legal,
   honorific, military and corporate abbreviations (e.g., Wg., Cdr., Dr., M/s., Co.,
   Ltd., Sec., Art., Para., No., viz., v., vs.).
2. Cross-page mid-sentence continuation: if a selected draft passage is the final span
   of source S_k, ends without terminal sentence punctuation, and the next chronological
   source from the same judgment on pdf_page + 1 begins lowercase, deterministically
   appends that continuation passage from verified UTF-8 bytes.
3. Dangling back-reference closure: if a selected draft passage S_k.j (j >= 2) begins
   or relies on a backward operative/reasoning reference ('in the above terms',
   'in the aforesaid terms', 'that was the course', 'subject to these observations and
   directions', 'as directed above') without S_k.(j-1) selected, deterministically
   includes S_k.(j-1) from verified UTF-8 bytes.

Any future acceptance claim using v3 requires a brand-new frozen V6 evaluation set
(never reusing V2/V3/V4/V5) and independent human legal-expert sign-off.
"""
from __future__ import annotations

import json
import re

from .consumer_comparison import decode_json
from .consumer_evidence_selection import (
    MAX_PASSAGES,
    REVIEW_TOPICS,
    ROUTES,
    Passage,
    SelectionError,
    _OPERATIVE,
    _ORDER_FOLLOWUP,
    _PARAGRAPH,
    _REPORTED,
)
from .consumer_evidence_selection_v2 import (
    HISTORICAL_CONTEXT_SCOPE,
    MAX_CONTEXT_PASSAGES,
    MAX_EXCERPT,
    MAX_REVIEW_TOPICS,
    SYSTEM,
    TOPIC_ORDER,
    SelectionPlanJSON,
    _ORDER_FOLLOWUP_V2,
    _locate_quote_chars,
    _ordered_source_ids,
    _replay_passage,
    _selected_ids,
    _source_map_v2,
    selection_schema_v2,
    serialize_selection_request_v2,
)
from .consumer_grounded_roles import _DELIBERATION, attribute_evidence
from .consumer_structured_evidence import EXCERPT


PROTOCOL = "consumer_evidence_selection_v3"

_ABBREV_TAIL = re.compile(
    r"(?:^|[\s(\[“\"'])(?:"
    r"wg|cdr|col|maj|capt|lt|gen|brig|dr|mr|mrs|ms|smt|shri|hon|ld|"
    r"m/s|co|ltd|pvt|corp|corpn|inc|art|sec|para|paras|cl|no|nos|"
    r"rs|viz|i\.e|e\.g|etc|vs|v|anr|ors|distt|asstt|addl|dept"
    r")\.$",
    re.I,
)
_TERMINAL_PUNCT = re.compile(r'[.?!]["”’\'\)\]]*$')
_ORDER_FOLLOWUP_V3 = re.compile(
    r"^(?:(?:the\s+)?parties\s+(?:shall|are\s+left\s+to|to)\s+bear\s+their\s+own\s+cost(?:s)?\b|"
    r"pending application(?:\(s\)|s)?\b|"
    r"interim order(?:\(s\)|s)?\b)",
    re.I,
)
_BACK_REFERENCE = re.compile(
    r"\b(?:"
    r"in the above terms|"
    r"in the aforesaid terms|"
    r"subject to these observations and directions|"
    r"as directed above|"
    r"that was the course\b"
    r")",
    re.I,
)


def _passages_v3(source_input, sources):
    by_source = {identifier: [] for identifier in sources}
    for span in attribute_evidence(json.dumps(source_input, ensure_ascii=False)):
        by_source[span["source_id"]].append(span)
    passages = {}
    for identifier in _ordered_source_ids(source_input, sources):
        source = sources[identifier]
        groups = []
        reported = False
        for span in by_source[identifier]:
            has_paragraph = bool(_PARAGRAPH.match(span["text"]))
            body = _PARAGRAPH.sub("", span["text"])
            role, speaker = span["role"], span["speaker"]
            prev_tail = source[EXCERPT][groups[-1][0]:groups[-1][1]].rstrip() if groups else ""
            # Never split a sentence across a legal/military/corporate abbreviation or mid-clause break.
            if groups and (_ABBREV_TAIL.search(prev_tail) or not _TERMINAL_PUNCT.search(prev_tail)):
                groups[-1] = (groups[-1][0], span["end"], groups[-1][2], groups[-1][3])
                continue
            is_reported_cue = bool(_REPORTED.search(body)) or role in {"submission", "lower_order"}
            if not is_reported_cue and (has_paragraph or _DELIBERATION.match(body)):
                reported = False
            if is_reported_cue:
                reported = True
            if role not in {"submission", "lower_order", "statute"}:
                if reported:
                    role = "unclassified"
                elif _OPERATIVE.match(body) and "“" not in body and not body.startswith(('"', "‘")):
                    role = "operative"
                elif groups and groups[-1][2] == "operative":
                    mid_sentence = prev_tail.endswith(("...", "…")) or not _TERMINAL_PUNCT.search(prev_tail)
                    if (_ORDER_FOLLOWUP.match(body) or _ORDER_FOLLOWUP_V2.match(body)
                            or _ORDER_FOLLOWUP_V3.match(body) or mid_sentence):
                        role = "operative"
                        speaker = groups[-1][3]
            same_role = groups and groups[-1][2:] == (role, speaker)
            if same_role and (role in {"operative", "statute"} or span["end"] - groups[-1][0] <= 800):
                groups[-1] = (groups[-1][0], span["end"], role, speaker)
            else:
                groups.append((span["start"], span["end"], role, speaker))
        for index, (start, end, role, speaker) in enumerate(groups, start=1):
            if len(source[EXCERPT][start:end].strip()) < 8:
                continue
            key = f"{identifier}.{index}"
            passages[key] = Passage(key, identifier, start, end, role, speaker)
    return passages


def prepare_selection_v3(source_input):
    """Bind a chronologically ordered allowed ID menu to exact original source intervals."""
    sources = _source_map_v2(source_input)
    passages = _passages_v3(source_input, sources)
    inventory = [{
        "id": item.identifier,
        "document": sources[item.source_id]["document"],
        "page": sources[item.source_id]["pdf_page"],
        "role": item.role,
        "speaker": item.speaker,
        "text": sources[item.source_id][EXCERPT][item.start:item.end],
    } for item in passages.values()]
    return sources, passages, inventory


def selection_messages_v3(source_input):
    """Build the exact system and user messages for v3 selection."""
    sources, passages, inventory = prepare_selection_v3(source_input)
    user_payload = json.dumps(
        {"question": source_input["scenario"], "passages": inventory},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_payload},
    ]
    return sources, passages, inventory, messages


def _complete_draft_ids_v3(identifiers, passages, sources, source_input):
    """Deterministically close dangling back-references and cross-page sentence breaks."""
    ordered_src = _ordered_source_ids(source_input, sources)
    by_src = {sid: [] for sid in ordered_src}
    for pid, item in passages.items():
        by_src[item.source_id].append(pid)

    expanded = []
    auto_reasons = {}

    def _add(pid, reason=None):
        if pid not in expanded:
            expanded.append(pid)
            if reason is not None:
                auto_reasons[pid] = reason

    selected_set = set(identifiers)
    for pid in identifiers:
        item = passages[pid]
        src_pids = by_src[item.source_id]
        pos = src_pids.index(pid)
        text = sources[item.source_id][EXCERPT][item.start:item.end].strip()

        # 1. Dangling back-reference antecedent closure (within same source)
        if pos > 0 and _BACK_REFERENCE.search(text):
            prev_pid = src_pids[pos - 1]
            if prev_pid not in selected_set and prev_pid not in expanded:
                _add(prev_pid, "back_reference_antecedent")

        _add(pid)

        # 2. Cross-page mid-sentence continuation (same document, pdf_page + 1, starts lowercase)
        if pos == len(src_pids) - 1 and not _TERMINAL_PUNCT.search(text):
            src_idx = ordered_src.index(item.source_id)
            if src_idx + 1 < len(ordered_src):
                next_sid = ordered_src[src_idx + 1]
                cur_src = sources[item.source_id]
                nxt_src = sources[next_sid]
                if (nxt_src["document"] == cur_src["document"]
                        and nxt_src["pdf_page"] == cur_src["pdf_page"] + 1
                        and by_src[next_sid]):
                    first_next_pid = by_src[next_sid][0]
                    nxt_item = passages[first_next_pid]
                    nxt_text = nxt_src[EXCERPT][nxt_item.start:nxt_item.end].lstrip()
                    if nxt_text and nxt_text[0].islower() and first_next_pid not in selected_set:
                        _add(first_next_pid, "cross_page_continuation")

    return expanded, auto_reasons


def render_selection_v3(raw, source_input):
    """Validate plan strictly and copy all displayed text from verified source bytes."""
    sources, passages, _ = prepare_selection_v3(source_input)
    plan = decode_json(raw)
    if not isinstance(plan, dict):
        raise SelectionError("Selection plan must be a JSON object")
    status = plan.get("status")
    if status not in ROUTES:
        raise SelectionError("Invalid answer route")
    expected_fields = (
        {"status", "passages", "context_passages", "review_topics"}
        if status == "insufficient_evidence"
        else {"status", "passages", "review_topics"}
    )
    if set(plan) != expected_fields:
        raise SelectionError("Unexpected answer-plan fields for route")
    identifiers = plan["passages"]
    topics = plan["review_topics"]
    context_ids = plan.get("context_passages", [])

    if status == "draft":
        if (not _selected_ids(identifiers, passages, min_items=1, max_items=MAX_PASSAGES)
                or not _selected_ids(topics, REVIEW_TOPICS, min_items=0, max_items=MAX_REVIEW_TOPICS)):
            raise SelectionError("Invalid draft passages or review topics")
    elif status == "insufficient_evidence":
        if (identifiers != []
                or not _selected_ids(context_ids, passages, min_items=0, max_items=MAX_CONTEXT_PASSAGES)
                or not _selected_ids(topics, REVIEW_TOPICS, min_items=1, max_items=MAX_REVIEW_TOPICS)):
            raise SelectionError("Invalid insufficient_evidence plan")
    else:
        if identifiers != [] or topics != []:
            raise SelectionError("An outside_collection plan must select no passages or review topics")

    auto_reasons = {}
    effective_ids = identifiers
    if status == "draft":
        effective_ids, auto_reasons = _complete_draft_ids_v3(identifiers, passages, sources, source_input)

    observations, historical_context, anchors = [], [], []
    for identifier in effective_ids:
        entry, anchor = _replay_passage(identifier, passages, sources, kind="observation")
        if identifier in auto_reasons:
            anchor["auto_completed"] = auto_reasons[identifier]
        observations.append(entry)
        anchors.append(anchor)
    for identifier in context_ids:
        entry, anchor = _replay_passage(
            identifier, passages, sources, kind="historical_context", scope=HISTORICAL_CONTEXT_SCOPE,
        )
        historical_context.append(entry)
        anchors.append(anchor)

    gaps = {
        "draft": (
            "These passages address the cited proceeding. Applying them to a different dispute "
            "requires its own facts and records."
        ),
        "insufficient_evidence": (
            "The supplied excerpts and facts do not establish the requested answer or individual relief."
        ),
        "outside_collection": (
            "This collection covers Indian consumer disputes involving housing, goods and insurance."
        ),
    }
    answer = {
        "status": status,
        "observations": observations,
        "not_established": gaps[status],
        "review_topics": [REVIEW_TOPICS[topic] for topic in topics],
    }
    if status == "insufficient_evidence" and historical_context:
        answer["historical_context"] = historical_context
    return {
        "protocol": PROTOCOL,
        "plan": plan,
        "answer": answer,
        "verified_spans": anchors,
        "rendered_text": json.dumps(answer, ensure_ascii=False, indent=2),
    }


def derive_quote_passage_ids_v3(original_row):
    """Deterministically project an approved row's verbatim quotes onto v3 passage IDs."""
    source_input = decode_json(original_row["messages"][1]["content"])
    approved = decode_json(original_row["messages"][-1]["content"])
    sources, passages, _ = prepare_selection_v3(source_input)
    status = approved["status"]
    selected = []
    for observation in approved["observations"]:
        source_id = observation["source_id"]
        quote_start, quote_end = _locate_quote_chars(sources[source_id][EXCERPT], observation["quote"])
        overlapping = [
            key for key, item in passages.items()
            if item.source_id == source_id and item.start < quote_end and quote_start < item.end
        ]
        if not overlapping:
            raise SelectionError("Approved quotation did not overlap any v3 passage")
        for key in overlapping:
            if key not in selected:
                selected.append(key)
    if status == "draft" and not 1 <= len(selected) <= MAX_PASSAGES:
        raise SelectionError("Projected v3 draft passages exceeded bounds")
    if status != "draft" and selected:
        raise SelectionError("Non-draft approved row cannot carry draft passages")
    return {"status": status, "passages": selected}


__all__ = [
    "PROTOCOL",
    "MAX_EXCERPT",
    "MAX_CONTEXT_PASSAGES",
    "MAX_REVIEW_TOPICS",
    "TOPIC_ORDER",
    "SYSTEM",
    "SelectionPlanJSON",
    "selection_schema_v2",
    "serialize_selection_request_v2",
    "prepare_selection_v3",
    "selection_messages_v3",
    "render_selection_v3",
    "derive_quote_passage_ids_v3",
]
