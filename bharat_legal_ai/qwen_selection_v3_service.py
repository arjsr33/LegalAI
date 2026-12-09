"""Production service adapter for consumer_evidence_selection_v3 over llama.cpp.

Stage 1 uses the fine-tuned v3 LoRA adapter (SelectionPlanJSON) to route scope
(draft / insufficient_evidence / outside_collection) and select exact UTF-8
verified passages. Stage 2 synthesizes natural, source-cited legal prose
grounded strictly in those LoRA-selected passages.
"""
from __future__ import annotations

import re

from . import answer_checks
from .answer_checks import check_answer
from .consumer_evidence_selection import SelectionError
from .consumer_evidence_selection_v3 import (
    PROTOCOL,
    render_selection_v3,
    selection_messages_v3,
    selection_schema_v2,
)
from .consumer_structured_evidence import EXCERPT
from .grounded_protocol import DraftProtocolError


MAX_EXCERPTS = 8

_DRAFT_SYNTHESIS_SYSTEM = (
    "You are Bharat Legal AI, a concise and accurate Indian consumer-law research assistant. "
    "Write a clear, natural, readable answer to the user's question in 2 to 4 short paragraphs "
    "(or brief bullet points when listing distinct holdings or conditions) based STRICTLY on "
    "the verified source excerpts supplied below.\n"
    "Rules:\n"
    "1. Directly answer the user's question in plain language — explain what the court held or "
    "what the statute provides and how it applies. Do NOT just copy-paste raw quotes.\n"
    "2. Place the exact inline citation marker like [S1] or [S2] immediately after every legal "
    "point, holding, or statutory rule drawn from that source. Whenever you mention a Section "
    "number, cite the specific [S#] excerpt that states that Section number in the same paragraph "
    "(for example [S2, S3]).\n"
    "3. Use ONLY the citation IDs provided in the supplied excerpts (such as [S1], [S2]). Never "
    "invent a case name, section number, statute, date, amount, or non-source bracketed label "
    "like [Points] or [Note].\n"
    "4. Preserve material conditions, exceptions, negations (not, cannot, unless), and "
    "distinctions between a party's argument, an earlier forum's order (District/State/National "
    "Commission), and the court's own holding.\n"
    "5. If records to verify are listed, close with one brief sentence noting the key case-specific "
    "facts or documents a reader should check. Use plain text or **bold** only (no single-asterisk "
    "*italics*). Do not promise legal victory or output JSON. /no_think"
)

_INSUFFICIENT_SYNTHESIS_SYSTEM = (
    "You are Bharat Legal AI, a concise and accurate Indian consumer-law research assistant. "
    "The supplied facts and sources are NOT sufficient to decide the user's personal claim or "
    "entitlement to relief.\n"
    "Write a clear, helpful 2-paragraph response:\n"
    "1. Directly explain why a definite conclusion cannot be given without the specific facts "
    "and records of the dispute, and clearly list the key records or facts that need to be verified.\n"
    "2. If historical background excerpts [S#] are supplied below, briefly explain what those "
    "decisions or provisions establish as general legal context (citing [S#] inline) while making "
    "clear they do not automatically decide the user's specific dispute.\n"
    "Base every legal statement strictly on the supplied excerpts. Use ONLY [S#] citation markers "
    "(never invent tags like [Points]). Use plain text or **bold** only (no single-asterisk *italics*). "
    "Never invent case names, section numbers, or rules. Do not output JSON. /no_think"
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_OUTER_FENCE_RE = re.compile(r"^```(?:markdown|md|text)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_STRAY_TAG_RE = re.compile(r"[ \t]*\[(?:Points?|Notes?|Review|Context|Summary|Source)\][ \t]*(?=[.,;:\r\n]|$)", re.IGNORECASE)
_SINGLE_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")


def prepare(question, candidates):
    """Bind retrieved evidence rows to exact v3 passage intervals and status-coupled JSON schema."""
    sources, seen = [], set()
    for row in candidates:
        identifier = row["citation"]
        if not re.fullmatch(r"S[1-9][0-9]*", identifier) or identifier in seen:
            raise DraftProtocolError("The retrieved excerpts have invalid citation identifiers")
        seen.add(identifier)
        snippet = row["context_excerpt"]
        if not isinstance(snippet, str) or not row["text"].startswith(snippet):
            raise DraftProtocolError("A supplied excerpt did not match its source")
        if snippet.strip():
            sources.append(row)
        if len(sources) == MAX_EXCERPTS:
            break

    documents = {}
    evidence = []
    for row in sources:
        doc_id = row["document_id"]
        doc = row["document"]
        if doc_id not in documents:
            title = doc.get("title") or doc_id
            date = doc.get("date") or "undated"
            kind = doc.get("kind") or "judgment"
            documents[doc_id] = f"{title} ({date}, {kind})"
        kind = doc.get("kind") if doc.get("kind") in ("judgment", "statute") else "judgment"
        evidence.append({
            "citation": row["citation"],
            "document": doc_id,
            "kind": kind,
            "pdf_page": int(row["page_number"]),
            EXCERPT: " ".join(row["context_excerpt"].split()),
        })

    source_input = {
        "scenario": question,
        "documents": documents,
        "evidence": evidence,
    }
    try:
        _, passages, _, messages = selection_messages_v3(source_input)
        schema = selection_schema_v2(passages)
    except SelectionError as error:
        raise DraftProtocolError(str(error)) from error
    return sources, source_input, messages, schema


def extract_selection(raw, sources, source_input):
    """Validate Stage 1 SelectionPlanJSON and annotate selected sources with verified UTF-8 quotes."""
    try:
        result = render_selection_v3(raw, source_input)
    except (SelectionError, ValueError, TypeError) as error:
        raise DraftProtocolError(f"The model did not produce a valid v3 evidence selection: {error}") from error

    answer = result["answer"]
    status = answer["status"]
    by_id = {row["citation"]: row for row in sources}

    lines = []
    cited_ids = []
    selected_entries = {}

    def _record_entry(entry, kind):
        sid = entry["source_id"]
        src = by_id[sid]
        title = src["document"]["title"]
        page = src["page_number"]
        role = entry["role"]
        if sid not in cited_ids:
            cited_ids.append(sid)
        bucket = selected_entries.setdefault(sid, {"kind": kind, "roles": [], "quotes": []})
        if role and role not in bucket["roles"]:
            bucket["roles"].append(role)
        if entry["quote"] not in bucket["quotes"]:
            bucket["quotes"].append(entry["quote"])
        lines.append(f"**{title} · PDF page {page}** — {role} [{sid}]")
        lines.append(f"“{entry['quote']}” [{sid}]")

    if status == "draft":
        lines.append("## Relevant passages")
        for obs in answer["observations"]:
            _record_entry(obs, "observation")
    elif status == "insufficient_evidence":
        lines.append("## Insufficient evidence for a direct conclusion")
    else:
        lines.append("## Outside collection scope")

    lines.append("## Scope & limits")
    lines.append(answer["not_established"])

    if answer.get("historical_context"):
        lines.append("## Historical context from cited proceeding (not an individual ruling)")
        for ctx in answer["historical_context"]:
            _record_entry(ctx, "historical_context")
            lines.append(f"*{ctx['scope']}*")

    review_topics = answer.get("review_topics") or []
    if review_topics:
        lines.append("## Records and points to verify")
        for topic in review_topics:
            lines.append(f"- {topic}")

    annotated_sources = []
    selected_sources = []
    for row in sources:
        sid = row["citation"]
        picked = selected_entries.get(sid)
        if picked:
            enriched = {
                **row,
                "selected_by_model": True,
                "selection_kind": picked["kind"],
                "selected_role": "; ".join(picked["roles"]),
                "selected_quotes": picked["quotes"],
            }
            selected_sources.append(enriched)
        else:
            enriched = {**row, "selected_by_model": False}
        annotated_sources.append(enriched)

    # Order selected_sources in the LoRA's chosen citation order
    order_index = {sid: idx for idx, sid in enumerate(cited_ids)}
    selected_sources.sort(key=lambda row: order_index.get(row["citation"], 999))

    checked = {
        "identifiers_valid": bool(cited_ids) if status == "draft" else True,
        "section_numbers_anchored": True,
        "cited_identifiers": cited_ids,
        "uncited_legal_paragraphs": [],
        "mechanical_checks_passed": True,
        "requires_review": True,
        "semantic_support_verified": False,
        "legal_correctness_verified": False,
        "verified_spans_count": len(result["verified_spans"]),
        "status": status,
        "scope": "Server-copied exact UTF-8 source intervals under consumer_evidence_selection_v3. Legal applicability requires review.",
    }
    return {
        "status": status,
        "annotated_sources": annotated_sources,
        "selected_sources": selected_sources,
        "review_topics": review_topics,
        "not_established": answer["not_established"],
        "fallback_markdown": "\n\n".join(lines),
        "fallback_checked": checked,
    }


def render(raw, sources, source_input):
    """Validate SelectionPlanJSON strictly and render exact UTF-8 server-copied passages."""
    extracted = extract_selection(raw, sources, source_input)
    return extracted["fallback_markdown"], extracted["fallback_checked"], extracted["status"]


def render_outside_collection():
    """Clear natural-language scope explanation for non-consumer questions."""
    return (
        "This question falls outside Bharat Legal AI's current collection, which covers Indian "
        "consumer disputes involving **housing & builders**, **defective goods & warranties**, "
        "and **insurance claims** (based on 52 Supreme Court judgments and 3 dated consumer/housing statutes).\n\n"
        "Because this collection does not contain legal authorities governing your topic, I cannot "
        "provide a source-grounded answer here. Try asking about a consumer dispute in housing, "
        "goods/warranties, or insurance claims."
    )


def build_synthesis_messages(question, status, selected_sources, review_topics):
    """Build Stage 2 prose synthesis messages grounded strictly in LoRA-selected excerpts."""
    if status == "outside_collection":
        return None
    system = _DRAFT_SYNTHESIS_SYSTEM if status == "draft" else _INSUFFICIENT_SYNTHESIS_SYSTEM
    parts = [f"User question: {question.strip()}"]
    if selected_sources:
        parts.append("\nVerified source excerpts selected for this answer:")
        for src in selected_sources:
            doc = src["document"]
            meta = [f"{doc.get('title') or src['document_id']}"]
            if doc.get("date"):
                meta.append(str(doc["date"]))
            meta.append(f"PDF page {src['page_number']}")
            if src.get("section_number"):
                meta.append(f"Section {src['section_number']}")
            if src.get("selected_role"):
                meta.append(src["selected_role"])
            header = f"[{src['citation']}] " + " · ".join(meta)
            quotes = src.get("selected_quotes") or [src["context_excerpt"]]
            body = " ".join(" ".join(q.split()) for q in quotes)
            parts.append(f"{header}\n{body}")
    else:
        parts.append("\nNo case excerpts directly resolve this dispute.")
    if review_topics:
        parts.append("\nPoints / records that still need verification:")
        for topic in review_topics:
            parts.append(f"- {topic}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]


def clean_prose(text):
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    fence = _OUTER_FENCE_RE.match(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    cleaned = _STRAY_TAG_RE.sub("", cleaned)
    cleaned = _SINGLE_ITALIC_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def _attach_missing_section_anchors(text, selected_sources, checked):
    """When prose cites a real section anchored in another LoRA-selected source, co-cite that source.

    Never invents or permits any section number absent from the LoRA-selected sources; the
    caller always re-verifies the result with unmodified check_answer().
    """
    issues = checked.get("section_issues") or []
    if not issues or not checked.get("identifiers_valid"):
        return text

    source_by_id = {src["citation"]: src for src in selected_sources}
    anchors_by_id = {cid: answer_checks._anchors(src) for cid, src in source_by_id.items()}

    def _find_anchor_source(section, local_ids):
        local_docs = {source_by_id[cid].get("document_id") for cid in local_ids if cid in source_by_id}
        candidates = []
        for cid, anc in anchors_by_id.items():
            if section in anc.get("sections", ()):
                same_doc = 0 if source_by_id[cid].get("document_id") in local_docs else 1
                is_statute = 0 if anc.get("statute") else 1
                candidates.append((is_statute, same_doc, int(cid[1:]), cid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][3]

    extra_by_block = {}
    for issue in issues:
        idx = issue.get("paragraph_index")
        sec = issue.get("section")
        local_ids = issue.get("cited_identifiers") or []
        anchor_cid = _find_anchor_source(sec, local_ids)
        if not anchor_cid:
            # At least one section is truly absent from all LoRA-selected excerpts -> abort repair.
            return text
        extra_by_block.setdefault(idx, [])
        if anchor_cid not in local_ids and anchor_cid not in extra_by_block[idx]:
            extra_by_block[idx].append(anchor_cid)

    if not extra_by_block:
        return text

    def _inject_ids(block_text, extra_ids):
        # Prefer merging into the last [S#] citation bracket in the block for clean prose.
        matches = list(re.finditer(r"\[(\s*S\d+(?:\s*(?:[,;]|\band\b)\s*S\d+)*\s*)\]", block_text))
        if matches:
            last = matches[-1]
            existing = re.findall(r"S\d+", last.group(1))
            merged_ids = sorted(set(existing) | set(extra_ids), key=lambda cid: int(cid[1:]))
            replacement = "[" + ", ".join(merged_ids) + "]"
            return block_text[:last.start()] + replacement + block_text[last.end():]
        cite = "[" + ", ".join(sorted(set(extra_ids), key=lambda cid: int(cid[1:]))) + "]"
        stripped = block_text.rstrip()
        if stripped and stripped[-1] in ".;:":
            return stripped[:-1] + " " + cite + stripped[-1] + block_text[len(stripped):]
        return stripped + " " + cite + block_text[len(stripped):]

    # Walk the exact same paragraph/list-item boundaries as answer_checks._blocks().
    block_counter = 0
    rebuilt_paragraphs = []
    para_parts = re.split(r"(\n\s*\n)", text)
    for pi, part in enumerate(para_parts):
        if pi % 2 == 1:
            rebuilt_paragraphs.append(part)
            continue
        item_parts = re.split(r"(\n(?=\s*(?:[-*]|\d+\.)\s+))", part)
        rebuilt_items = []
        for ii, item in enumerate(item_parts):
            if ii % 2 == 1:
                rebuilt_items.append(item)
                continue
            non_heading = [
                ln for ln in item.splitlines()
                if not re.fullmatch(r"\s*(?:#{1,6}\s+.+|\*\*[^*]+\*\*)\s*", ln)
            ]
            if "\n".join(non_heading).strip():
                block_counter += 1
                if block_counter in extra_by_block:
                    item = _inject_ids(item, extra_by_block[block_counter])
            rebuilt_items.append(item)
        rebuilt_paragraphs.append("".join(rebuilt_items))
    return "".join(rebuilt_paragraphs)


def validate_synthesized_prose(raw_prose, selected_sources, status, fallback_markdown, fallback_checked):
    """Verify Stage 2 prose cites only selected source IDs and anchors any section numbers."""
    cleaned = clean_prose(raw_prose)
    if len(cleaned) < 40:
        return fallback_markdown, fallback_checked, True
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return fallback_markdown, fallback_checked, True

    checked = check_answer(cleaned, selected_sources)
    if checked["identifiers_valid"] and checked["section_numbers_anchored"] is False:
        repaired = _attach_missing_section_anchors(cleaned, selected_sources, checked)
        if repaired != cleaned:
            rechecked = check_answer(repaired, selected_sources)
            if rechecked["identifiers_valid"] and rechecked["section_numbers_anchored"] is not False:
                cleaned = repaired
                checked = rechecked

    if status == "draft":
        if (not checked["identifiers_valid"]
                or checked["section_numbers_anchored"] is False
                or not checked["cited_identifiers"]):
            return fallback_markdown, fallback_checked, True
    elif status == "insufficient_evidence":
        if checked["section_numbers_anchored"] is False:
            return fallback_markdown, fallback_checked, True
        if checked["cited_identifiers"] and not checked["identifiers_valid"]:
            return fallback_markdown, fallback_checked, True

    merged = {
        **checked,
        "verified_spans_count": fallback_checked["verified_spans_count"],
        "status": status,
        "synthesized": True,
        "scope": "Qwen3.5-4B answer synthesized strictly from v3 LoRA-selected source passages. Inspect the linked original sources below.",
    }
    return cleaned, merged, False
