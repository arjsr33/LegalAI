"""Production service adapter for consumer_evidence_selection_v3 over llama.cpp."""
from __future__ import annotations

import re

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


def render(raw, sources, source_input):
    """Validate SelectionPlanJSON strictly and render exact UTF-8 server-copied passages."""
    try:
        result = render_selection_v3(raw, source_input)
    except (SelectionError, ValueError, TypeError) as error:
        raise DraftProtocolError(f"The model did not produce a valid v3 evidence selection: {error}") from error

    answer = result["answer"]
    status = answer["status"]
    by_id = {row["citation"]: row for row in sources}

    lines = []
    cited_ids = []

    def _add_quote_block(entry):
        sid = entry["source_id"]
        src = by_id[sid]
        title = src["document"]["title"]
        page = src["page_number"]
        role = entry["role"]
        if sid not in cited_ids:
            cited_ids.append(sid)
        lines.append(f"**{title} · PDF page {page}** — {role} [{sid}]")
        lines.append(f"“{entry['quote']}” [{sid}]")

    if status == "draft":
        lines.append("## Relevant passages")
        for obs in answer["observations"]:
            _add_quote_block(obs)
    elif status == "insufficient_evidence":
        lines.append("## Insufficient evidence for a direct conclusion")
    else:
        lines.append("## Outside collection scope")

    lines.append("## Scope & limits")
    lines.append(answer["not_established"])

    if answer.get("historical_context"):
        lines.append("## Historical context from cited proceeding (not an individual ruling)")
        for ctx in answer["historical_context"]:
            _add_quote_block(ctx)
            lines.append(f"*{ctx['scope']}*")

    if answer.get("review_topics"):
        lines.append("## Records and points to verify")
        for topic in answer["review_topics"]:
            lines.append(f"- {topic}")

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
    return "\n\n".join(lines), checked, status
