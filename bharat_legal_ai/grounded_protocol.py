"""Constrain draft structure and validate quotations; not a legal truth verifier."""
import json
import re

PROTOCOL = "grounded_json_v4"


class DraftProtocolError(ValueError):
    pass


def response_schema(evidence):
    text = lambda length: {"type": "string", "minLength": 1, "maxLength": length}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["status", "situation", "observations", "not_established", "missing_facts", "next_steps"],
        "properties": {
            "status": {"type": "string", "enum": ["draft", "insufficient_evidence", "outside_collection"]},
            "situation": text(320),
            "observations": {"type": "array", "maxItems": 4, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["source_id", "quote", "source_point", "comparison"],
                "properties": {
                    "source_id": {"type": "string", "enum": [p["citation"] for p in evidence] or ["NO_SOURCE"]},
                    "quote": {"type": "string", "minLength": 8, "maxLength": 200},
                    "source_point": text(280), "comparison": text(280),
                }}},
            "not_established": text(320),
            "missing_facts": {"type": "array", "maxItems": 3, "items": text(160)},
            "next_steps": {"type": "array", "maxItems": 3, "items": text(160)},
        },
    }


def _text(value, maximum, field):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise DraftProtocolError(f"Invalid {field} in the structured draft")
    if re.search(r"\[S\d+", value) or "[OUT_OF_SCOPE]" in value:
        raise DraftProtocolError("Citation markers must be supplied by the application")
    return value.strip()


def render_draft(raw, evidence):
    """Check JSON, source IDs and literal quotations before producing visible prose.

    The model's paraphrases and comparisons still require human/expert review.
    Source names, section numbers and citation links are rendered from metadata.
    """
    try:
        draft = json.loads(raw)
    except (ValueError, TypeError) as error:
        raise DraftProtocolError("The model did not complete a valid structured draft") from error
    expected = {"status", "situation", "observations", "not_established", "missing_facts", "next_steps"}
    if not isinstance(draft, dict) or set(draft) != expected:
        raise DraftProtocolError("The structured draft has unexpected fields")
    if draft["status"] not in ("draft", "insufficient_evidence", "outside_collection"):
        raise DraftProtocolError("Invalid draft status")
    situation = _text(draft["situation"], 320, "situation")
    gap = _text(draft["not_established"], 320, "not_established")
    observations = draft["observations"]
    if not isinstance(observations, list) or len(observations) > 4:
        raise DraftProtocolError("Too many source observations")
    source_map = {p["citation"]: p for p in evidence}
    selected, paragraphs = set(), []
    for observation in observations:
        if not isinstance(observation, dict) or set(observation) != {"source_id", "quote", "source_point", "comparison"}:
            raise DraftProtocolError("Invalid source observation")
        identifier = observation["source_id"]
        if not isinstance(identifier, str) or identifier not in source_map or identifier in selected:
            raise DraftProtocolError("Unknown or repeated source identifier")
        selected.add(identifier)
        source = source_map[identifier]
        quote = _text(observation["quote"], 200, "quote")
        if len(quote) < 8 or " ".join(quote.split()) not in " ".join(source["context_excerpt"].split()):
            raise DraftProtocolError("A proposed quotation does not match its source excerpt")
        point = _text(observation["source_point"], 280, "source_point")
        comparison = _text(observation["comparison"], 280, "comparison")
        title = source["document"]["title"]
        section = f" · Section {source['section_number']}" if source.get("section_number") else ""
        paragraphs.extend([
            f"**{title}{section} · PDF page {source['page_number']}** [{identifier}]",
            f"{point} [{identifier}]",
            f"Comparison with your account: {comparison} [{identifier}]",
            f'Source quotation: “{quote}” [{identifier}]',
        ])
    lists = {}
    for field in ("missing_facts", "next_steps"):
        values = draft[field]
        if not isinstance(values, list) or len(values) > 3:
            raise DraftProtocolError(f"Invalid {field} list")
        lists[field] = [_text(value, 160, field) for value in values]
    if draft["status"] == "outside_collection":
        # Never display arbitrary legal advice smuggled inside an outside-scope result.
        if observations:
            raise DraftProtocolError("An outside-collection result must not assert source comparisons")
        return ("[OUT_OF_SCOPE] This collection covers Indian consumer disputes about housing/builders, "
                "goods/warranties and insurance. It does not supply evidence for this request."), draft
    if draft["status"] == "draft" and not observations:
        raise DraftProtocolError("A substantive draft needs at least one source observation")
    if draft["status"] == "insufficient_evidence":
        # Keep the absence-of-evidence response fixed; ungrounded model advice is withheld.
        return ("The selected excerpts do not establish a supported answer to this scenario. "
                "Review the original sources, clarify the facts and obtain additional relevant material."), draft
    sections = ["## Your scenario", situation, "## What the selected sources say", *paragraphs,
                "## What remains uncertain", gap]
    if lists["missing_facts"]:
        sections.extend(["## Facts to clarify", *[f"• {value}" for value in lists["missing_facts"]]])
    if lists["next_steps"]:
        sections.extend(["## Practical next steps", *[f"• {value}" for value in lists["next_steps"]]])
    return "\n\n".join(sections), draft
