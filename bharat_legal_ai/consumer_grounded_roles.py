"""Attribute literal evidence excerpts to speakers and procedural stages."""

import re

from .consumer_comparison import ComparisonError, decode_json
from .consumer_structured_evidence import EXCERPT, SOURCE_ID


_SENTENCE_END = re.compile(r"[.!?](?:[”’\x22\x27)]*)\s+(?=\S)")
_ABBREVIATION = re.compile(
    r"(?i)(?:\b(?:rs|no|nos|ltd|co|pvt|dr|mr|mrs|ms|sr|jr|para|art|"
    r"sec|fig|viz|vs|st|approx)\.|\b(?:[a-z]\.){2,}|\b[a-z]\.)$"
)
_PARAGRAPH = re.compile(r"^\d+\.\s*")
_PARTY = (
    r"(?:appellants?|respondents?|petitioners?|claimants?|complainants?|"
    r"defendants?|opposite parties|opposite party)"
)
_SPEECH_VERB = (
    r"(?:submits?|submitted|contends?|contended|argues?|argued|urges?|urged|"
    r"pleads?|pleaded|asserts?|asserted|maintains?|maintained|states?|stated)"
)
_PARTY_REFERENCE = (
    rf"(?:the\s+)?{_PARTY}(?:\s+(?:no\.?\s*)?\d+)?"
    rf"(?:\s*[–—-]\s*[a-z]+(?:\s+[a-z]+)?(?=\s+(?:inter\s+alia\s+)?{_SPEECH_VERB}\b))?"
)
_SUBMISSION = re.compile(
    rf"(?i)^(?P<speaker>{_PARTY_REFERENCE}|"
    r"(?:the\s+)?(?:learned\s+)?(?:senior\s+)?(?:counsel|advocate)"
    rf"(?:\s+(?:appearing\s+)?(?:on behalf of|for)\s+{_PARTY_REFERENCE})?)"
    r"\s+(?:(?:had|has|have)\s+)?(?:inter\s+alia\s+)?"
    rf"{_SPEECH_VERB}\b"
)
_OPEN_HEADING = re.compile(
    r"(?i)^\s*(?:before\s+(?:us|this court|the court)\s*)?"
    r"(?:that\s*)?[:–—-]?\s*$"
)
_DIRECT_COURT = re.compile(
    r"(?i)\b(?:in our (?:view|opinion|considered view)|"
    r"we (?:are of the (?:view|opinion)|see no|"
    r"(?:therefore |accordingly )?(?:find|hold|conclude|direct|agree|dismiss|allow|reject))|"
    r"we have (?:no hesitation|considered|heard)|"
    r"this court(?:[’']s opinion| is of the opinion| finds| holds| concludes)|"
    r"for (?:these|the foregoing) reasons|"
    r"it is of no consequence|"
    r"(?:the |the civil )appeals? (?:is|are|stands?|deserves to be) (?:hereby |accordingly )?"
    r"(?:allowed|dismissed|disposed of)|"
    r"(?:the )?complaint is (?:hereby |ordered to be )?dismissed|"
    r"(?:the )?(?:impugned |final )?(?:order|judgment)"
    r"(?: of the (?:commission|forum|court))? (?:stands|is) (?:hereby )?"
    r"(?:affirmed|modified|set aside))\b"
)
_DELIBERATION = re.compile(
    r"(?i)^(?:having (?:heard|considered)|"
    r"in light of (?:the |our )?(?:aforesaid|above) (?:discussion|reasons)|"
    r"we have (?:heard|considered) (?:the )?(?:parties|submissions|arguments))\b"
)
_LOWER_ORDER = re.compile(
    r"(?i)^(?P<speaker>(?:the\s+)?(?:district (?:consumer (?:disputes redressal )?)?"
    r"(?:forum|commission)|state commission|national commission|lower court|"
    r"trial court|ncdrc|court below|forum below))"
    r"\s+(?:had\s+)?(?:allowed|dismissed|awarded|ruled|held|directed|"
    r"rejected|set aside|found|ordered|granted)\b"
)


def _sentences(excerpt):
    """Yield source-relative intervals without revising source punctuation."""
    start = 0
    for match in _SENTENCE_END.finditer(excerpt):
        end = match.start() + len(match[0].rstrip())
        text = excerpt[start:end].lstrip()
        if _PARAGRAPH.fullmatch(text) or _ABBREVIATION.search(text):
            continue
        yield start + len(excerpt[start:end]) - len(text), end
        start = match.end()
    tail = excerpt[start:].strip()
    if tail:
        yield start + len(excerpt[start:]) - len(excerpt[start:].lstrip()), start + len(excerpt[start:].rstrip())


def _locator(source, start, end):
    return {
        "source_id": source["citation"],
        "start": start,
        "end": end,
        "text": source[EXCERPT][start:end],
    }


def _attribute_source(source, adjacent_heading):
    active = adjacent_heading
    heading_for_next = None
    for start, end in _sentences(source[EXCERPT]):
        literal = _locator(source, start, end)
        text = literal["text"]
        paragraph = _PARAGRAPH.match(text)
        offset = paragraph.end() if paragraph else 0
        body = text[offset:]
        heading_for_next = None
        deliberation = _DELIBERATION.match(body)
        if paragraph or deliberation:
            active = None

        role, speaker, basis = "unclassified", None, None
        position = _SUBMISSION.match(body)
        lower = _LOWER_ORDER.match(body)
        court = _DIRECT_COURT.search(body)
        if source["kind"] == "statute":
            role, basis = "statute", literal
        elif position:
            active = None
            speaker = position["speaker"]
            role = "submission"
            basis = _locator(source, start, start + offset + position.end())
            if _OPEN_HEADING.fullmatch(body[position.end():]) and body[position.end():].strip():
                basis = literal
                active = heading_for_next = (speaker, basis)
        elif active and any(char.isalpha() for char in body):
            speaker, basis = active
            role = "submission"
        elif lower:
            role, speaker = "lower_order", lower["speaker"]
            basis = _locator(source, start + offset, start + offset + lower.end())
        elif court or (paragraph and deliberation):
            role = "court"
            cue = court or deliberation
            basis = _locator(source, start + offset + cue.start(), start + offset + cue.end())

        yield {
            **literal,
            "document": source["document"],
            "pdf_page": source["pdf_page"],
            "role": role,
            "speaker": speaker,
            "basis": basis,
        }, heading_for_next


def attribute_evidence(original_user_content):
    """Link explicit speakers to evidence and leave unsupported roles unassigned.

    Submission headings transfer only across adjacent supplied pages of the
    same document. A numbered paragraph or explicit return to deliberation
    resets the provisional speaker context.
    """
    original = decode_json(original_user_content)
    sources = original["evidence"]
    identifiers = [source["citation"] for source in sources]
    if len(set(identifiers)) != len(identifiers) or any(
        not isinstance(name, str) or not SOURCE_ID.fullmatch(name) for name in identifiers
    ):
        raise ComparisonError("Expected unique citation identifiers for evidence attribution")

    document_order = {name: index for index, name in enumerate(original["documents"])}
    ordered = sorted(sources, key=lambda source: (document_order[source["document"]], source["pdf_page"]))
    previous, heading = None, None
    segments = []
    for source in ordered:
        adjacent = heading if (previous is not None and source["document"] == previous["document"]
                               and source["pdf_page"] == previous["pdf_page"] + 1) else None
        heading = None
        for segment, heading in _attribute_source(source, adjacent):
            segments.append(segment)
        previous = source
    return segments


def reported_position(segments, source_id, start, end):
    """Whether a literal interval overlaps a reported party submission."""
    return any(
        segment["source_id"] == source_id and segment["role"] == "submission"
        and start < segment["end"] and segment["start"] < end
        for segment in segments
    )
