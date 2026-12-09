"""Prepare exact evidence spans and lexical locators for structured answers."""

import re

from .consumer_comparison import ComparisonError, decode_json


EXCERPT = "source_excerpt_whitespace_reflowed"
SPAN_CHARS = 184
SOURCE_ID = re.compile(r"S[1-9][0-9]*\Z")
CLAUSE_BREAK = re.compile(r"(?:[.;?!](?=\s)|(?=\s+\([a-z]\)\s))")
OPEN_SUBMISSION = re.compile(
    r"(?im)(?:\A|[.;]\s+)(?:\d+\.\s*)?(?:the\s+)?"
    r"(?:appellants?|respondents?|petitioners?|claimants?|complainants?|"
    r"(?:learned\s+)?(?:senior\s+)?(?:counsel|advocate))\b"
    r"[^.!?;]{0,112}\b(?:submitted|contended|argued|urged|pleaded)\b"
    r"(?:\s+before\s+(?:us|the\s+court))?\s+(?:inter\s+alia\s+)?"
    r"that\s*[,–—:-]?\s*\Z"
)
NEW_PARAGRAPH_OR_SPEAKER = re.compile(
    r"(?i)\A\s*(?:\d+\.\s|we\s|in\s+(?:our\s+view|light\s+of)|"
    r"having\s+(?:heard|considered)|(?:the\s+)?(?:learned\s+)?"
    r"(?:counsel|advocate)\b)"
)
UNSOURCED_LABEL = re.compile(r"\[S\d+|\[OUT_OF_SCOPE\]")

# These are navigation cues to exact words. They have no opinion-labeling role.
CUE_PATTERNS = {
    "party_position": re.compile(
        r"\b(?:submitted|contended|argued|pleaded|acknowledge\w*|"
        r"deni(?:ed|al|es)|deny|admission|prayer|sought|claimed)\b", re.I
    ),
    "court_voice": re.compile(
        r"\b(?:in our (?:view|opinion)|we (?:are of the opinion|"
        r"conclude|find|hold|direct|therefore direct)|"
        r"cannot be accepted|in light of the aforesaid)\b", re.I
    ),
    "disposition_or_direction": re.compile(
        r"\b(?:dismiss(?:ed|al)?|affirmed|allowed|disposed of|"
        r"modified|set aside|remand(?:ed)?|direct(?:ed|ion)?|"
        r"order(?:ed)?|entitled to|shall(?:\s+\w+){0,3}\s+(?:pay|refund|inspect))\b",
        re.I,
    ),
    "repair_and_inspection": re.compile(
        r"\b(?:repair\w*|inspect\w*|garage|mechanic|overhaul|paint)\b", re.I
    ),
    "refund_and_interest": re.compile(
        r"\b(?:refund\w*|interest|accrual|install?ments?|stay\s+of\s+cancellation)\b", re.I
    ),
    "compensation_and_costs": re.compile(
        r"\b(?:compensation|costs|mental agony|torture|litigation expenses)\b", re.I
    ),
    "amount_or_rate": re.compile(
        r"(?:\bRs\.?\s*\d|₹\s*\d|\bINR\s*\d|"
        r"\d(?:[.,]\d+)?\s*(?:%|per\s+cent\b))", re.I
    ),
    "liability_or_payee": re.compile(
        r"\b(?:joint(?:ly)?\s+and\s+several(?:ly)?|liability|"
        r"pay(?:ment)?\s+(?:by|to)|paid\s+by|reimburse\w*)\b", re.I
    ),
    "deadline_or_trigger": re.compile(
        r"\b(?:within|forthwith|receipt|notice|prior to|before taking|from today|"
        r"thereafter|till|until|month[s]?|week[s]?|p\.\s*a\.)\b|"
        r"\b\d{1,2}[-./]\d{1,2}[-./]\d{4}\b", re.I
    ),
    "condition_or_exception": re.compile(
        r"\b(?:unless|except(?:ion)?|notwithstanding|in the event|"
        r"before taking|if (?:necessary|applicable|in law)|stay(?:ed| order| of)?)\b", re.I
    ),
}


def _span_ranges(excerpt):
    start = 0
    while start < len(excerpt):
        limit = min(start + SPAN_CHARS, len(excerpt))
        end = limit
        if limit < len(excerpt):
            clause_ends = [
                match.end()
                for match in CLAUSE_BREAK.finditer(excerpt, start + SPAN_CHARS // 2, limit)
            ]
            if clause_ends:
                end = clause_ends[-1]
            else:
                word_end = excerpt.rfind(" ", start + SPAN_CHARS // 2, limit + 1)
                if word_end != -1:
                    end = word_end
        yield start, end
        start = end


def _ids_touching(ranges, matches):
    # A lexical cue may cross a segment boundary. Keep both exact pieces.
    locations = [match.span() for match in matches]
    return [
        span_id for span_id, start, end in ranges
        if any(start < match_end and match_start < end for match_start, match_end in locations)
    ]


def _evidence_entry(source):
    source_id = source["citation"]
    excerpt = source[EXCERPT]
    ranges = [
        (f"{source_id}.{index}", start, end)
        for index, (start, end) in enumerate(_span_ranges(excerpt), 1)
    ]
    spans = [[span_id, excerpt[start:end]] for span_id, start, end in ranges]
    anchors = {
        span_id: quote for span_id, text in spans if 8 <= len(quote := text.strip()) <= 200
        and not UNSOURCED_LABEL.search(quote)
    }
    cues = {}
    for name, pattern in CUE_PATTERNS.items():
        related_ids = _ids_touching(ranges, pattern.finditer(excerpt))
        if related_ids:
            cues[name] = related_ids
    heading = OPEN_SUBMISSION.search(excerpt)
    if heading:
        cues["party_submission_heading"] = _ids_touching(ranges, [heading])
    return {
        "source_id": source_id,
        "document": source["document"],
        "pdf_page": source["pdf_page"],
        "section_number": source["section_number"],
        "spans": spans,
        "cues": cues,
    }, anchors


def build_evidence(original_user_content):
    """Preserve exact evidence and index eligible quotations by source and span.

    A prior submission heading is linked only from an adjacent page in the
    same judgment when the later excerpt opens with no explicit new speaker
    or numbered paragraph. The link gives context, without classifying all
    later statements as submissions.
    """
    original = decode_json(original_user_content)
    sources = original["evidence"]
    source_ids = [source["citation"] for source in sources]
    if (len(set(source_ids)) != len(source_ids)
            or any(not SOURCE_ID.fullmatch(source_id) for source_id in source_ids)):
        raise ComparisonError("Expected unique source IDs before creating evidence spans")
    doc_order = {document: index for index, document in enumerate(original["documents"])}
    ordered_sources = sorted(
        sources, key=lambda source: (doc_order[source["document"]], source["pdf_page"])
    )
    model_evidence = []
    catalog = {}
    for source in ordered_sources:
        entry, anchors = _evidence_entry(source)
        if model_evidence:
            previous = model_evidence[-1]
            heading_ids = previous["cues"].get("party_submission_heading")
            if (source["kind"] == "judgment" and heading_ids
                    and previous["document"] == entry["document"]
                    and previous["pdf_page"] + 1 == entry["pdf_page"]
                    and not NEW_PARAGRAPH_OR_SPEAKER.match(source[EXCERPT])):
                entry["prior_submission_heading"] = {
                    "source_id": previous["source_id"],
                    "span_ids": heading_ids,
                }
        model_evidence.append(entry)
        catalog[entry["source_id"]] = anchors
    return {
        "scenario": original["scenario"],
        "documents": original["documents"],
        "evidence": model_evidence,
    }, catalog
