"""Conservative citation/numbering checks; never semantic or legal verification."""
import re

_BRACKET = re.compile(r"\[([^\]\n]*)\]")
_TOKEN = re.compile(r"S\d+")
_CITATION = re.compile(r"\s*S\d+(?:\s*(?:[,;]|\band\b)\s*S\d+)*\s*")
_LABEL = r"\d{1,4}[A-Za-z]?(?:\s*\(\s*[A-Za-z0-9]+\s*\))*"
_SECTIONS = re.compile(rf"\bsections?\s+({_LABEL}(?:\s*(?:,|\band\b|&)\s*{_LABEL})*)", re.I)
_NUMBER = re.compile(_LABEL)
_LEGAL = re.compile(r"\b(?:sections?|statut(?:e|ory)|acts?|commissions?|courts?|held|ruled|judgments?|appeals?|entitled|liab(?:le|ility)|barred|limitation|requires?|rights?|remed(?:y|ies)|damages|complaints?|must)\b", re.I)
_SCOPE = ("Checks citation syntax/existence, section identifiers anchored in locally cited excerpts, "
          "and heuristic paragraph citation coverage only. Does not verify claim support, semantic "
          "entailment, correct legal interpretation, applicability, completeness or legal correctness.")


def _canonical(value):
    return re.sub(r"\s+", "", str(value)).lower()


def _references(text):
    result = []
    for match in _SECTIONS.finditer(text):
        for number in _NUMBER.finditer(match[1]):
            result.append(_canonical(number[0]))
    return result


def _base(number):
    return number.split("(", 1)[0]


def _citations(text):
    ids, malformed = set(), []
    for match in _BRACKET.finditer(text):
        if not re.search(r"s\d", match[1], re.I):
            continue
        ids.update(_TOKEN.findall(match[1]))
        if not _CITATION.fullmatch(match[1]):
            malformed.append(match[0])
    for line in text.splitlines():
        if re.search(r"\[S\d+[^\]\n]*$", line):
            malformed.append(line[line.rfind("["):])
    return ids, malformed


def _blocks(text):
    # Blank lines and separate list items are independent citation-coverage units.
    blocks = []
    for paragraph in re.split(r"\n\s*\n", text):
        for block in re.split(r"\n(?=\s*(?:[-*]|\d+\.)\s+)", paragraph):
            lines = [line for line in block.splitlines()
                     if not re.fullmatch(r"\s*(?:#{1,6}\s+.+|\*\*[^*]+\*\*)\s*", line)]
            if "\n".join(lines).strip():
                blocks.append("\n".join(lines).strip())
    return blocks


def _anchors(source):
    # Never use unseen full text when the model received a shorter excerpt.
    text = source.get("context_excerpt", source.get("source_excerpt_whitespace_reflowed", source.get("text", ""))) or ""
    kind = source.get("document", {}).get("kind", source.get("kind"))
    statute = kind == "statute" or source.get("region") == "statute"
    declared = source.get("section_number")
    governing = _canonical(declared) if declared is not None else None
    if governing and not re.fullmatch(_LABEL, governing):
        return {"statute": statute, "sections": [], "metadata_invalid": True}
    if statute and not governing:
        heading = re.match(r"\s*(\d{1,4}[A-Za-z]?)\.\s+\S", text)
        governing = _canonical(heading[1]) if heading else None
    if statute and governing:
        # A following heading/cross-reference cannot legitimise a different rule.
        for next_heading in re.finditer(r"\n\s*(\d{1,4}[A-Za-z]?)\.\s+\S", text):
            if _canonical(next_heading[1]) != _base(governing):
                text = text[:next_heading.start()]
                break
        numbers = {governing, _base(governing)}
        for subsection in re.findall(r"(?:^|\n|[—–])\s*\(\s*([A-Za-z0-9]+)\s*\)", text):
            numbers.add(_base(governing) + "(" + subsection.lower() + ")")
    else:
        numbers = set(_references(text))
        numbers.update(_base(number) for number in list(numbers))
    return {"statute": statute, "sections": sorted(numbers), "governing_section": governing}


def check_answer(text, evidence):
    """Return JSON-safe mechanical findings without changing the draft or evidence.

    ``evidence`` accepts the existing citation/context_excerpt/document passages.
    Section numbers must be present in the cited block's own sources. A statute's
    explicit governing section takes priority over incidental cross-references.
    Mixed case/statute blocks use the direct statute anchors conservatively;
    split independently cited discussions when that association is ambiguous.
    Uncited legal-paragraph detection is a keyword heuristic, not completeness.
    """
    sources, evidence_issues = {}, []
    for source in evidence:
        identifier = source.get("citation")
        if not isinstance(identifier, str) or not re.fullmatch(r"S\d+", identifier):
            evidence_issues.append("Evidence contains an invalid citation identifier")
        elif identifier in sources:
            evidence_issues.append("Duplicate evidence identifier: " + identifier)
        else:
            sources[identifier] = source
    present, malformed = _citations(text)
    order = lambda identifier: (int(identifier[1:]), identifier)
    invalid = sorted(present - sources.keys(), key=order)
    anchors = {identifier: _anchors(source) for identifier, source in sources.items()}
    for identifier, value in anchors.items():
        if value.get("metadata_invalid"):
            evidence_issues.append("Invalid section metadata: " + identifier)
    section_issues, uncited = [], []
    for index, block in enumerate(_blocks(text), 1):
        cited, _ = _citations(block)
        local = sorted(cited & sources.keys(), key=order)
        if _LEGAL.search(block) and not local:
            uncited.append({"paragraph_index": index, "text_excerpt": block[:300]})
        numbers = list(dict.fromkeys(_references(block)))
        direct = [identifier for identifier in local if anchors[identifier]["statute"]]
        relevant = direct or local
        allowed = set(number for identifier in relevant for number in anchors[identifier]["sections"])
        for number in numbers:
            if number not in allowed:
                section_issues.append({"paragraph_index": index, "section": number,
                    "cited_identifiers": local, "checked_identifiers": relevant,
                    "allowed_sections": sorted(allowed),
                    "reason": "Section identifier is not anchored in the locally cited source excerpt/metadata"})
        if re.search(r"\bsections?\s+" + _LABEL + r"\s*[-–—]\s*\d", block, re.I):
            section_issues.append({"paragraph_index": index, "reason": "Section range requires explicit source review",
                                   "cited_identifiers": local})
    identifiers_valid = bool(present) and not (invalid or malformed or evidence_issues)
    passed = identifiers_valid and not (section_issues or uncited)
    return {"identifiers_valid": identifiers_valid, "invalid_identifiers": invalid,
            "cited_identifiers": sorted(present, key=order), "malformed_citations": malformed,
            "evidence_issues": evidence_issues, "section_numbers_anchored": not section_issues,
            "section_issues": section_issues, "uncited_legal_paragraphs": uncited,
            "mechanical_checks_passed": passed, "requires_review": not passed,
            "semantic_support_verified": False, "legal_correctness_verified": False, "scope": _SCOPE}
