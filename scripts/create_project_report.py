#!/usr/bin/env python3
"""Build the evidence-based academic report using the bundled document runtime.

Run with the Codex workspace Python (python-docx, Pillow and pypdf).
Final mode requires real screenshots and the frozen retrieval evaluation.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/report"
QA = ROOT / "tmp/pdfs/reportQA"
RENDERER = Path("/home/arjun/.codex/plugins/cache/openai-primary-runtime/documents/26.1119.11507/skills/documents/render_docx.py")
REFERENCE = Path("/mnt/D4BCAF0CBCAEE866/Programming Self Study/AmityOnlineClasses/major-project-report-template.docx")
REFERENCE_SHA = "3d1654a3d3b21089d695a27385f0385761cdad3fdd526289468ee06cb386bb8d"


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def f4(value):
    return f"{value:.4f}"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_field(paragraph, instruction, display="1"):
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), instruction)
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = display
    run.append(text)
    field.append(run)
    paragraph._p.append(field)


def hyperlink(paragraph, text, url):
    relationship = paragraph.part.relate_to(
        url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    properties.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(underline)
    run.append(properties)
    value = OxmlElement("w:t")
    value.set(qn("xml:space"), "preserve")
    value.text = text
    run.append(value)
    link.append(run)
    paragraph._p.append(link)


def paragraph(doc, text, style=None):
    p = doc.add_paragraph(text, style)
    p.paragraph_format.widow_control = True
    return p


def heading(doc, text, level=1):
    p = doc.add_heading(text, level)
    p.paragraph_format.keep_with_next = True
    return p


def new_page(doc, title):
    doc.add_page_break()
    heading(doc, title)


def table(doc, headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for cell, value in zip(t.rows[0].cells, headers):
        cell.text = str(value)
    for row in rows:
        for cell, value in zip(t.add_row().cells, row):
            cell.text = str(value)
    for index, row in enumerate(t.rows):
        properties = row._tr.get_or_add_trPr()
        no_split = OxmlElement("w:cantSplit")
        properties.append(no_split)
        if index == 0:
            repeat = OxmlElement("w:tblHeader")
            properties.append(repeat)
        for column, cell in enumerate(row.cells):
            cell.width = Inches(widths[column])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            props = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for name, value in [("top", 65), ("left", 90), ("bottom", 65), ("right", 90)]:
                item = OxmlElement("w:" + name)
                item.set(qn("w:w"), str(value))
                item.set(qn("w:type"), "dxa")
                margins.append(item)
            props.append(margins)
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "333333" if index == 0 else "F3F3F3" if index % 2 else "FFFFFF")
            props.append(shade)
            borders = OxmlElement("w:tcBorders")
            for side in ("top", "left", "bottom", "right"):
                edge = OxmlElement("w:" + side)
                edge.set(qn("w:val"), "single")
                edge.set(qn("w:sz"), "5")
                edge.set(qn("w:color"), "D9D9D9")
                borders.append(edge)
            props.append(borders)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.05
                if column > 0 and len(str(row.cells[column].text)) < 20:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(10.5)
                    run.font.color.rgb = RGBColor.from_string("FFFFFF" if index == 0 else "000000")
                    run.bold = index == 0
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return t


def picture(doc, path, caption, width=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    shape = run.add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("descr", caption)
    c = paragraph(doc, caption, "Caption")
    c.paragraph_format.space_after = Pt(8)


def create_figures():
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
    import math

    def diagram(name, labels, arrows, height):
        image = Image.new("RGB", (2000, height), "white")
        draw = ImageDraw.Draw(image)
        for x, y, label in labels:
            draw.rounded_rectangle((x, y, x + 550, y + 160), radius=12, fill="#F4F4F4", outline="#444444", width=3)
            box = draw.multiline_textbbox((0, 0), label, font=font, spacing=10, align="center")
            draw.multiline_text((x + 275 - (box[2] - box[0]) / 2, y + 80 - (box[3] - box[1]) / 2),
                                label, font=font, fill="black", spacing=10, align="center")
        for start, finish in arrows:
            draw.line((start, finish), fill="#333333", width=4)
            angle = math.atan2(finish[1] - start[1], finish[0] - start[0])
            tips = [finish, (finish[0] - 18 * math.cos(angle - .45), finish[1] - 18 * math.sin(angle - .45)),
                    (finish[0] - 18 * math.cos(angle + .45), finish[1] - 18 * math.sin(angle + .45))]
            draw.polygon(tips, fill="#333333")
        image.save(folder / name, optimize=True)

    diagram("architecture.png", [(40, 40, "Public PDFs\nand source manifests"),
        (720, 40, "Exact pages\nand passages"), (1400, 40, "Python evidence\nroles and SQLite FTS5"),
        (1400, 330, "Original PDFs\nand packet rendering"),
        (720, 330, "Express with Helmet\nlocal application API"),
        (40, 330, "React and Tailwind\nbrowser interface"),
        (40, 620, "Pin compare\ncorrect and take notes"),
        (720, 620, "MongoDB\nmutable research store"), (1400, 620, "Research packet\nHTML and PDF")],
        [((590, 120), (710, 120)), ((1270, 120), (1390, 120)),
         ((590, 410), (710, 410)), ((1270, 410), (1390, 410)),
         ((1000, 330), (1400, 200)), ((1000, 490), (1000, 610)),
         ((315, 490), (315, 610)), ((1675, 490), (1675, 610))], 840)
    diagram("database.png", [(40, 40, "documents\nidentity and provenance"),
        (720, 40, "pages\ndocument id and number"), (1400, 40, "passages\npage and exact offsets"),
        (1400, 340, "Mongo corrections\nrole and edit history"),
        (720, 340, "Mongo pins\nsource passage snapshots"), (40, 340, "Mongo workspace\ntitle and research notes")],
        [((590, 120), (710, 120)), ((1270, 120), (1390, 120)), ((1675, 200), (1675, 330)),
         ((1450, 200), (1000, 330))], 560)


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(.85)
    section.left_margin = section.right_margin = Inches(1)
    section.header_distance = section.footer_distance = Inches(.35)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3", "Caption"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(7)
    doc.styles["Title"].font.size = Pt(26)
    doc.styles["Title"].font.bold = True
    doc.styles["Subtitle"].font.size = Pt(15)
    doc.styles["Heading 1"].font.size = Pt(16)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(12)
    doc.styles["Heading 2"].font.size = Pt(12)
    doc.styles["Heading 2"].paragraph_format.space_before = Pt(10)
    doc.styles["Heading 2"].paragraph_format.space_after = Pt(5)
    doc.styles["Caption"].font.size = Pt(10)
    doc.styles["Caption"].font.italic = True
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Bharat Legal AI     Page ").font.size = Pt(9)
    add_field(footer, "PAGE")
    doc.core_properties.title = "Bharat Legal AI Indian Consumer Dispute Research Desk"
    doc.core_properties.subject = "Academic project report on local evidence retrieval and rhetorical role classification"
    doc.core_properties.author = ""
    doc.core_properties.keywords = "Indian legal NLP consumer disputes rhetorical roles source evidence"
    return doc


def build_report(draft=False, notes_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    summary = read_json("reports/role_v2/summary.json")
    selection = read_json("reports/role_v2/selection.json")
    audit = read_json("reports/role_v2/data_audit.json")
    ingestion = read_json("reports/ingestion/validation.json")
    evaluation_path = ROOT / "reports/retrieval/evaluation_v1.json"
    development_path = ROOT / "reports/retrieval/development_v1.json"
    evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.exists() else None
    development = json.loads(development_path.read_text()) if development_path.exists() else None
    screenshots = {name: ROOT / f"output/screenshots/{name}.jpg" for name in ("home", "search", "reader", "comparison", "packet")}
    missing = [str(path.relative_to(ROOT)) for path in screenshots.values() if not path.exists()]
    if not draft and (missing or evaluation is None):
        raise ValueError(f"Final report requires real evaluation/screenshots. Missing images={missing}; evaluation={evaluation is not None}")
    create_figures()
    doc = setup_document()
    # Page 1
    paragraph(doc, "PROJECT REPORT", "Subtitle").paragraph_format.space_before = Pt(55)
    paragraph(doc, "Bharat Legal AI", "Title")
    paragraph(doc, "Indian Consumer Dispute Research Desk", "Subtitle")
    paragraph(doc, "Local evidence retrieval and rhetorical role classification for Indian consumer judgments").paragraph_format.space_before = Pt(20)
    paragraph(doc, "26 November 2026").paragraph_format.space_before = Pt(25)
    paragraph(doc, "Author name  __________________________________") .paragraph_format.space_before = Pt(70)
    paragraph(doc, "Programme and institution  ________________________")
    paragraph(doc, "A technical account of the implemented research workflow, source collection, CPU model experiments and measured checks.").paragraph_format.space_before = Pt(35)
    # Page 2
    new_page(doc, "Abstract")
    paragraph(doc, "Bharat Legal AI is a local website for researching selected Indian consumer disputes. It connects an issue query to original judgment passages, physical PDF pages, saved evidence, case comparison and a research packet. The collection covers housing and builder disputes, defective goods and warranties, and insurance claims. Its purpose is to support inspection and organisation of legal documents. It does not decide a person's entitlement, supply a comprehensive statement of current Indian law or predict a court outcome.")
    paragraph(doc, "The implementation combines a provenance-preserving PDF pipeline, SQLite full-text retrieval, a FastAPI service and a browser interface. The reference collection contains 52 Supreme Court judgments and three statute snapshots. Extraction accounts for 1,254 pages and 3,360 passages. Every passage retains exact offsets into its page and document text; report headnotes and statutes are separated from the judgment regions supplied to the classifier.")
    paragraph(doc, f"The machine-learning component is a locally trained rhetorical-role classifier using sparse word, neighbouring-text and structural features, followed by sequence decoding. A bounded experiment completed 19 classifier fits. The promoted model achieved development macro-F1 {f4(summary['metrics']['development']['v2']['macro_f1'])}, compared with {f4(summary['metrics']['development']['v1']['macro_f1'])} for the preserved baseline. Its mean grouped training cross-validation macro-F1 was {f4(summary['metrics']['grouped_cv']['mean_fold_macro_f1']['selected'])}. The previously inspected original test was reused only for an exploratory comparison. These scores describe supplied BUILD spans, not consumer-domain extraction quality or legal-answer correctness.")
    paragraph(doc, "The practical contribution is a repeatable search-to-export workflow in which evidence stays inspectable and predicted roles can be corrected without rewriting source text. Developer-curated retrieval checks and software checks assess the implementation separately from the role benchmark. Independent legal relevance assessment and participant usability studies remain future work.")
    heading(doc, "Keywords", 2)
    paragraph(doc, "Indian legal documents; consumer disputes; rhetorical roles; sparse classification; evidence retrieval; source provenance; local research website.")
    # Page 3
    new_page(doc, "Contents")
    contents = [("1 Problem and scope", 4), ("2 Related work and design rationale", 5),
                ("3 Users and requirements", 6), ("4 Reference collection", 7),
                ("5 Provenance and reuse", 8), ("6 System architecture", 9),
                ("7 Extraction and source mapping", 10), ("8 Supervised training data", 11),
                ("9 Classification method", 12), ("10 Experiment design and results", 13),
                ("11 Interpretation of model performance", 14), ("12 Storage and retrieval", 15),
                ("13 Research home", 16), ("14 Issue search", 17), ("15 Judgment reader", 18),
                ("16 Comparison and corrections", 19), ("17 Research packet", 20),
                ("18 Retrieval evaluation", 21), ("19 Verification and limitations", 22),
                ("20 Reproduction and future work", 23), ("References", 24)]
    for label, number in contents:
        p = paragraph(doc, label)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(6.1), WD_ALIGN_PARAGRAPH.RIGHT)
        p.add_run(f"\t{number}")
    heading(doc, "Abbreviations", 2)
    paragraph(doc, "API means application programming interface. BUILD is the Benchmark for Understanding Indian Legal Documents. CPU is central processing unit. FTS5 is SQLite's full-text search extension. NLP is natural language processing. OCR is optical character recognition. RERA refers to the Real Estate Regulation and Development Act. TF-IDF is term frequency inverse document frequency.")
    # Page 4
    new_page(doc, "1 Problem and scope")
    paragraph(doc, "A consumer dispute judgment may contain the purchaser's account, an insurer's defence, an earlier forum's order, quoted precedent and the Supreme Court's own conclusion. A keyword match alone does not distinguish these speakers and procedural levels. A researcher must read enough context to determine what a passage says and why it matters, then preserve the reference for a comparison or report.")
    paragraph(doc, "The project addresses that document-handling task over a deliberately bounded Indian collection. A typical task is to locate cases discussing delay in possession, compare passages about defective goods, or inspect an insurance claim dispute. The user can move from a result to its physical PDF page and original source rather than relying on a generated paraphrase. A research packet collects selected evidence and the user's notes for later review.")
    table(doc, ["Area", "Included research topics"], [
        ("Housing", "Builder delay, possession, refunds, compensation and forum questions"),
        ("Goods and warranty", "Vehicle and equipment defects, repair or replacement, seed quality and consumer status"),
        ("Insurance", "Claim repudiation, disclosure, policy interpretation, survey evidence and procedural questions")], [1.35, 5.05])
    heading(doc, "Project objectives", 2)
    paragraph(doc, "The implementation must preserve document identity and source locations, support filtered evidence retrieval, use the trained classifier to organise judgment passages, maintain a persistent research workspace, and produce an export whose quotations can be checked. These objectives are observable through source-integrity checks and a complete browser workflow.")
    paragraph(doc, "The project does not collect every Indian court decision or state rule. It has no facility for evaluating a person's complete dispute, estimating damages, forecasting success, or submitting a complaint to an authority. Multilingual search, arbitrary document uploads, online accounts and public hosting are outside the implemented scope. The small collection and the target laptop make an offline, inspectable workflow a practical engineering choice.")
    # Page 5
    new_page(doc, "2 Related work and design rationale")
    paragraph(doc, "Kalamkar and colleagues introduced a corpus for structuring legal documents into rhetorical roles [1]. The BUILD author release describes sequential sentence classification and supplies role definitions and training material [2]. This provides a supervised basis for distinguishing functions such as facts, arguments and court rulings. The present project uses that resource for a local classifier; it does not claim to reproduce the paper's neural baseline or its reported experimental setting.")
    paragraph(doc, "Malik and colleagues studied semantic segmentation with a 13-role corpus and a multitask model [3]. Their framing helps explain why role organisation is useful: a judgment is a sequence of different information functions. It also highlights a transfer issue for this project. A model trained on supplied legal spans is not automatically validated on longer passages extracted from consumer-dispute PDFs. The application therefore displays predictions as aids for review.")
    paragraph(doc, "Full-text retrieval and a source reader meet a different requirement from classification. SQLite FTS5 provides tokenised full-text matching and a BM25 ranking function [4]. The application uses it to find candidate passages in a small local collection, while the role classifier provides an additional organisational view. Neither stage establishes whether a case is legally applicable to the user's circumstances.")
    table(doc, ["Approach", "Contribution here", "Limit"], [
        ("Role classification", "Organise passages by document function", "Prediction errors and domain shift"),
        ("Keyword retrieval", "Find source-linked candidate evidence", "Vocabulary mismatch and incomplete relevance labels"),
        ("Research workspace", "Save notes, corrections and quotations", "Requires the researcher's interpretation"),
        ("Generated legal answer", "Not implemented", "No unsupported answer-accuracy claim")], [1.35, 2.8, 2.25])
    paragraph(doc, "Sparse CPU models were chosen to fit the available machine and to make repeated experiments affordable. The application does not depend on an external generative API. General assistants can also search and compare documents, so the project's assessed contribution is its persistent, source-located workflow and reproducible local implementation, rather than a claim that document comparison is unique.")
    # Page 6
    new_page(doc, "3 Users and requirements")
    paragraph(doc, "The primary user is a student or researcher reading consumer-dispute judgments. A legal reader may also use the collection as a preliminary research aid, while retaining responsibility for relevance, later case treatment and applicable law. The website is designed for one local research workspace rather than a multi-user legal practice management system.")
    table(doc, ["Requirement", "Implemented behaviour"], [
        ("Find evidence", "Search passage text and case titles; apply category, date and role filters"),
        ("Inspect context", "Read extracted passages and open the original PDF at its physical page"),
        ("Review organisation", "Distinguish predicted labels, human corrections and source regions"),
        ("Compare sources", "Select cases and inspect quoted passages organised by role"),
        ("Keep research", "Persist pinned evidence, packet title, notes and correction events"),
        ("Export", "Create HTML and PDF packets with quotations, pages and source links")], [1.45, 4.95])
    heading(doc, "Quality requirements", 2)
    paragraph(doc, "Source evidence must survive extraction, indexing and export. Every displayed quotation should resolve to a stored document and physical PDF page. Model loading must verify the registered artifact before deserialisation, and human corrections must remain separate from the model's original prediction. Invalid filters and unknown source identifiers should produce explicit errors rather than misleading results.")
    paragraph(doc, "The target machine is an Intel Core i5-6200U laptop with approximately 16 GB RAM. The implementation uses CPU inference and local storage; the available GPUs are not required. Training and application measurements are reported for their actual run and scope. A warm classifier timing on already supplied spans is not presented as an end-to-end website latency measurement.")
    paragraph(doc, "The acceptance task is concrete: search an issue, inspect the original source, retain evidence from selected cases, compare passages, save a note and export a packet. Browser inspection and API checks are necessary because model scores alone cannot demonstrate this workflow.")
    # Page 7
    new_page(doc, "4 Reference collection")
    paragraph(doc, "The reference collection is separate from the supervised training dataset. It supplies searchable evidence and demonstration material, with manually assigned topic categories. It does not arrive with expert labels for rhetorical roles, legal outcomes or query relevance. All 55 PDFs are represented in the extraction artifacts.")
    table(doc, ["Collection", "PDFs", "Pages", "Purpose"], [
        ("Housing", 18, 589, "Curated judgment retrieval"), ("Goods and warranty", 14, 194, "Curated judgment retrieval"),
        ("Insurance", 20, 368, "Curated judgment retrieval"), ("Statute references", 3, 103, "Dated or historical reference text"),
        ("Total", 55, 1254, "52 judgments and 3 statutes")], [1.7, .6, .7, 3.4])
    paragraph(doc, "Housing sources include decisions concerning possession, refund, compensation and consumer-forum questions. Goods sources include vehicle defects, electronic equipment, industrial machinery and seed quality. Insurance sources concern matters such as policy disclosure, registration, delayed intimation, exclusion clauses and the assessment of loss. Selection aims at a useful range of research issues rather than statistical representativeness.")
    heading(doc, "Statute version status", 2)
    paragraph(doc, "The Consumer Protection Act 2019 snapshot is printed as on 1 September 2026. RERA 2016 is an original Gazette enactment hosted by Maharashtra's Housing Department. The Consumer Protection Act 1986 copy is retained as a historical reference with no verified consolidation date. These distinctions are preserved in document metadata and in the interface; a website upload date is not treated as proof of amendment coverage [8-10].")
    paragraph(doc, "State rules, commencement notifications, subsequent amendments, regulator directions and later treatment of judgments are not comprehensively collected. The presence of a statutory reference supports source inspection but does not establish the law applicable to every current dispute. Expanding the collection should follow a documented selection and version-control policy.")
    # Page 8
    new_page(doc, "5 Provenance and reuse")
    paragraph(doc, "Each source manifest records case identity, date, source or download URL, local filename and SHA-256 digest. PDF page counts and terms notes are retained. The pipeline checks the actual file digest against the manifest before using its text. Stable document identifiers derive from the source hash, so an altered PDF cannot silently retain the same document identity.")
    paragraph(doc, "Twenty-nine selected judgments were obtained through the Indian Supreme Court Judgments collection listed in the AWS Open Data registry. Its provider declares CC BY 4.0, and those records retain the dataset attribution and licence link [5]. The remaining selected judgments were retrieved as public official court PDFs. Their manifests retain source-specific website policy information without asserting that public access creates an unrestricted open-data licence.")
    paragraph(doc, "The BUILD training provenance preserves a separate licence discrepancy. The original author page states CC BY-SA 4.0, whereas the saved Hugging Face metadata identifies Apache 2.0 [2, 6]. Access, publisher-checksum verification and a permissive metadata tag do not resolve that discrepancy. The project keeps both statements rather than silently selecting the more permissive interpretation.")
    table(doc, ["Artifact", "Preserved evidence"], [
        ("Raw PDF", "Original file bytes and source SHA-256"),
        ("Source manifest", "Identity, date, download location and terms notes"),
        ("Extracted text", "Exact Unicode page text and deterministic document text"),
        ("Passage", "Document id, physical page, quote and end-exclusive offsets"),
        ("Prediction", "Passage id, model hash, experiment and role"),
        ("Research edit", "Separate correction or note with persistent storage")], [1.5, 4.9])
    paragraph(doc, "Attribution and source traceability remain part of the research packet. Any later distribution of data or artifacts must consider the recorded source terms and any applicable conditions. The report makes no blanket claim that all Indian judgments, downloaded PDFs or training annotations are public-domain material.")
    # Page 9
    new_page(doc, "6 System architecture")
    picture(doc, OUT / "figures/architecture.png", "Figure 1  Data preparation and the local research workflow")
    paragraph(doc, "Preparation first validates the source collection, extracts pages, constructs exact-offset passages and indexes them. The registered role_v2 model runs over judgment-body passages during index construction, and its results are cached with the model hash. Statutes, headnotes and unclassified regions are not assigned invented judgment roles.")
    paragraph(doc, "At research time the browser communicates with one loopback FastAPI service [7]. The API obtains ranked evidence and document metadata from SQLite, serves original local PDFs, and stores workspace changes. Search does not require a new classifier fit or a generative response. Packet routes construct HTML or PDF from the selected source passages and the user's saved notes.")
    paragraph(doc, "This separation makes failures easier to inspect. A source mismatch belongs to ingestion, an absent candidate belongs to retrieval, an incorrect role belongs to classification, and an incorrect source link belongs to citation handling. A successful result in one layer is not used as evidence that another layer is correct.")
    # Page 10
    new_page(doc, "7 Extraction and source mapping")
    paragraph(doc, "System Poppler tools provide PDF page counts and UTF-8 text in layout-preserving mode. The pipeline keeps each physical page's text unchanged. Document text is the sequence of page strings joined by a newline, a form-feed character and another newline. Page and passage offsets count Python Unicode code points, with an exclusive end. They do not represent PDF glyph coordinates or JavaScript byte offsets.")
    paragraph(doc, "Passages remain local to a page and to an evidence region. The segmenter prefers paragraph boundaries, then sentence endings, then whitespace when a long paragraph has no suitable sentence boundary. The lower target is 100 characters and the maximum is 1,200. Short captions and residual source fragments are retained, so the minimum is a soft target. This is a practical segmentation heuristic, not a gold sentence annotation.")
    paragraph(doc, "Court report headnotes can contain statements beginning with 'Held' that summarise a decision. They must not be treated as the court's own body text merely because they sound authoritative. Verified court-delivery phrases and standalone judgment or order headings identify the transition. A constrained author-and-'Leave granted' pattern handles an observed older report. Uncertain boundaries would be marked unclassified instead of being asserted as reasoning. Appended records of proceedings are separated as report material.")
    table(doc, ["Observed output", "Count"], [("Documents", 55), ("Physical pages", 1254),
        ("Passages", 3360), ("Judgment body passages", 2601), ("Report material passages", 352),
        ("Statute passages", 407), ("Extraction failures", 0)], [4.6, 1.8])
    paragraph(doc, "All exact page and passage slices passed validation. Representative rendered PDFs were also inspected across the three case categories and statutes. Older OCR errors, margin letters, running headers, footnotes, signature stamps and watermarks remain visible where extracted. Exact offsets establish reproducibility of that text, not perfect transcription. A repeated full build reproduced 60 output artifacts byte-for-byte.")
    # Page 11
    new_page(doc, "8 Supervised training data")
    paragraph(doc, "The supervised role data comes from the saved OpenNyAI InRhetoricalRoles release, with its publisher revision and checksums preserved [6]. The actual downloaded splits contain 247 training, 30 development and 50 test judgments. These local file counts, rather than a count quoted from a different publication or release, define the experiment.")
    table(doc, ["Split", "Raw judgments", "Retained", "Labelled spans"], [
        ("Training", 247, 242, 28010), ("Development", 30, 30, 2890), ("Original test", 50, 50, 4158)], [1.9, 1.5, 1.2, 1.8])
    paragraph(doc, "Training preparation removed five documents and 976 spans under a recorded duplicate policy. One identical annotation copy was retained while its duplicate was excluded. Where identical judgment text had conflicting annotation versions, both copies were quarantined. Of the 242 retained training documents, 240 contribute labelled rows; retained source indices 69 and 225 contain no labelled spans. Vocabulary and classifier fitting use the contributing training rows.")
    paragraph(doc, "The development data contains an alternative annotation version for one judgment, a repeated interval with conflicting ANALYSIS and STA labels, and a known text-offset mismatch. The implementation preserves the official scoring rows. Context and decoding are grouped by document and annotation version, ordered by source interval, and collapsed over matching duplicate intervals before predictions are broadcast back. It does not invent a consensus label to make the score look better.")
    heading(doc, "Role taxonomy", 2)
    paragraph(doc, "The 13 labels are PREAMBLE, FAC, ISSUE, ARG_PETITIONER, ARG_RESPONDENT, ANALYSIS, STA, PRE_RELIED, PRE_NOT_RELIED, RATIO, RLC, RPC and NONE. They describe introductions, facts, issues, competing arguments, analysis, statutory material, precedent treatment, ratio, lower-court rulings, present-court rulings and other text. These are document functions, not risk levels or case outcomes.")
    paragraph(doc, "Exact and whitespace-normalised comparisons found no cross-split text matches in the recorded audit. That check does not exclude near duplicates or related litigation. Consumer judgments in the research collection supply no independent gold role labels.")
    # Page 12
    new_page(doc, "9 Classification method")
    heading(doc, "Sparse text and context", 2)
    paragraph(doc, "The baseline represents each supplied span independently with TF-IDF word features and a linear support-vector classifier. TF-IDF gives greater weight to terms that are informative relative to their frequency across the training collection [11]. Vocabulary and inverse-document-frequency values are fitted on training data only. Sparse matrices keep the experiment appropriate for CPU execution.")
    paragraph(doc, "The selected second model adds text from neighbouring spans and structural features. The neighbouring text can help distinguish a continuation of facts from a new argument or ruling. Structural features describe where a span occurs and other observable properties of the document. Context construction uses supplied text and source positions; it never substitutes neighbouring gold labels as inference features.")
    heading(doc, "Classifier and class balance", 2)
    paragraph(doc, "The promoted classifier is LinearSVC with C equal to 1 and balanced class weighting [12]. A linear classifier learns a score for each role from the sparse feature vector. Class weighting addresses the unequal label frequencies during fitting, but does not guarantee accurate prediction for rare roles. Its decision scores are not calibrated probabilities, so the product does not display an invented percentage confidence.")
    heading(doc, "Sequence decoding", 2)
    paragraph(doc, "Judgment spans have an order. A transition model estimates adjacent-role patterns from training sequences with smoothing. Dynamic programming combines classifier evidence with weighted transition evidence to select a sequence of roles. The selected transition weight is 0.15 and temperature is 0.5. Development data selects these settings; transitions are not fitted on development or test labels.")
    paragraph(doc, "Decoding groups documents and annotation versions separately. Matching duplicate intervals share a single sequence position, and the prediction is mapped back to every original scoring row. Unit checks compare decoding with exhaustive search on small sequences, verify that zero transition weight agrees with independent argmax decisions, and test boundaries and serialisation. This prevents context from one judgment leaking into another.")
    paragraph(doc, "At integration, the registry identifies the selected saved artifact and frozen inference-code hashes. Indexing checks these before loading the model, predicts only judgment regions and caches labels. Application construction performs no additional model training.")
    # Page 13
    new_page(doc, "10 Experiment design and results")
    paragraph(doc, "The second training round followed a bounded plan and preserved the first baseline, its result files and a hash-checked snapshot. The experiment compared word, character, context and structural profiles; varied classifier settings; and included a logistic-regression comparison. Completed stages are resumable, and saved artifacts are verified before reuse.")
    table(doc, ["Recorded experiment item", "Count"], [("Full-training classifier candidates", 13),
        ("Cross-validation classifier fits", 6), ("Total classifier fit events", 19),
        ("Decoder settings including zero-weight reference", 10), ("Grouped training folds", 3)], [4.9, 1.5])
    paragraph(doc, "Development macro-F1 selected the candidate and decoder. Macro-F1 averages the individual role F1 scores, giving small classes a voice; weighted-F1 is dominated more strongly by common classes. Accuracy alone would obscure weak argument and precedent labels. A grouped three-fold training comparison checked whether the selected approach improved over the baseline when whole judgments stayed together.")
    rows = []
    for label, one, two in [
        ("Development", summary['metrics']['development']['v1']['macro_f1'], summary['metrics']['development']['v2']['macro_f1']),
        ("Grouped training CV mean", summary['metrics']['grouped_cv']['mean_fold_macro_f1']['baseline'], summary['metrics']['grouped_cv']['mean_fold_macro_f1']['selected']),
        ("Reused original test exploratory", summary['metrics']['reused_test_exploratory']['v1']['macro_f1'], summary['metrics']['reused_test_exploratory']['v2']['macro_f1'])]:
        rows.append((label, f4(one), f4(two)))
    table(doc, ["Assessment", "Baseline macro F1", "Selected macro F1"], rows, [3.25, 1.6, 1.55])
    paragraph(doc, "All three grouped folds improved and the recorded promotion gate passed. These folds are an internal robustness check, not an independently collected final test. The model was frozen before the later comparison on the original test, and the saved selection records state that the test was not used to choose this configuration.")
    paragraph(doc, "The logged bounded round took about 476 seconds including orchestration. That measured duration is not a promise for another machine or for later experiments. The final model file contains 11,186,273 bytes. Existing reports retain the full candidate table, convergence information, package versions, model hash and source hashes.")
    # Page 14
    new_page(doc, "11 Interpretation of model performance")
    paragraph(doc, f"On development data the selected model achieved accuracy {f4(summary['metrics']['development']['v2']['accuracy'])} and weighted-F1 {f4(summary['metrics']['development']['v2']['weighted_f1'])}. On the reused original test it achieved macro-F1 {f4(summary['metrics']['reused_test_exploratory']['v2']['macro_f1'])}, weighted-F1 {f4(summary['metrics']['reused_test_exploratory']['v2']['weighted_f1'])} and accuracy {f4(summary['metrics']['reused_test_exploratory']['v2']['accuracy'])}. The latter assessment covers 50 judgments and 4,158 supplied spans. It remains exploratory because this test had already been inspected after the first baseline.")
    per_role = {r['role']: r for r in summary['per_role_reused_test']}
    table(doc, ["Role", "Test support", "Selected F1"], [(role, per_role[role]['support'], f4(per_role[role]['v2_f1']))
        for role in ("FAC", "ANALYSIS", "ARG_PETITIONER", "ARG_RESPONDENT", "RATIO", "RPC", "PRE_NOT_RELIED")], [3.2, 1.6, 1.6])
    paragraph(doc, "The table shows why a single headline score is insufficient. Facts and present-court rulings have useful benchmark performance, while arguments are substantially less reliable. PRE_NOT_RELIED has only one test example and F1 equal to zero; that support cannot establish broad behaviour. Even a plausible role label must be checked against the actual text and procedural context.")
    paragraph(doc, "The benchmark uses dataset-supplied annotated spans. The website instead classifies heuristically segmented consumer passages, often containing multiple sentences and layout artifacts. No fresh independently labelled consumer-domain role test has been completed. The report therefore does not transfer benchmark accuracy to the website, call the test unseen, or describe role performance as legal-answer accuracy.")
    paragraph(doc, "A saved-artifact check reproduced the selected development scores and verified the unlabelled supplied-span API. One measured warm inference call took a median of about 0.033 seconds for a 96-span document over five calls, excluding model load, PDF processing, retrieval, HTTP serving and browser rendering. It is an inference measurement with a narrow scope.")
    # Page 15
    new_page(doc, "12 Storage and retrieval")
    picture(doc, OUT / "figures/database.png", "Figure 2  Main stored entities and their source relationships")
    paragraph(doc, "The SQLite database stores documents, pages and passages with foreign-key relationships. Separate tables hold model predictions, human corrections, correction events, pins and workspace notes. A metadata table records the corpus fingerprint and index information. The FTS5 table indexes passage search text and case titles, while original evidence text stays unchanged in the passage records.")
    paragraph(doc, "Search removes common query stopwords, quotes individual terms and combines retained terms with OR. FTS5 uses a Porter and Unicode tokenizer. BM25 ranks matching passages, with the case title weighted above passage text. Category, date and effective-role filters are passed as parameters. Passage results remain linked to document identity, physical page, original PDF and source metadata.")
    paragraph(doc, "The effective role is a human correction when one exists, otherwise the saved model prediction. Correcting a label does not overwrite the prediction. Clearing the correction restores the model value, and the event history remains separately stored. A changed corpus is refused when it would otherwise replace an existing workspace containing research edits; the user can preserve that workspace in a separate database.")
    paragraph(doc, "Retrieval is lexical rather than a semantic-embedding search system. A query with different vocabulary can miss a relevant passage, and repeated passages from one case can occupy many initial result positions. The evaluation therefore collapses passage rankings into distinct-case order before computing case-level metrics. These choices make the current behaviour inspectable and expose where later ranking work may be useful.")
    # Pages 16 to 20
    screens = [
        ("13 Research home", "home", "Figure 3  Research home in the running local application", [
            "The home view introduces the bounded research task and the available document categories. It gives the user a route into issue search and the saved workspace. Collection counts and the trained-model description help explain what the local application contains without suggesting coverage of every Indian judgment.",
            "The normal task begins with an issue, not with a request for a legal conclusion. The user decides which result deserves inspection and whether it belongs in the research packet. This keeps the intended outcome concrete: a set of source-linked quotations and the researcher's own notes."]),
        ("14 Issue search", "search", "Figure 4  Issue query and source-linked search results", [
            "The results view exposes case identity, category, date, source region and physical PDF page. Category, date and rhetorical-role filters narrow the candidate evidence. The interface also provides loading, empty and error states so a failed request is not mistaken for proof that no relevant case exists.",
            "Results are candidate evidence ranked by lexical similarity. The score is not a probability that a case applies. A researcher should open the passage, read surrounding text and inspect the original page before using it. Different queries may be needed when the relevant court text uses different terms."]),
        ("15 Judgment reader", "reader", "Figure 5  Judgment reader with original evidence and source navigation", [
            "The reader brings extracted evidence and its source together. A selected result resolves to the relevant document and physical page, and the original PDF remains available for visual checking. Passage labels are explicitly model predictions or human corrections. Headnotes and statute regions retain their source-region identity.",
            "The physical PDF page number is distinct from a printed law-report page or a paragraph number in the judgment. Exact character offsets refer to the saved extracted text. OCR errors and signature stamps can affect reading order, so the original PDF remains the authority for checking layout and transcription."]),
        ("16 Comparison and corrections", "comparison", "Figure 6  Comparison of selected cases with evidence organised by role", [
            "Comparison groups passages from selected cases under rhetorical roles. It helps a reader place facts, competing arguments, analysis and orders alongside each other while retaining the original wording. It does not generate a new holding or infer that two cases are legally equivalent.",
            "A user can correct a misleading role label and save research notes. The correction is an explicit workspace edit, not an independently adjudicated training annotation. Persistent storage allows a refresh or restart to retain the research task. Source passages and the original model labels remain available for review."]),
        ("17 Research packet", "packet", "Figure 7  Research packet prepared from selected evidence", [
            "The packet combines pinned quotations with the researcher's chosen title and notes. Each item carries case identity, decision date, physical PDF page, source link and the label's provenance. HTML and PDF exports preserve this evidence context rather than replacing it with an unsupported generated legal answer.",
            "The server escapes source strings and user notes when constructing HTML. Long quotations and URLs require readable wrapping in exported documents. An exported packet is a record of the selected research material; the researcher must still review relevance, citation context and any later legal developments before relying on it."]),
    ]
    for title, name, caption, paragraphs in screens:
        new_page(doc, title)
        if screenshots[name].exists():
            picture(doc, screenshots[name], caption, width=6.4)
        for text in paragraphs:
            paragraph(doc, text)
    # Page 21
    new_page(doc, "18 Retrieval evaluation")
    paragraph(doc, "A frozen set contains 30 developer-curated issue queries: ten per category, divided into 15 development and 15 evaluation queries. Each query has a distinct expected case and a verified local-PDF evidence anchor. The source hash, physical page and whitespace-normalised quote offsets were checked before application search rankings were inspected. The frozen question-set digest is recorded in the evaluation artifacts.")
    paragraph(doc, "The evaluator requests ranked passages and preserves their order while collapsing duplicate case PDFs. It paginates until five distinct cases are found or results are exhausted. Known-target case Hit at 5 records whether the expected case occurs among those five cases. MRR at 5 averages reciprocal target rank, assigning zero when the target is absent. API or pagination errors remain in the denominator and are reported separately.")
    retrieval_rows = []
    for label, report, split in [("Development", development, "development"), ("Evaluation", evaluation, "evaluation")]:
        if report:
            metrics = report['summary_by_split'][split]['overall']
            retrieval_rows.append((label, metrics['queries'], f4(metrics['known_target_case_hit_at_5']),
                                   f4(metrics['known_target_case_mrr_at_5']), metrics['errors']))
    if retrieval_rows:
        table(doc, ["Split", "Queries", "Hit at 5", "MRR at 5", "Errors"], retrieval_rows, [1.65, 1.0, 1.25, 1.3, 1.2])
    if evaluation:
        m = evaluation['summary_by_split']['evaluation']['overall']
        paragraph(doc, f"The evaluation run's median complete HTTP search latency was {m['latency_median_seconds']:.3f} seconds and its nearest-rank 95th percentile was {m['latency_p95_seconds']:.3f} seconds. This includes pagination and JSON parsing, and excludes source validation, classifier training, browser rendering and user interaction. The small sample makes these descriptive measurements, not a service-level guarantee.")
    paragraph(doc, "The expected cases are known targets, not exhaustive relevance judgments. Other returned cases may be relevant, and a verified anchor can quote an argument or another judgment rather than express the current court's holding. These results therefore do not measure legal-answer accuracy, exhaustive recall or user benefit. The split is a frozen developer check; no independent legal-reader relevance study has been completed.")
    # Page 22
    new_page(doc, "19 Verification and limitations")
    table(doc, ["Layer", "Evidence and remaining limit"], [
        ("Source integrity", "All 55 source hashes and 1,254 page mappings checked; no extraction failures"),
        ("Segmentation", "Exact passage slices and boundaries checked; OCR and semantic segmentation remain heuristic"),
        ("ML implementation", "25 completed training-related unit checks and saved-model verification; no fresh consumer role gold set"),
        ("Ingestion implementation", "10 unit checks, including Unicode, quotes, blank pages, headnotes, failed sources and idempotence"),
        ("Application", "API fixtures cover filters, persistence, corrections, source routes and safe export; browser evidence is separate"),
        ("Retrieval", "Frozen developer-curated known-target checks; independent relevance and user studies remain pending")], [1.45, 4.95])
    paragraph(doc, "The reference collection is intentionally small and does not represent all Indian courts, consumer sectors or time periods. Its three statute files have different version status, and state-specific rules are incomplete. A source link and a correct quotation cannot establish current applicability or later judicial treatment.")
    paragraph(doc, "The model can confuse the petitioner's argument, a respondent's submission, a lower-court finding and the present court's own reasoning. Rare labels have limited benchmark support. Extracted passages may contain more than one rhetorical function, while the classifier supplies one label. Corrections improve the local research workspace but do not, by themselves, create expert-approved training data.")
    paragraph(doc, "The website is intended to run on loopback for a local research task. It is not a deployed multi-user service and has no public-account, access-control or comprehensive document-upload system. Public deployment would require additional security and operational work. The current measurements do not establish accessibility compliance, a reduction in legal research time, or success for real dispute claimants.")
    # Page 23
    new_page(doc, "20 Reproduction and future work")
    paragraph(doc, "The project separates immutable raw sources, processed text, trained artifacts, saved evaluation reports and the research database. The current-model registry points to role_v2. Its full hash, code hashes, training-source revision and selected settings are retained in saved reports. Reproduction should begin by verifying these artifacts rather than fitting another classifier or overwriting the preserved baseline.")
    table(doc, ["Task", "Command from the project root"], [
        ("Verify the saved model", ".venv/bin/python scripts/verify_training_run.py"),
        ("Rebuild extraction intentionally", ".venv/bin/python scripts/build_corpus.py"),
        ("Build index and role cache", ".venv/bin/python scripts/build_index.py"),
        ("Start the local website", ".venv/bin/python scripts/run_server.py"),
        ("Run software checks", ".venv/bin/python -m unittest discover -s tests -v"),
        ("Validate retrieval sources", ".venv/bin/python scripts/evaluate_retrieval.py --validate-only --verify-anchors")], [1.65, 4.75])
    paragraph(doc, "After a first index build, the normal demonstration starts the local server at http://127.0.0.1:8000. The browser can search, inspect, compare and export without a generative API. A changed corpus must use a new database when necessary to preserve existing research edits. Existing evaluation outputs should be kept; a new run needs a new report path and a recorded reason.")
    paragraph(doc, "The next research priority is a genuinely independent consumer-domain evaluation. Whole judgments should be reserved, screened for overlap with BUILD, and annotated by qualified reviewers for passage roles and relevance. A task-based usability study could measure source-citation errors, completion time and where readers misunderstand predictions. The protocol should be fixed before its results guide further changes.")
    paragraph(doc, "Further engineering could add reviewed statute amendments and state rules, larger sector-specific collections, vocabulary expansion or semantic retrieval, multilingual material and improved OCR. These extensions should retain original evidence and version status. The completed contribution remains a local, reproducible document-intelligence workflow with source-linked evidence and reviewable ML organisation.")
    # Page 24
    new_page(doc, "References")
    references = [
        ("[1] Kalamkar P and colleagues. Corpus for Automatic Structuring of Legal Documents. LREC 2022, pages 4420-4429.", "https://aclanthology.org/2022.lrec-1.470/"),
        ("[2] OpenNyAI BUILD author release. Rhetorical role dataset, role definitions and original licence statement.", "https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/"),
        ("[3] Malik V and colleagues. Semantic Segmentation of Legal Documents via Rhetorical Roles. NLLP 2022.", "https://aclanthology.org/2022.nllp-1.13/"),
        ("[4] SQLite. FTS5 full-text search extension and BM25 documentation.", "https://sqlite.org/fts5.html"),
        ("[5] Dattam Labs. Indian Supreme Court Judgments. AWS Open Data registry, provider licence CC BY 4.0.", "https://registry.opendata.aws/indian-supreme-court-judgments/"),
        ("[6] OpenNyAI. InRhetoricalRoles dataset publisher repository. Saved revision fc6664bae469e6c47acf253704622d593dc7465e.", "https://huggingface.co/datasets/opennyaiorg/InRhetoricalRoles"),
        ("[7] FastAPI. Official framework documentation.", "https://fastapi.tiangolo.com/"),
        ("[8] India Code. Consumer Protection Act 2019 official record. Local PDF printed as on 1 September 2026.", "https://www.indiacode.nic.in/indiacode/handle/123456789/15256"),
        ("[9] Government of Maharashtra Housing Department. Real Estate Regulation and Development Act 2016 original Gazette reference.", "https://housing.maharashtra.gov.in/en/document/the-real-estate-regulation-and-development-act-2016/"),
        ("[10] Government of Haryana. Consumer Protection Act 1986 historical reference copy.", "https://haryanafood.gov.in/document/the-consumer-protection-act-1986/"),
        ("[11] Scikit-learn. TfidfVectorizer reference.", "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html"),
        ("[12] Scikit-learn. LinearSVC reference.", "https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html"),
    ]
    for label, url in references:
        p = paragraph(doc, label)
        p.paragraph_format.space_after = Pt(1)
        for run in p.runs:
            run.font.size = Pt(10)
        p.paragraph_format.keep_with_next = True
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(7)
        p.paragraph_format.line_spacing = 1.0
        hyperlink(p, url, url)
        for run in p.runs:
            run.font.size = Pt(9)
    if notes_only:
        return doc
    stem = "bharat_legal_ai_project_report" + ("_draft" if draft else "")
    path = OUT / f"{stem}.docx"
    doc.save(path)
    text = "\n".join(p.text for p in doc.paragraphs)
    word_count = len(text.split()) + sum(len(cell.text.split()) for t in doc.tables for row in t.rows for cell in row.cells)
    evidence = {"status": "draft_pending_final_assets" if draft else "ready_for_render_review",
                "docx": str(path.relative_to(ROOT)), "word_count": word_count,
                "screenshots_present": {name: value.exists() for name, value in screenshots.items()},
                "retrieval_evaluation_included": evaluation is not None,
                "source_reports": {relative: file_hash(ROOT / relative) for relative in [
                    "reports/role_v2/summary.json", "reports/role_v2/selection.json", "reports/role_v2/data_audit.json",
                    "reports/ingestion/validation.json", "models/current_model.json"]},
                "source_evaluation": file_hash(evaluation_path) if evaluation else None}
    (OUT / "report_build.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return path, evidence


def _american(text):
    replacements = {"neighbour": "neighbor", "Neighbour": "Neighbor", "organis": "organiz", "Organis": "Organiz",
                    "normalis": "normaliz", "Normalis": "Normaliz", "labelled": "labeled", "Labell": "Label",
                    "licence": "license", "Licence": "License", "serialis": "serializ", "Serialis": "Serializ",
                    "programme": "program", "analysed": "analyzed", "behaviour": "behavior",
                    "defence": "defense", "tokenis": "tokeniz", "modelling": "modeling",
                    "summaris": "summariz", "recognis": "recogniz", "categoris": "categoriz",
                    "optimis": "optimiz", "emphasise": "emphasize", "prioritise": "prioritize"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    citations = {"[1]": "(Kalamkar et al., 2022)", "[2]": "(OpenNyAI, n.d.-a)",
                 "[3]": "(Malik et al., 2022)", "[4]": "(SQLite, n.d.)", "[5]": "(Dattam Labs, n.d.)",
                 "[6]": "(OpenNyAI, n.d.-b)", "[7]": "(FastAPI, n.d.)",
                 "[8-10]": "(The Consumer Protection Act, 1986, 2019; The Real Estate Regulation and Development Act, 2016)",
                 "[2, 6]": "(OpenNyAI, n.d.-a, n.d.-b)", "[11]": "(scikit-learn developers, n.d.-b)",
                 "[12]": "(scikit-learn developers, n.d.-a)"}
    for old, new in citations.items():
        text = text.replace(old, new)
    return text


def _preserve_template_parts(path):
    editable = {"[Content_Types].xml", "word/document.xml", "word/_rels/document.xml.rels", "word/styles.xml",
                "word/settings.xml", "word/header1.xml", "word/footer1.xml", "docProps/core.xml", "docProps/app.xml"}
    with zipfile.ZipFile(REFERENCE) as original, zipfile.ZipFile(path) as generated:
        material = {name: generated.read(name) for name in generated.namelist()}
        preserved = []
        for name in original.namelist():
            if name not in editable:
                material[name] = original.read(name)
                preserved.append(name)
    temporary = path.with_suffix(".package.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as result:
        for name, data in material.items():
            result.writestr(name, data)
    temporary.replace(path)
    with zipfile.ZipFile(path) as result, zipfile.ZipFile(REFERENCE) as original:
        assert all(result.read(name) == original.read(name) for name in preserved)
    return preserved


class CollegeWriter:
    def __init__(self, page_map=None):
        if file_hash(REFERENCE) != REFERENCE_SHA:
            raise ValueError("Retained college template changed; repeat template distillation")
        self.doc = Document(REFERENCE)
        controls = self.doc.element.body.xpath(".//w:sdt")
        keyword_parent = controls[0].getparent() if controls else None
        self.keyword_pattern = deepcopy(keyword_parent) if keyword_parent is not None else None
        self.patterns = {name: deepcopy(self.doc.paragraphs[index]._p) for name, index in
                         [("body", 53), ("chapter", 221), ("logo", 24), ("institution", 26),
                          ("title", 30), ("front", 91), ("section", 220)]}
        body = self.doc.element.body
        final_section = deepcopy(body.sectPr)
        for item in list(body):
            body.remove(item)
        body.append(final_section)
        self.page_map = page_map or {}
        self.tables, self.figures, self.chapters = [], [], {}
        self.word_start = 0
        for name in ("Normal", "No Spacing", "List Paragraph"):
            style = self.doc.styles[name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(12)
            style.font.color.rgb = RGBColor(0, 0, 0)
            style.paragraph_format.line_spacing = 2
            style.paragraph_format.space_after = Pt(0)
        for name in ("Heading 1", "Heading 2", "Title", "Caption", "Section Title"):
            if name not in self.doc.styles:
                self.doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style = self.doc.styles[name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(12)
            style.font.color.rgb = RGBColor(0, 0, 0)
        self.doc.core_properties.title = "Bharat Legal AI for Indian Consumer Judgment Research Using Rhetorical Role Classification"
        self.doc.core_properties.author = ""
        self.doc.core_properties.subject = "MCA major project technical report with unsigned submission forms"

    def p(self, text, role="body"):
        text = _american(text)
        p = self.doc.add_paragraph()
        pattern = self.patterns["chapter" if role == "chapter" else "front" if role == "front" else "body"]
        if pattern.pPr is not None:
            p._p.insert(0, deepcopy(pattern.pPr))
        p.style = "Heading 1" if role == "chapter" else "Heading 2" if role == "sub" else "Normal"
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(14 if role in ("chapter", "front") else 12)
        run.font.color.rgb = RGBColor(0, 0, 0)
        p.paragraph_format.line_spacing = 2
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.widow_control = True
        if role in ("chapter", "front"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.keep_with_next = True
            run.bold = True
            run.underline = True
        elif role == "sub":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.keep_with_next = True
            run.bold = True
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def page(self, title, role="front"):
        self.doc.add_page_break()
        return self.p(title, role)

    def chapter(self, title):
        self.page(title, "chapter")
        self.chapters[title] = {"paragraph_start": len(self.doc.paragraphs)}

    def section(self, title, paragraphs):
        self.p(title, "sub")
        for text in paragraphs:
            self.p(text)

    def blocks(self, blocks):
        for block in blocks:
            self.section(block["heading"], block["paragraphs"])

    def note(self, name, title=None):
        if title:
            self.p(title, "sub")
        for item in read_json("output/report/prototype_notes.json")[name]:
            if item["type"] == "paragraph" and not item["text"].startswith("Figure "):
                self.p(item["text"])
            elif item["type"] == "heading":
                self.p(item["text"], "sub")
            elif item["type"] == "table":
                headers = item["rows"][0]
                caption = {"Recorded experiment item": "Completed experiment counts", "Assessment": "Macro F1 across recorded assessments",
                           "Role": "Selected model role F1 on the reused original test", "Collection": "Reference corpus inventory",
                           "Observed output": "Extraction accounting"}.get(headers[0], title or re.sub(r"^\d+\s+", "", name))
                if headers[0] == "Split":
                    caption = "Actual supervised split preparation" if "Raw judgments" in headers else "Original known target case retrieval results"
                self.table(caption, headers, item["rows"][1:])

    def table(self, title, headers, rows):
        headers = [_american(str(value)) for value in headers]
        rows = [[_american(str(value)) for value in row] for row in rows]
        number = len(self.tables) + 1
        label = f"Table {number}"
        self.tables.append((label, title))
        p = self.p(label)
        p.runs[0].bold = True
        p.paragraph_format.keep_with_next = True
        p = self.p(title)
        p.runs[0].italic = True
        p.paragraph_format.keep_with_next = True
        widths = [6.15 / len(headers)] * len(headers)
        if len(headers) == 2:
            widths = [4.75, 1.4] if headers[1].lower() == "count" else [2.05, 4.1]
        elif len(headers) == 3:
            widths = [1.45, 2.05, 2.65] if headers[0] == "Source" else [2.85, 1.65, 1.65]
        elif len(headers) == 4:
            widths = [1.8, .7, .8, 2.85] if headers[0] == "Collection" else [2.4, 1.25, 1.25, 1.25]
        elif len(headers) == 5:
            widths = [1.7, 1, 1.2, 1.2, 1.05]
        t = table(self.doc, headers, rows, widths)
        trailing = self.doc.paragraphs[-1]
        if not trailing.text and trailing._p.getprevious() is t._tbl:
            trailing._p.getparent().remove(trailing._p)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 2
                    for run in p.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(12)

    def figure(self, title, path, note, width=6.1, page_break_before=False):
        number = len(self.figures) + 1
        label = f"Figure {number}"
        self.figures.append((label, title))
        label_paragraph = self.p(label)
        label_paragraph.paragraph_format.page_break_before = page_break_before
        label_paragraph.runs[0].bold = True
        label_paragraph.paragraph_format.keep_with_next = True
        p = self.p(title)
        p.runs[0].italic = True
        p.paragraph_format.keep_with_next = True
        picture(self.doc, path, "Note. " + note, width)

    def navigation_table(self, entries, after=None):
        """Keep front-matter page numbers in a real reserved column.

        The retained template's inherited tab stops render inconsistently in
        long caption lists. This unruled layout is only a navigation component;
        it does not change the numbered research-table inventory.
        """
        t = self.doc.add_table(rows=0, cols=2)
        t.autofit = False
        table_width = t._tbl.tblPr.find(qn("w:tblW"))
        table_width.set(qn("w:type"), "dxa")
        table_width.set(qn("w:w"), str(Inches(6.2).twips))
        for column, width in zip(t.columns, [5.75, .45]):
            column.width = Inches(width)
        borders = OxmlElement("w:tblBorders")
        for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
            edge = OxmlElement("w:" + side)
            edge.set(qn("w:val"), "nil")
            borders.append(edge)
        t._tbl.tblPr.append(borders)
        for label, number in entries:
            row = t.add_row()
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for index, (cell, text, width) in enumerate(zip(row.cells, [label, str(number)], [5.75, .45])):
                cell.width = Inches(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
                margins = OxmlElement("w:tcMar")
                for side in ["top", "left", "bottom", "right"]:
                    element = OxmlElement("w:" + side)
                    element.set(qn("w:w"), "0")
                    element.set(qn("w:type"), "dxa")
                    margins.append(element)
                cell._tc.get_or_add_tcPr().append(margins)
                p = cell.paragraphs[0]
                p.style = "Normal"
                p.paragraph_format.line_spacing = 2
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.keep_with_next = False
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if index else WD_ALIGN_PARAGRAPH.LEFT
                run = p.add_run(text)
                run.font.name, run.font.size = "Times New Roman", Pt(12)
                run.font.color.rgb = RGBColor(0, 0, 0)
        if after is not None:
            after.addnext(t._tbl)
        return t

    def finish(self, path):
        for section in self.doc.sections:
            section.top_margin = section.bottom_margin = Inches(1)
            section.left_margin = section.right_margin = Inches(1)
            section.header.is_linked_to_previous = False
            p = section.header.paragraphs[0]
            p.clear()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1
            run = p.add_run("BHARAT LEGAL AI")
            run.font.name, run.font.size = "Times New Roman", Pt(10)
            run.font.color.rgb = RGBColor(0, 0, 0)
        update = self.doc.settings.element.find(qn("w:updateFields"))
        if update is None:
            update = OxmlElement("w:updateFields")
            self.doc.settings.element.append(update)
        update.set(qn("w:val"), "true")
        self.doc.save(path)
        return _preserve_template_parts(path)


def build_college_report(draft=False, page_map=None, repository_url=None, verified_gui_screenshots=False, details=None):
    details = details or {}
    student_name = details.get("student_name") or "______________________________"
    enrollment_number = details.get("enrollment_number") or "______________________________"
    guide_name = details.get("guide_name") or "______________________________"
    guide_designation = details.get("guide_designation") or "______________________________"
    guide_institution = details.get("guide_institution") or "Amity University Online"
    repository_url = repository_url or details.get("repository_url")
    content = read_json("output/report/college_content.json")
    checks_path = ROOT / "reports/application/automated_checks.json"
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else None
    if not draft and (checks is None or not checks.get("passed")):
        raise ValueError("A passed migrated-application evidence report is required")
    create_figures()
    w = CollegeWriter(page_map)
    d = w.doc
    d.core_properties.author = details.get("student_name") or ""
    d.element.body.insert(0, deepcopy(w.patterns["logo"]))
    p = w.p("AMITY UNIVERSITY ONLINE NOIDA UTTAR PRADESH")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].bold = True
    p.runs[0].font.size = Pt(16)
    p.paragraph_format.space_before = Pt(12)
    p = w.p("In partial fulfillment of the requirements for the degree of Master of Computer Applications")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    p = w.p(content["title"])
    p.style = "Title"
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(14)
    p.runs[0].bold = True
    p.paragraph_format.space_before = Pt(18)
    for text in ["Guide details", "Name  " + guide_name, "Designation  " + guide_designation,
                 "Submitted by", "Student name  " + student_name, "Enrollment number  " + enrollment_number, "November 2026"]:
        p = w.p(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    w.page("ABSTRACT")
    for text in content["abstract"]:
        w.p(text)
    if w.keyword_pattern is not None:
        keyword = deepcopy(w.keyword_pattern)
        control_nodes = list(keyword.iter(qn("w:sdt")))
        for node, value in zip(control_nodes, ["Keywords:", "Indian consumer judgments; rhetorical roles; source evidence; local retrieval; document intelligence."]):
            text_nodes = list(node.iter(qn("w:t")))
            if text_nodes:
                text_nodes[0].text = value
                for text_node in text_nodes[1:]:
                    text_node.text = ""
        d.element.body.insert(len(d.element.body) - 1, keyword)
    else:
        w.p("Keywords: Indian consumer judgments; rhetorical roles; source evidence; local retrieval; document intelligence.")
    w.page("CERTIFICATE")
    w.p("Unsigned form for completion and signature by the actual project guide.")
    w.p("This is to certify that " + student_name + " of Amity University Online has carried out the project work presented in this report entitled " + content["title"] + " for the degree of Master of Computer Applications under my guidance. The project report embodies results of original work and studies carried out by the student. Certified further that, to the best of my knowledge, the work reported herein does not form the basis for the award of another degree to the candidate or any other person from this or another university or institution.")
    for text in ["Guide signature  _____________________", "Guide name  " + guide_name, "Designation  " + guide_designation, "Date and place  ______________________"]:
        w.p(text)
    w.page("DECLARATION")
    w.p("Unsigned form for the student's review, completion and signature.")
    w.p("I, " + student_name + ", a student pursuing the Master of Computer Applications at Amity University Online, declare that the project entitled " + content["title"] + " has been prepared during the academic year __________ under the guidance of " + guide_name + ", " + guide_designation + ", " + guide_institution + ". I affirm that the submitted project is original bona fide work and has not been submitted previously for another degree. I have reviewed the implementation, sources, results and references and accept responsibility for the statements in the submitted report.")
    for text in ["Student signature  ____________________", "Student name  " + student_name, "Enrollment number  " + enrollment_number, "Date and place  ______________________"]:
        w.p(text)
    w.page("TABLE OF CONTENTS")
    chapters = ["CHAPTER 1 INTRODUCTION", "CHAPTER 2 REVIEW OF LITERATURE",
                "CHAPTER 3 RESEARCH OBJECTIVES AND METHODOLOGY", "CHAPTER 4 DATA ANALYSIS RESULTS AND INTERPRETATION",
                "CHAPTER 5 FINDINGS AND CONCLUSION", "CHAPTER 6 RECOMMENDATIONS AND LIMITATIONS",
                "REFERENCES", "APPENDIX A IMPLEMENTATION AND REPRODUCTION", "APPENDIX B SEMANTIC SCENARIO SEARCH EXTENSION"]
    w.navigation_table([(title, (page_map or {}).get(title, "00")) for title in chapters])
    w.page("LIST OF TABLES")
    w.p("The tables present the author's analysis of cited research and saved project artifacts. Sources and assessment limits are identified in the surrounding text.")
    table_list_marker = d.paragraphs[-1]._p
    w.page("LIST OF FIGURES")
    figure_list_marker = d.paragraphs[-1]._p
    # Keep the reference's real Letter-front/A4-body section boundary.
    d.element.body.insert(len(d.element.body) - 1, deepcopy(w.patterns["section"]))
    # The retained next-page section break already starts the body on a new page.
    w.p(chapters[0], "chapter")
    w.note("1 Problem and scope", "Problem statement and scope")
    w.blocks(content["introduction_extensions"])
    w.note("3 Users and requirements", "Users and observable requirements")
    w.chapter(chapters[1])
    w.note("2 Related work and design rationale", "Foundations of the research design")
    w.blocks(content["literature_extensions"])
    w.table("Comparison of relevant research and technical foundations", ["Source", "Contribution", "Use and boundary in this project"], [
        ("Bhattacharya et al. (2019)", "Rhetorical roles in Indian Supreme Court judgments", "Supports the task framing; its neural experiment is not reproduced here"),
        ("Kalamkar et al. (2022)", "Corpus for structuring legal documents", "Provides BUILD context; local release and split counts are separately audited"),
        ("Malik et al. (2022)", "Semantic segmentation with 13 roles", "Motivates document functions and context; benchmark settings differ"),
        ("T.Y.S.S. et al. (2024)", "Analogous instances for role labeling", "Shows a contextual research direction; this project does not implement its embedding methods"),
        ("Nigam et al. (2025)", "LegalSeg with seven roles and a larger corpus", "Potential future resource; not merged with the current 13-role experiment"),
        ("OpenNyAI author release", "Role definitions and source terms", "Supervised data provenance; original and publisher license statements remain distinct"),
        ("SQLite FTS5 documentation", "Token matching and BM25", "Immutable evidence retrieval; does not establish legal relevance"),
        ("scikit-learn documentation", "Sparse vectors and linear classification", "CPU implementation primitives; actual results come from saved local experiments")])
    w.p("Bhattacharya et al. (2019) study sentence roles in 50 Indian Supreme Court documents. T.Y.S.S. et al. (2024) investigate semantically analogous instances for role labeling. Nigam et al. (2025) introduce LegalSeg with seven roles and over 7,000 documents. These studies identify useful directions, but their label sets, data and methods do not form a directly comparable leaderboard for the present sparse 13-role model.")
    w.chapter(chapters[2])
    w.p("Research objectives", "sub")
    for text in ["Preserve every manifested source and reproduce quotations through exact page and document coordinates.",
                 "Train, select and preserve a CPU rhetorical-role classifier with training-only fitting and recorded evaluation boundaries.",
                 "Implement persistent issue search, source reading, case comparison, corrections, notes and evidence export.",
                 "Measure known-target retrieval behavior with frozen development and evaluation questions.",
                 "Report implementation failures, source limitations and unresolved independent-validation requirements."]:
        p = w.p(text)
        p.style = "List Paragraph"
        p.paragraph_format.left_indent = Inches(.25)
        p.text = "• " + text
    for block in content["methods_extensions"][:2]:
        w.blocks([block])
    for name, title in [("4 Reference collection", "Data types sample size and source selection"),
                        ("5 Provenance and reuse", "Source rights and provenance records"),
                        ("7 Extraction and source mapping", "Page extraction and evidence regions"),
                        ("8 Supervised training data", "Training preparation and annotation quality"),
                        ("9 Classification method", "Model and decoding method")]:
        w.note(name, title)
    w.blocks(content["methods_extensions"][2:])
    w.blocks(content["engineering_extensions"])
    w.p("The original keyword retrieval method and its frozen measurements are retained below. A later experimental semantic scenario-search mode addresses everyday phrasing through a separately pretrained encoder. Appendix B records that extension, its actual functional checks and its continuing relevance limitations; none of the keyword scores is reassigned to the semantic method.")
    w.section("Replacement full stack component responsibilities", [
        "The React interface is built from components and routes under Website/frontend/src/main.jsx, with Tailwind integrated through the Vite build. Express serves the compiled application and owns the browser-facing API on loopback port 3000; its source is under Website/backend. The local Python service remains available on port 8000 for immutable source reads, the saved role model, the SQLite FTS5 evidence index and packet rendering. MongoDB is the authoritative mutable website store for workspaces, pins and corrections. The report does not describe MongoDB as the engine of the read-only FTS5 index.",
        "The Express gateway validates passage identifiers and expected request fields, limits JSON bodies, restricts its configured evidence-service host to loopback and applies Helmet response headers. Its content-security policy permits same-origin scripts and requests and blocks object embedding. These are concrete local controls, not proof of a hardened public service. Accounts, authentication and a multi-user authorization policy are outside the current implementation.",
        "The Mongo workspace stores a default packet title and notes. Pins preserve the original evidence snapshot, and corrections are stored separately with edit history. Responses overlay Mongo corrections on the original Python prediction. Legacy corrections in the Python SQLite workspace are deliberately ignored by the new gateway so that two different stores do not compete to define the user's current edits. Clearing a Mongo correction restores the original prediction while retaining the history entry.",
        "Search requests normally forward to the local evidence service. For an effective-role filter, the gateway obtains the relevant result set, overlays Mongo corrections and filters the effective role before pagination. Case comparison uses the same override semantics. This makes a user's reviewed role visible consistently rather than applying the correction only in one screen. A bounded pagination cap requires a broad query to be narrowed rather than silently returning an incomplete role-filtered set.",
        "Export illustrates the service boundary. Express loads the Mongo workspace and sends the selected passage identifiers and correction status to a stateless Python renderer. Python resolves source quotations from its own immutable corpus rather than trusting client-supplied quote text. The returned HTML or PDF is delivered through the browser-facing gateway. This retains source identity while keeping the mutable workspace in MongoDB, and it allows integration tests to confirm that the gateway does not write into the earlier SQLite workspace.",
        "The launcher checks readiness before starting services. It reuses healthy loopback services and tracks only processes it starts, so its shutdown does not terminate unrelated existing processes. MongoDB uses a dedicated Linux filesystem directory because WiredTiger could not open its files on the project's NTFS mount. Datasets, models and the rebuildable evidence index remain on the project drive. The data path and available-space check are operational requirements to document, rather than evidence that the project needs a larger ML model."])
    w.figure("Verified logical component boundaries", OUT / "figures/architecture.png", "Author-created diagram of the implemented React Express MongoDB and Python system. SQLite remains the immutable evidence search index.")
    w.figure("Evidence and mutable research records", OUT / "figures/database.png", "Author-created logical data model. The top row represents immutable Python evidence records; the bottom row represents Mongo workspace pins and corrections, not one shared database schema.")
    w.chapter(chapters[3])
    w.note("10 Experiment design and results", "Bounded classifier experiments")
    w.note("11 Interpretation of model performance", "Benchmark results and their interpretation")
    w.blocks(content["results_extensions"][:3])
    w.p("Retrieval measurements and implementation version", "sub")
    w.p("The original development_v1 and evaluation_v1 reports measured the Python evidence API at http://127.0.0.1:8000. That read-only ranking remains part of the replacement system, but its recorded latency excludes the additional Express transport. Repeating its frozen questions through the gateway is a transport-regression check, not a newly untouched relevance test. The following original figures retain their developer-curated known-target interpretation.")
    w.note("18 Retrieval evaluation")
    w.blocks(content["results_extensions"][3:])
    repeated = ROOT / "reports/retrieval/express_transport_regression_v1.json"
    if repeated.exists():
        r = json.loads(repeated.read_text())
        rows = []
        for split, value in r.get("summary_by_split", {}).items():
            m = value["overall"]
            rows.append((split, m["queries"], f4(m["known_target_case_hit_at_5"]), f4(m["known_target_case_mrr_at_5"]), m["errors"]))
        if rows:
            w.table("Repeated gateway transport check on the already inspected frozen questions", ["Split", "Queries", "Hit at 5", "MRR at 5", "Errors"], rows)
            w.p("This repeated run is recorded separately from the original evaluation. Its purpose is to check the Express transport and the preserved ranking contract. The questions and expected cases had already been inspected, so the repetition adds integration evidence rather than independent legal relevance evidence.")
            m = r["summary_by_split"]["evaluation"]["overall"]
            w.p(f"Through the Express gateway at {r['base_url']}, the repeated evaluation queries had median complete HTTP latency {m['latency_median_seconds']:.3f} seconds and nearest-rank 95th percentile {m['latency_p95_seconds']:.3f} seconds. The scope includes result pagination and JSON parsing. These later timings are descriptive and should not be interpreted as a controlled speed improvement over the earlier run; service and cache conditions were not held fixed for that comparison.")
            w.table("Repeated evaluation results by category with five queries per category", ["Category", "Hit at 5", "MRR at 5"],
                    [(name.replace("_", " "), f4(value["known_target_case_hit_at_5"]), f4(value["known_target_case_mrr_at_5"]))
                     for name, value in r["summary_by_split"]["evaluation"]["by_category"].items()])
    w.note("19 Verification and limitations", "Verification layers")
    if checks:
        w.table("Recorded migrated application checks", ["Check", "Observed result"], [
            ("Python software tests", str(checks["python_tests"]["tests_run"]) + " passed"),
            ("Node gateway and real-service tests", str(checks["node_tests"]["passed"]) + " passed; " + str(checks["node_tests"]["skipped"]) + " skipped"),
            ("Evidence index", "55 documents; 3,360 passages; 2,601 predictions"),
            ("Nonjudgment predictions", str(checks["evidence_index"]["nonjudgment_predictions"])),
            ("SQLite integrity", checks["evidence_index"]["integrity_check"]),
            ("Live gateway", "Express with MongoDB; loopback health ready"),
            ("Model verification", "Passed without fitting new models or recomputing BUILD test predictions")])
        w.p("The automated report records 45 Python tests and eight Node tests, including a real isolated MongoDB and Python export-bridge test. It reports no skipped Node tests. Saved-model verification confirms the frozen model and inference code, and the evidence index contains no predictions for nonjudgment material. These results are software and artifact checks. They do not constitute an independent legal-reader study or an assessment of consumer-domain role accuracy.")
    frontend_check_path = ROOT / "reports/application/frontend_checks.json"
    if frontend_check_path.exists():
        front = json.loads(frontend_check_path.read_text())
        w.p(f"The frontend state checks record {front['tests_passed']} passing tests and {front['tests_failed']} failures. They exercise persistence of an in-flight draft across subscriber removal and remount, serialized saves without a false saved status from an older response, and retention and retry of a failed latest save. These checks address a concrete research-workspace problem: navigation or overlapping requests must not silently lose a note or report that an older value is the latest saved draft.")
    browser_path = ROOT / "reports/application/browser_qa.json"
    if browser_path.exists():
        browser = json.loads(browser_path.read_text())
        passed = sum(item["passed"] for item in browser["checks"])
        w.p(f"The saved developer-operated browser record contains {passed} successful observations across {len(browser['checks'])} checks on the actual React website. It covers issue search, physical-page source reading and highlighting, role correction and restoration, original PDF navigation, comparison, pin and note persistence, rapid navigation, a real PDF download, combined filters, empty results, query clearing, title filtering and displayed model methods. Two of these observations use a 390-pixel viewport: the library and packet show no horizontal overflow, and the mobile menu hides after navigation. This is bounded functional and responsive inspection, not a claim of complete accessibility conformance or representative participant usability.")
    restart_path = ROOT / "reports/application/restart_rehearsal.json"
    if restart_path.exists():
        restart = json.loads(restart_path.read_text())
        if not restart["workspace_identical"]:
            raise ValueError("The recorded cold-restart rehearsal did not preserve the workspace")
        w.p(f"A separate cold-restart rehearsal stopped the owning launcher, verified that all three service ports and processes had stopped, and restarted the stack with npm start. The complete workspace response had the same SHA-256 before and after restart, with {restart['pins_after_restart']} saved passages retained. The record also reports a ready gateway and no model retraining. This directly exercises the local persistence boundary; it does not establish backup recovery after disk failure or multi-user concurrent operation.")
    for name, title in [("13 Research home", "Research home and task entry"), ("14 Issue search", "Search results and filters"),
                        ("15 Judgment reader", "Reader and original source navigation"),
                        ("16 Comparison and corrections", "Comparison review and persistent edits"),
                        ("17 Research packet", "Packet creation and source export")]:
        w.note(name, title)
        if verified_gui_screenshots:
            screen_name = {"13 Research home": "home", "14 Issue search": "search", "15 Judgment reader": "reader",
                           "16 Comparison and corrections": "comparison", "17 Research packet": "packet"}[name]
            screen = ROOT / f"output/screenshots/{screen_name}.jpg"
            if not screen.exists():
                raise ValueError(f"Verified replacement GUI screenshot missing: {screen}")
            w.figure(title, screen, "React interface captured from the running local application. Source: project browser inspection.")
    if verified_gui_screenshots:
        w.p("The figures show the replacement React interface. Developer-operated browser inspection checks the demonstrated workflow; it is distinct from an independent participant usability study. Source reading, correction and reset, persistence, comparison and export are reviewed against actual local evidence and storage.")
    else:
        w.p("GUI screenshot capture pending: browser capture service failed. Developer-operated browser actions and DOM inspection can verify functionality, but they do not provide a captured image of the replacement interface. Earlier prototype images are not reproduced as evidence of the React website. Independent participant testing also remains pending.")
    packet_png = ROOT / "tmp/pdfs/packet/page-1.png"
    if packet_png.exists():
        w.doc.add_page_break()
        w.p("Actual exported packet output", "sub")
        output_image = OUT / "figures/actual_packet_output.jpg"
        im = Image.open(packet_png).convert("RGB")
        im.thumbnail((1000, 1400))
        im.save(output_image, quality=82, optimize=True)
        w.figure("First page of the actual exported research packet", output_image,
                 "Output from the running application, not a GUI screenshot. The original two-page PDF is output/demo/consumer-research-packet.pdf; source quotations remain available there at full size.", width=4.5)
    w.chapter(chapters[4])
    for text in content["conclusion_extensions"]:
        w.p(text)
    w.section("Implications for technical practice", [
        "A useful document-intelligence application can be built around modest local models when source identity, contracts and persistence are treated as first-class requirements. The model and the website contribute different things: the classifier proposes structure, while the application makes evidence retrievable and reviewable. The recorded results support that implemented workflow within the bounded collection. They do not establish a replacement for professional legal research or a universal legal assistant.",
        "The project also demonstrates why reporting qualifications belong close to a result. The selected model's development score supports a selection decision; grouped cross-validation supports an internal robustness claim; reused-test results remain exploratory; developer-curated retrieval checks support a known-target functional claim. Maintaining these distinctions makes the report more useful to an evaluator than a single aggregated percentage that mixes unrelated tasks.",
        ("The immediate handoff priorities are to retain the verified artifacts, complete authentic submission information and rehearse the local demonstration. The signed guide certificate, student declaration, guide resume and plagiarism report must come from the appropriate people and processes. A technically complete report with unfilled authentic forms is not represented as a fully submission-ready package."
         if verified_gui_screenshots else "The immediate handoff priorities are to retain the verified artifacts, complete authentic submission information, obtain usable replacement-interface captures when the capture path is restored, and rehearse the local demonstration. The signed guide certificate, student declaration, guide resume and plagiarism report must come from the appropriate people and processes. A technically complete report with unfilled authentic forms is not represented as a fully submission-ready package.")])
    w.chapter(chapters[5])
    w.p("Recommendations", "sub")
    for number, text in enumerate(content["recommendations"], 1):
        w.p(f"{number}. {text}")
    w.p("Limitations of the study", "sub")
    for number, text in enumerate(content["limitations"], 1):
        w.p(f"{number}. {text}")
    w.p("The recommendations follow from these particular source, modeling, retrieval and deployment limits. They are directions for further work rather than claims that the present project already supplies current-law coverage, independent relevance judgments or a validated public service.")
    w.chapter("REFERENCES")
    references = [
        ("Bhattacharya, P., Paul, S., Ghosh, K., Ghosh, S., & Wyner, A. (2019). Identification of rhetorical roles of sentences in Indian legal judgments [Preprint]. arXiv.", "https://doi.org/10.48550/arXiv.1911.05405"),
        ("Dattam Labs. (n.d.). Indian Supreme Court judgments [Data set]. Registry of Open Data on AWS.", "https://registry.opendata.aws/indian-supreme-court-judgments/"),
        ("FastAPI. (n.d.). FastAPI documentation.", "https://fastapi.tiangolo.com/"),
        ("Kalamkar, P., Tiwari, A., Agarwal, A., Karn, S., Gupta, S., Raghavan, V., & Modi, A. (2022). Corpus for automatic structuring of legal documents. In Proceedings of the 13th Language Resources and Evaluation Conference (pp. 4420-4429). European Language Resources Association.", "https://aclanthology.org/2022.lrec-1.470/"),
        ("Malik, V., Sanjay, R., Guha, S. K., Hazarika, A., Nigam, S. K., Bhattacharya, A., & Modi, A. (2022). Semantic segmentation of legal documents via rhetorical roles. In N. Aletras, I. Chalkidis, L. Barrett, C. Goanță, & D. Preoțiuc-Pietro (Eds.), Proceedings of the Natural Legal Language Processing Workshop 2022 (pp. 153-171). Association for Computational Linguistics.", "https://doi.org/10.18653/v1/2022.nllp-1.13"),
        ("Nigam, S. K., Dubey, T., Sharma, G., Shallum, N., Ghosh, K., & Bhattacharya, A. (2025). LegalSeg: Unlocking the structure of Indian legal judgments through rhetorical role classification. In Findings of the Association for Computational Linguistics: NAACL 2025 (pp. 1129-1144). Association for Computational Linguistics.", "https://doi.org/10.18653/v1/2025.findings-naacl.63"),
        ("OpenNyAI. (n.d.-a). BUILD benchmark for understanding Indian legal documents [Data set and release information].", "https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/"),
        ("OpenNyAI. (n.d.-b). InRhetoricalRoles [Data set]. Hugging Face.", "https://huggingface.co/datasets/opennyaiorg/InRhetoricalRoles"),
        ("Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (pp. 3982-3992). Association for Computational Linguistics.", "https://doi.org/10.18653/v1/D19-1410"),
        ("scikit-learn developers. (n.d.-a). LinearSVC. Scikit-learn 1.9.1 documentation.", "https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html"),
        ("scikit-learn developers. (n.d.-b). TfidfVectorizer. Scikit-learn 1.9.1 documentation.", "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html"),
        ("Sentence Transformers. (n.d.). all-MiniLM-L6-v2 [Model card and pretrained model]. Hugging Face.", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
        ("SQLite. (n.d.). FTS5 extension.", "https://sqlite.org/fts5.html"),
        ("T.Y.S.S., S., Sarwat, H., Abdou, A. M. A., & Grabmair, M. (2024). Mind your neighbours: Leveraging analogous instances for rhetorical role labeling for legal documents. In Proceedings of LREC-COLING 2024 (pp. 11296-11306). ELRA and ICCL.", "https://aclanthology.org/2024.lrec-main.987/"),
        ("The Consumer Protection Act, 1986, No. 68 of 1986 (India).", "https://haryanafood.gov.in/document/the-consumer-protection-act-1986/"),
        ("The Consumer Protection Act, 2019, No. 35 of 2019 (India).", "https://www.indiacode.nic.in/indiacode/handle/123456789/15256"),
        ("The Real Estate (Regulation and Development) Act, 2016, No. 16 of 2016 (India).", "https://housing.maharashtra.gov.in/en/document/the-real-estate-regulation-and-development-act-2016/")]
    for text, url in references:
        p = w.p(text)
        # Preserve official work titles, including published British spellings.
        p.text = text
        italic_titles = ["Identification of rhetorical roles of sentences in Indian legal judgments", "Indian Supreme Court judgments",
                         "FastAPI documentation", "Proceedings of the 13th Language Resources and Evaluation Conference",
                         "Proceedings of the Natural Legal Language Processing Workshop 2022",
                         "Findings of the Association for Computational Linguistics: NAACL 2025",
                         "BUILD benchmark for understanding Indian legal documents", "InRhetoricalRoles", "LinearSVC",
                         "TfidfVectorizer", "FTS5 extension", "Proceedings of LREC-COLING 2024", "all-MiniLM-L6-v2",
                         "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing"]
        italic_title = next((title for title in italic_titles if title in text), None)
        if italic_title:
            start = text.index(italic_title)
            p.clear()
            p.add_run(text[:start])
            p.add_run(italic_title).italic = True
            p.add_run(text[start + len(italic_title):])
        p.paragraph_format.left_indent = Inches(.5)
        p.paragraph_format.first_line_indent = Inches(-.5)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_together = True
        hyperlink(p, " " + url, url)
    w.chapter("APPENDIX A IMPLEMENTATION AND REPRODUCTION")
    w.section("Implementation access and authentic submission items", [
        "Implementation repository URL: " + (repository_url or "to be supplied by the student before submission; no repository URL is invented."),
        "The local project contains the source implementation, saved model registry, source manifests, processing scripts and machine-readable reports. The student has created the repository named above. Publication of the intended implementation and evaluator access must be verified before submission; naming an existing repository does not itself establish that the code has been uploaded. A local path is not described as a public repository. Publication and data redistribution must respect the recorded source terms.",
        "The guide's resume, signed supervision certificate, student-signed originality declaration and genuine plagiarism report are separate required submission evidence. Identity details supplied by the student and the guide's verified public designation are populated in the unsigned forms. Signature, academic-year and date/place slots require authentic completion. No originality percentage has been measured by this report builder. The report and all written viva answers must be submitted through the college process."])
    w.table("Reproduction commands for the actual system", ["Task", "Command or location"], [
        ("Verify saved ML artifact", ".venv/bin/python scripts/verify_training_run.py"),
        ("Extract sources intentionally", ".venv/bin/python scripts/build_corpus.py"),
        ("Build evidence index", ".venv/bin/python scripts/build_index.py"),
        ("Build React assets", "npm run build"), ("Start local services", "npm start"),
        ("Website", "http://127.0.0.1:3000"), ("Python service", "http://127.0.0.1:8000"),
        ("Mongo website storage", "/home/arjun/.local/share/bharat-legal-ai/mongodb on this machine"),
        ("Final saved software checks", "reports/application/automated_checks.json")])
    w.p("The launcher requires a compatible Linux filesystem for MongoDB WiredTiger and checks available space. It supports a configurable Mongo data directory rather than moving model or PDF data into the Linux home filesystem. The recorded location describes this machine and is not a universal installation path. The project drive retains the larger source, model and index artifacts.")
    w.p("A clean launch check in the saved application report reused services that were already healthy. This establishes that the launcher does not unnecessarily stop those services; it is not proof that every possible fresh installation state has been tested. Dependency installation and filesystem prerequisites remain part of a reproducible setup.")
    w.section("Actual source excerpt for page coordinate construction", [
        "The following function is copied verbatim from bharat_legal_ai/ingestion.py. It constructs page identifiers and offsets while preserving the exact page strings. The separate validate_document function checks that both the document and page coordinates reproduce each quotation, and that no non-whitespace source content is silently omitted."])
    source_code = (ROOT / "bharat_legal_ai/ingestion.py").read_text(encoding="utf-8")
    function = next(node for node in ast.parse(source_code).body if isinstance(node, ast.FunctionDef) and node.name == "assemble_pages")
    code = "\n".join(source_code.splitlines()[function.lineno - 1:function.end_lineno])
    for index, line in enumerate(code.splitlines()):
        p = w.p(line or " ")
        p.paragraph_format.left_indent = Inches(.25)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_with_next = index < len(code.splitlines()) - 1
    w.p("Source: project implementation, bharat_legal_ai/ingestion.py, assemble_pages. This code excerpt is not a replacement for its test results. Unicode offsets, blank pages, source failures and boundary cases are exercised by tests/test_ingestion.py.")
    w.section("Saved evidence for the report", [
        "The raw collection inventory is data/dataset_inventory.json. Corpus accounting and quality flags are in reports/ingestion/validation.json. Training split decisions are in reports/role_v2/data_audit.json. The candidate and metric summary is reports/role_v2/summary.json, while reports/role_v2/selection.json records the promoted model and frozen hashes. These files establish different facts and should not be combined into a single accuracy claim.",
        "Retrieval reports are retained under reports/retrieval. The original reports and repeated Express transport check identify their base URL, evaluator version, implementation hashes, query set and denominator. Application checks are in reports/application/automated_checks.json. Developer-operated browser observations are in reports/application/browser_qa.json; cold-restart persistence evidence is in reports/application/restart_rehearsal.json. These records do not describe a participant study. Exported demo material is retained under output/demo.",
        "Report generation reads the saved evidence and does not fit a classifier or recompute BUILD test predictions. It begins from the official college DOCX, retains the university image and preserve-only package material, applies the explicit written font and margin rules, and exports a matching PDF through the bundled renderer. Word and PDF layout are inspected separately from application functionality. The retained college source files remain unchanged."])
    scenario_path = ROOT / "reports/application/scenario_functional_v1.json"
    semantic_index_path = ROOT / "data/processed/semantic/index_manifest.json"
    if scenario_path.exists() and semantic_index_path.exists():
        scenario = json.loads(scenario_path.read_text())
        semantic_index = json.loads(semantic_index_path.read_text())
        w.chapter(chapters[8])
        w.section("Separate model tasks and the scenario workflow", [
            "A user-entered scenario exposed an important distinction in the original system. The project-trained role classifier predicts how a source passage functions, such as facts, an argument or the final order. It was not trained on pairs of personal legal questions and answers. The original issue box used FTS5 word matching. Successful classification training therefore did not establish that the box could understand a consumer's account or decide whether that person had a case.",
            "The extension adds a separate Scenario search mode backed by the publisher-pretrained all-MiniLM-L6-v2 English sentence encoder. Sentence embeddings allow texts to be compared by cosine similarity (Reimers & Gurevych, 2019). The selected model maps text to 384-dimensional vectors; its model card identifies an Apache 2.0 license and a usual 256-wordpiece input limit (Sentence Transformers, n.d.). The local implementation uses the pinned quantized AVX2 ONNX artifact, attention-mask mean pooling, L2 normalization and two CPU threads. The project did not fine-tune this encoder on Indian legal questions.",
            "Scenario search uses /api/scenario, while /api/search preserves the original keyword ranking. Source and query text are encoded locally, then original passages are ranked by the maximum cosine similarity across their token windows. Default retrieval uses judgment-body material; a statutory-reference filter explicitly searches saved statutes. Report headnotes are not relabeled as court reasoning. The response retains physical page, exact offsets, case identity and the original role prediction, with MongoDB review corrections applied consistently before effective-role filtering. It retrieves candidate evidence and does not generate an individualized legal opinion."])
        w.section("Index construction and observed checks", [
            f"The saved semantic index records {semantic_index['passages']:,} original passages represented by {semantic_index['windows']:,} vector windows. Of these passages, {semantic_index['multiwindow_passages']} require more than one window, with a maximum of {semantic_index['maximum_windows_per_passage']} windows per passage. The recorded number silently truncated is {semantic_index['silently_truncated_passages']}. Windowing respects the 256-token model limit with a stride of 192 and the required special tokens. Preparation took {semantic_index['seconds']:.3f} seconds in the recorded run. The vector file occupies 4,801,664 bytes, and the quantized model file occupies 23,046,789 bytes. This is index construction and inference using a pretrained encoder, not another classifier-training run.",
            "The separate functional receipt records six requests: housing, repeated vehicle repairs, an insurance-notice scenario, the user's kettle-warranty question, and two controls outside the intended subject area. Every returned quotation in these checks reproduced its saved source passage. Additional role/date filtering, statute-region behavior and unchanged workspace state passed. The checks establish those software properties; they do not label the ranked cases as legally correct answers or create an independent relevance benchmark.",
            "For the kettle question within the goods-and-warranty category, the first three distinct retrieved cases were Indochem Electronic, physical page 9; Maruti Udyog v. Susheel Kumar Gabgotra, page 6; and Laxmi Engineering Works, page 6. These are observed model results, not a manually substituted result list. The recorded warm request took 0.420 seconds. An earlier first housing request took 5.643 seconds while loading the model. These timings describe individual local requests and different cache conditions, not a controlled latency guarantee or a measurement of legal accuracy."])
        w.section("Interpretation and remaining validation", [
            "The controls expose a material limitation: cooking and child-custody questions also receive nearest passages from this bounded consumer corpus. A nearest vector always exists, and the current mode has no validated out-of-domain detector or calibrated abstention threshold. A similarity score is not a probability of legal applicability. The source reader, complete judgment and the distinction between an argument and a final ruling remain necessary. An unrelated or weakly related result must be rejected by the reader.",
            "All original keyword questions, ranking source and recorded Hit at 5 and MRR values remain unchanged. They measure the earlier lexical method and are not used as scores for the semantic extension. The six scenario examples are developer functional checks with no independent expert relevance labels. Reserved paraphrase queries, expert judgments, domain-transfer checks and an out-of-scope protocol should be established before reporting semantic-retrieval accuracy or claiming an improvement over BM25. The separate worked kettle example in docs/KETTLE_SCENARIO.md is authored research guidance and is not represented as a response generated by this application.",
            "Reproduction uses requirements-semantic.txt and scripts/prepare_semantic.py, followed by the normal React build and npm start commands. models/semantic/source_manifest.json records the pinned publisher revision and source hashes. data/processed/semantic/index_manifest.json records model, corpus and vector identities. reports/application/scenario_functional_v1.json retains the observed requests and software checks. Missing or stale semantic artifacts cause an explicit preparation error rather than silently presenting keyword results as semantic inference. Earlier GUI figures document the original verified React research workflow; this appendix records the later scenario-search extension."])
        revised_checks_path = ROOT / "reports/application/revision_2026_11_27.json"
        if revised_checks_path.exists():
            revised = json.loads(revised_checks_path.read_text())
            if not revised.get("passed"):
                raise ValueError("Revised implementation checks did not pass")
            w.p(f"The final revision check records {revised['python']['tests']} Python, {revised['express']['tests']} Express and {revised['frontend']['tests']} frontend-state tests, all {revised['total_tests']} passing. Chapter 4 retains earlier pre-extension counts. Added checks cover windowing, pooling, source/vector/tokenizer integrity, corpus compatibility, filters, preparation errors and gateway scenario responses. No rhetorical-classifier fitting or BUILD test recomputation was performed.")
        scenario_image = ROOT / "output/screenshots/scenario-kettle.jpg"
        if scenario_image.exists():
            w.figure("Actual semantic scenario search on the kettle example", scenario_image,
                     "Verified React capture after the semantic extension. The visible result is a model-ranked candidate passage, not a determination of the consumer's legal entitlement. The earlier figures show the original keyword workflow.", page_break_before=True)
    # Populate source-derived front-matter list slots with actual caption labels.
    for marker, items in [(table_list_marker, w.tables), (figure_list_marker, w.figures)]:
        w.navigation_table([(f"{label}  {title}", (page_map or {}).get(label, "00")) for label, title in items], after=marker)
    filename = "bharat_legal_ai_college_report" + ("_draft" if draft else "") + ".docx"
    path = OUT / filename
    preserved = w.finish(path)
    visible_text = "\n".join(p.text for p in d.paragraphs)
    table_text = "\n".join(cell.text for t in d.tables for row in t.rows for cell in row.cells)
    words = len((visible_text + "\n" + table_text).split())
    abstract_words = sum(len(t.split()) for t in content["abstract"])
    evidence = {"status": "technical_draft_authentic_submission_items_pending", "word_count": words,
                "abstract_words": abstract_words, "title_words": len(content["title"].split()),
                "recommendations": len(content["recommendations"]), "limitations": len(content["limitations"]),
                "docx": str(path.relative_to(ROOT)), "source_template_sha256": REFERENCE_SHA,
                "preserve_only_parts_verified": preserved, "template_sections": len(d.sections),
                "gui_capture_status": "Verified replacement React screenshots included" if verified_gui_screenshots else "GUI screenshot capture pending: browser capture service failed",
                "old_gui_images_included": False, "submission_ready": False,
                "identity_fields_populated": {key: bool(details.get(key)) for key in ["student_name", "enrollment_number", "guide_name", "guide_designation"]},
                "submission_pending": (["Student identity and enrollment"] if not (details.get("student_name") and details.get("enrollment_number")) else [])
                                      + (["Actual guide details"] if not (details.get("guide_name") and details.get("guide_designation")) else [])
                                      + ["Guide resume accepted by college", "Authentic signatures and form dates", "Genuine plagiarism report"]
                                      + (["Implementation upload and evaluator access check"] if repository_url else ["Evaluator-accessible implementation URL"]),
                "tables": w.tables, "figures": w.figures, "chapter_titles": chapters,
                "application_evidence_sha256": file_hash(checks_path) if checks else None,
                "source_report_sha256": {relative: file_hash(ROOT / relative) for relative in [
                    "output/report/college_content.json", "output/report/prototype_notes.json",
                    "reports/role_v2/summary.json", "reports/role_v2/selection.json", "reports/role_v2/data_audit.json",
                    "reports/ingestion/validation.json", "models/current_model.json",
                    "reports/retrieval/development_v1.json", "reports/retrieval/evaluation_v1.json",
                    "reports/retrieval/express_transport_regression_v1.json", "reports/application/frontend_checks.json",
                    "reports/application/transport_comparison.json", "reports/application/browser_qa.json",
                    "reports/application/restart_rehearsal.json", "reports/application/scenario_functional_v1.json",
                    "models/semantic/source_manifest.json", "data/processed/semantic/index_manifest.json",
                    "reports/application/revision_2026_11_27.json"] if (ROOT / relative).exists()},
                "builder_sha256": file_hash(__file__),
                "gui_screenshot_hashes": {name: file_hash(ROOT / f"output/screenshots/{name}.jpg")
                                          for name in ["home", "search", "reader", "comparison", "packet", "scenario-kettle"]
                                          if (ROOT / f"output/screenshots/{name}.jpg").exists()} if verified_gui_screenshots else {},
                "college_overrides": ["One-inch margins in both source sections", "12-point double-spaced main text",
                                      "Running head on every page", "Consistent Chapter 6 numbering"]}
    (OUT / "college_report_build.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if not 500 <= abstract_words <= 1000 or evidence["title_words"] > 12:
        raise ValueError("College abstract or title length requirement failed")
    if not draft and not 15000 <= words <= 20000:
        raise ValueError(f"College complete report length requirement failed: {words} words")
    return path, evidence


def report_page_map(pdf, evidence):
    pages = [" ".join((page.extract_text() or "").split()) for page in PdfReader(pdf).pages]
    result = {}
    for title in evidence["chapter_titles"]:
        for number, text in enumerate(pages, 1):
            body = text.strip()
            for _ in range(3):
                body = body.removeprefix("BHARAT LEGAL AI").strip()
                body = re.sub(r"^\d{1,3}\s+", "", body).strip()
            if body.startswith(title):
                result[title] = number
                break
    first_chapter = result.get("CHAPTER 1 INTRODUCTION", len(pages) + 1)
    for label, title in evidence["tables"] + evidence["figures"]:
        needle = " ".join((label + " " + title).split())
        for number, text in enumerate(pages, 1):
            if number >= first_chapter and needle in text:
                result[label] = number
                break
    missing = [title for title in evidence["chapter_titles"] if title not in result]
    missing += [label for label, title in evidence["tables"] + evidence["figures"] if label not in result]
    if missing:
        raise ValueError(f"Could not locate report headings/captions in rendered PDF: {missing}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--renderer", type=Path, default=RENDERER)
    parser.add_argument("--repository-url", help="Actual evaluator-accessible URL, if supplied")
    parser.add_argument("--details-json", type=Path, default=ROOT / ".local/report_details.json",
                        help="Local identity configuration; keep this file and personal report outputs out of public source control")
    parser.add_argument("--verified-gui-screenshots", action="store_true", help="Only after the five images are verified captures of the replacement interface")
    args = parser.parse_args()
    details = json.loads(args.details_json.read_text(encoding="utf-8")) if args.details_json.exists() else {}
    path, evidence = build_college_report(args.draft, repository_url=args.repository_url,
                                         verified_gui_screenshots=args.verified_gui_screenshots, details=details)
    if not args.no_render:
        env = dict(os.environ)
        env["TMPDIR"] = str((QA / "runtime-tmp").resolve())
        Path(env["TMPDIR"]).mkdir(exist_ok=True)
        page_map = {}
        for iteration in range(1, 4):
            render_dir = Path(tempfile.mkdtemp(prefix=f"college-pass-{iteration}-", dir=QA))
            subprocess.run([sys.executable, str(args.renderer), str(path), "--output_dir", str(render_dir),
                            "--emit_pdf", "--width", "1200", "--height", "1700"], check=True, env=env)
            measured = report_page_map(render_dir / (path.stem + ".pdf"), evidence)
            if measured == page_map:
                break
            if iteration == 3:
                raise ValueError("Report contents/caption pagination did not stabilize in three passes")
            page_map = measured
            path, evidence = build_college_report(args.draft, page_map, args.repository_url,
                                                  args.verified_gui_screenshots, details)
        pdf = OUT / f"{path.stem}.pdf"
        shutil.copy2(render_dir / pdf.name, pdf)
        evidence.update(pdf=str(pdf.relative_to(ROOT)), rendered_pages=len(list(render_dir.glob("page-*.png"))),
                        status="rendered_pending_visual_review")
        evidence["pdf_bytes"] = pdf.stat().st_size
        evidence["pdf_below_2mb"] = pdf.stat().st_size <= 2000000
        evidence["page_map"] = measured
        evidence["introduction_pages"] = measured["CHAPTER 2 REVIEW OF LITERATURE"] - measured["CHAPTER 1 INTRODUCTION"]
        evidence["render_directory"] = str(render_dir.relative_to(ROOT))
        (OUT / "college_report_build.json").write_text(json.dumps(evidence, indent=2) + "\n")
        if not args.draft and (not evidence["pdf_below_2mb"] or evidence["introduction_pages"] < 5):
            raise ValueError("Rendered college PDF size or introduction length requirement failed")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
