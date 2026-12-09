"""Loopback research API for source-linked consumer-dispute evidence."""

import html
import io
import json
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from urllib.parse import urldefrag, urlparse

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .database import CATEGORIES, DEFAULT_DATABASE, ROLES, ROOT, ResearchStore, now, sha256
from .search import search_passages
from .semantic import SemanticSearch
from .answers import AnswerUnavailable, LocalAnswerModel, choose_evidence, citation_check, build_messages
from .grounded_protocol import DraftProtocolError, PROTOCOL, render_draft, response_schema
from . import qwen_preview
from . import qwen_selection_v3_service
from .streaming import with_heartbeats


class ModelManager:
    """Read the local registry and deserialize its verified artifact at most once."""
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self._model = None
        self._loaded_sha = None

    def registry(self):
        path = self.root / "models/current_model.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def info(self):
        registry = self.registry()
        return {"name": registry.get("experiment", "unavailable"), "available": bool(registry),
                "dev_macro_f1": registry.get("development_macro_f1"),
                "dev_accuracy": registry.get("development_accuracy"),
                "sha256": registry.get("sha256"), "configuration": registry.get("configuration"),
                "evaluation_scope": registry.get("evaluation_scope")}

    def load(self):
        registry = self.registry()
        if not registry:
            raise ValueError("The trained-model registry is missing")
        path = (self.root / registry["model_path"]).resolve()
        if not path.is_relative_to((self.root / "models").resolve()):
            raise ValueError("Model registry path is outside the local model directory")
        if sha256(path.read_bytes()) != registry["sha256"]:
            raise ValueError("Registered model checksum does not match")
        selection = json.loads((self.root / registry["selection_report"]).read_text())
        for relative, expected in selection.get("code_sha256", {}).items():
            if sha256((self.root / relative).read_bytes()) != expected:
                raise ValueError(f"Frozen inference code changed: {relative}")
        if self._model is None or self._loaded_sha != registry["sha256"]:
            import joblib
            self._model = joblib.load(path)
            self._loaded_sha = registry["sha256"]
        return self._model


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PinBody(StrictBody):
    passage_id: str = Field(min_length=1, max_length=160)


class WorkspaceBody(StrictBody):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    notes: str | None = Field(default=None, max_length=100000)


class CorrectionBody(PinBody):
    role: str | None = Field(default=None, max_length=40)


class AnswerBody(StrictBody):
    question: str = Field(min_length=3, max_length=2000)
    category: str | None = None
    date_from: date | None = None
    date_to: date | None = None


class RenderPinBody(PinBody):
    corrected_role: str | None = Field(default=None, max_length=40)


class RenderPacketBody(StrictBody):
    """Identifiers only: quotation text is always resolved from the corpus."""
    title: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=100000)
    pins: list[RenderPinBody] = Field(default_factory=list, max_length=200)


def checked_category(value):
    if value and value not in CATEGORIES:
        raise HTTPException(422, "Unknown corpus category")
    return value or None


def checked_role(value):
    if value and value not in ROLES:
        raise HTTPException(422, "Unknown rhetorical role")
    return value or None


def source_url(document):
    value = document.get("download_url") or document.get("source_url") or ""
    return value if urlparse(value).scheme in ("https", "http") else ""


def source_page_url(document, page):
    value = source_url(document)
    return urldefrag(value)[0] + f"#page={page}" if value else ""


def packet_html(workspace):
    escape = html.escape
    pieces = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Research packet</title>",
              "<style>body{max-width:850px;margin:40px auto;padding:0 28px;font:16px/1.6 Georgia,serif;color:#172b3a}h1,h2{font-family:Arial,sans-serif}article{break-inside:avoid;margin:32px 0}blockquote{border-left:3px solid #147d70;padding:12px 20px;margin:16px 0;background:#f4f8f8;white-space:pre-wrap}.notes{white-space:pre-wrap}.meta,footer{font:13px/1.5 Arial,sans-serif;color:#526675}a{overflow-wrap:anywhere}@media print{body{margin:0;max-width:none}}</style>",
              f"<h1>{escape(workspace['title'])}</h1>",
              f"<p class='meta'>Bharat Legal AI research packet · generated {escape(now())}</p>",
              "<p>Selected source evidence and research notes. Role labels are reviewable organisational aids; this packet does not determine legal entitlement.</p>",
              f"<h2>Research notes</h2><div class='notes'>{escape(workspace['notes'] or 'No notes added.')}</div>"]
    for index, pin in enumerate(workspace["pins"], 1):
        document = pin["document"]
        role = pin["role"] or pin["region"]
        method = "human correction" if pin["corrected_role"] else "model prediction" if pin["predicted_role"] else "source region"
        pieces.extend([f"<article><h2>[{index}] {escape(document['title'])}</h2>",
                       f"<p class='meta'>{escape(document.get('date') or 'Date not recorded')} · PDF page {pin['page_number']} · {escape(role)} ({method}) · {escape(pin['region'])}</p>",
                       f"<blockquote>{escape(pin['text'])}</blockquote>"])
        url = source_page_url(document, pin["page_number"])
        if url:
            pieces.append(f"<p class='meta'>Source PDF: <a href='{escape(url, quote=True)}'>{escape(url)}</a></p>")
        if document.get("source_url") and urldefrag(document["source_url"])[0] != urldefrag(url)[0]:
            record = document["source_url"]
            if urlparse(record).scheme in ("http", "https"):
                pieces.append(f"<p class='meta'>Source record: <a href='{escape(record, quote=True)}'>{escape(record)}</a></p>")
        if document.get("version_note"):
            pieces.append(f"<p class='meta'>Version: {escape(str(document['version_note']))}</p>")
        pieces.append(f"<p class='meta'>Passage ID: {escape(pin['passage_id'])}; source offsets {pin['start']}-{pin['end']}.</p></article>")
    if not workspace["pins"]:
        pieces.append("<p>No evidence passages pinned.</p>")
    pieces.append("<footer>Coverage is the selected local corpus. Inspect the original judgment and the dated statutory reference before relying on an interpretation.</footer></html>")
    return "\n".join(pieces)


def packet_pdf(workspace):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether
    font = "Helvetica"
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if font_path.exists():
        font = "ResearchSans"
        if font not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(font, str(font_path)))
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ResearchBody", fontName=font, fontSize=9.5, leading=14, spaceAfter=8))
    styles.add(ParagraphStyle("ResearchMeta", fontName=font, fontSize=8, leading=11, textColor=colors.HexColor("#526675"), spaceAfter=7, wordWrap="CJK"))
    styles.add(ParagraphStyle("ResearchQuote", parent=styles["ResearchBody"], leftIndent=12, rightIndent=8, borderPadding=8, backColor=colors.HexColor("#f0f6f5")))
    styles.add(ParagraphStyle("ResearchTitle", parent=styles["ResearchBody"], fontSize=19, leading=24, spaceAfter=16))
    escape = lambda text: html.escape(str(text)).replace("\n", "<br/>")
    flow = [Paragraph(escape(workspace["title"]), styles["ResearchTitle"]),
            Paragraph(f"Bharat Legal AI research packet | generated {escape(now())}", styles["ResearchMeta"]),
            Paragraph("Selected source evidence and research notes. Role predictions remain reviewable; this packet does not determine legal entitlement. Quotation whitespace is reflowed; source links retain the original PDF layout.", styles["ResearchBody"]),
            Paragraph("Research notes", styles["Heading2"]),
            Paragraph(escape(workspace["notes"] or "No notes added."), styles["ResearchBody"])]
    for index, pin in enumerate(workspace["pins"], 1):
        document = pin["document"]
        role = pin["role"] or pin["region"]
        method = "human correction" if pin["corrected_role"] else "model prediction" if pin["predicted_role"] else "source region"
        article = [Spacer(1, 10), Paragraph(f"[{index}] {escape(document['title'])}", styles["Heading2"]),
                   Paragraph(f"{escape(document.get('date') or 'Date not recorded')} | PDF page {pin['page_number']} | {escape(role)} ({method}) | {escape(pin['region'])}", styles["ResearchMeta"]),
                   Paragraph(html.escape(pin["text"]), styles["ResearchQuote"])]
        url = source_page_url(document, pin["page_number"])
        if url:
            article.append(Paragraph(f'Source PDF: <link href="{html.escape(url, quote=True)}" color="#147d70">{escape(url)}</link>', styles["ResearchMeta"]))
        if document.get("version_note"):
            article.append(Paragraph("Version: " + escape(document["version_note"]), styles["ResearchMeta"]))
        article.append(Paragraph(f"Passage: {escape(pin['passage_id'])}; offsets {pin['start']}-{pin['end']}.", styles["ResearchMeta"]))
        flow.append(KeepTogether(article))
    if not workspace["pins"]:
        flow.append(Paragraph("No evidence passages pinned.", styles["ResearchBody"]))
    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor("#526675"))
        canvas.drawString(0.7 * inch, 0.4 * inch, "Bharat Legal AI | Source-linked research packet")
        canvas.drawRightString(7.55 * inch, 0.4 * inch, f"Page {document.page}")
        canvas.restoreState()
    SimpleDocTemplate(buffer, pagesize=(8.27 * inch, 11.69 * inch), rightMargin=0.7 * inch,
                      leftMargin=0.7 * inch, topMargin=0.65 * inch, bottomMargin=0.7 * inch,
                      title=workspace["title"]).build(flow, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def create_app(database_path=None, project_root=ROOT):
    project_root = Path(project_root)
    store = ResearchStore(database_path or os.environ.get("BHARAT_DB_PATH", str(DEFAULT_DATABASE)))
    manager = ModelManager(project_root)
    scenario_search = SemanticSearch(root=project_root)
    answer_model = LocalAnswerModel()
    answer_protocol = os.environ.get("LOCAL_LLM_PROTOCOL", PROTOCOL)
    if answer_protocol not in {PROTOCOL, qwen_preview.PROTOCOL, qwen_selection_v3_service.PROTOCOL}:
        raise ValueError("Unknown local answer protocol")
    cited_preview = answer_protocol == qwen_preview.PROTOCOL
    selection_v3 = answer_protocol == qwen_selection_v3_service.PROTOCOL
    synthesis_enabled = selection_v3 and os.environ.get("LOCAL_LLM_SYNTHESIS", "1") != "0"
    answer_cache, answer_cache_lock = OrderedDict(), threading.Lock()
    @asynccontextmanager
    async def lifespan(application):
        store.initialize()
        yield
    app = FastAPI(title="Bharat Legal AI research API", version="1.0", lifespan=lifespan)
    app.state.store, app.state.model_manager = store, manager

    @app.get("/api/health")
    def health():
        return {"status": "ready" if store.stats()["documents"] else "needs_index", "local_only": True}

    @app.get("/api/stats")
    def stats():
        result = store.stats()
        manifest = store.metadata("corpus_manifest", {})
        warnings = manifest.get("warnings", [])
        result.update(model=manager.info(), corpus_warnings=warnings if isinstance(warnings, list) else [str(warnings)],
                      indexed_at=store.metadata("indexed_at"))
        return result

    @app.get("/api/documents")
    def documents(category: str | None = None, q: str = Query(default="", max_length=300), limit: int = Query(default=200, ge=1, le=500)):
        return {"documents": store.documents(checked_category(category), q, limit)}

    @app.get("/api/search")
    def search(q: str = Query(default="", max_length=500), category: str | None = None,
               date_from: date | None = None, date_to: date | None = None, role: str | None = None,
               limit: int = Query(default=20, ge=1, le=100), offset: int = Query(default=0, ge=0)):
        if date_from and date_to and date_from > date_to:
            raise HTTPException(422, "date_from must not be after date_to")
        return search_passages(store, q, checked_category(category), date_from.isoformat() if date_from else None,
                               date_to.isoformat() if date_to else None, checked_role(role), limit, offset)

    @app.get("/api/scenario")
    def scenario(q: str = Query(min_length=3, max_length=2000), category: str | None = None,
                 date_from: date | None = None, date_to: date | None = None,
                 limit: int = Query(default=20, ge=1, le=5000), offset: int = Query(default=0, ge=0)):
        if not q.strip() or len(q.strip()) < 3:
            raise HTTPException(422, "Describe the issue in at least three characters")
        if date_from and date_to and date_from > date_to:
            raise HTTPException(422, "date_from must not be after date_to")
        try:
            return scenario_search.search(store, q, checked_category(category),
                                          date_from.isoformat() if date_from else None,
                                          date_to.isoformat() if date_to else None, limit, offset)
        except (FileNotFoundError, RuntimeError) as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/scenario/model")
    def scenario_information():
        return scenario_search.info()

    @app.get("/api/answer/model")
    def answer_information():
        return answer_model.info()

    @app.post("/api/answer")
    def answer(body: AnswerBody):
        category = checked_category(body.category)
        if len(body.question.strip()) < 3:
            raise HTTPException(422, "Describe your scenario before requesting an explanation")
        if body.date_from and body.date_to and body.date_from > body.date_to:
            raise HTTPException(422, "date_from must not be after date_to")
        model_info = answer_model.info()
        if not model_info["available"]:
            raise HTTPException(503, "The local Qwen answer service is stopped. Run npm run start:llm, then retry.")
        date_from = body.date_from.isoformat() if body.date_from else None
        date_to = body.date_to.isoformat() if body.date_to else None
        try:
            evidence = (qwen_preview.named_case_evidence(store, scenario_search, body.question, category,
                                                        date_from, date_to) if (cited_preview or selection_v3) else None)
            if evidence is None:
                evidence = choose_evidence(store, scenario_search, body.question, category, date_from, date_to)
        except (FileNotFoundError, RuntimeError) as error:
            raise HTTPException(503, str(error)) from error
        manifest_relative = os.environ.get('LOCAL_LLM_MANIFEST', 'models/generative/source_manifest.json')
        manifest_path = (project_root / manifest_relative).resolve()
        if not manifest_path.is_relative_to((project_root / 'models/generative').resolve()):
            raise HTTPException(503, 'The configured model manifest must be inside models/generative')
        if os.environ.get('LOCAL_LLM_MANIFEST') and not manifest_path.exists():
            raise HTTPException(503, 'The explicitly configured answer-model manifest is missing')
        manifest_bytes = manifest_path.read_bytes() if manifest_path.exists() else None
        model_signature = sha256(manifest_bytes) if manifest_bytes is not None else 'fixture'
        manifest = json.loads(manifest_bytes) if manifest_bytes is not None else {}
        declared_alias = manifest.get('server', {}).get('model_alias')
        if manifest_bytes is not None:
            if model_info.get('models') and declared_alias not in model_info['models']:
                raise HTTPException(503, 'The running answer-model alias does not match its configured provenance manifest')
        v3_source_input = None
        lora_active = False
        if cited_preview:
            if (not os.environ.get('LOCAL_LLM_MANIFEST') or manifest.get('source_model') != qwen_preview.MODEL_SOURCE
                    or manifest.get('sha256') != qwen_preview.MODEL_SHA256 or declared_alias != qwen_preview.MODEL_ALIAS
                    or model_info.get('models') != [qwen_preview.MODEL_ALIAS]):
                raise HTTPException(503, 'The private preview requires the pinned publisher Qwen 4B manifest and alias')
            try:
                evidence, messages, schema = qwen_preview.prepare(body.question, evidence)
            except DraftProtocolError as error:
                raise HTTPException(503, str(error)) from error
        elif selection_v3:
            if (not os.environ.get('LOCAL_LLM_MANIFEST') or manifest.get('source_model') != qwen_preview.MODEL_SOURCE
                    or manifest.get('sha256') != qwen_preview.MODEL_SHA256 or not declared_alias
                    or model_info.get('models') != [declared_alias]):
                raise HTTPException(503, 'The v3 evidence-selection service requires a verified Qwen 4B manifest and matching alias')
            lora_meta = manifest.get('lora')
            if lora_meta is not None:
                lora_active = True
                lora_rel = lora_meta.get('file') if isinstance(lora_meta, dict) else None
                lora_sha = lora_meta.get('sha256') if isinstance(lora_meta, dict) else None
                if not lora_rel or not lora_sha:
                    raise HTTPException(503, 'The configured LoRA manifest entry is incomplete')
                lora_path = (project_root / lora_rel).resolve()
                if not lora_path.is_relative_to((project_root / 'models/generative').resolve()) or not lora_path.is_file():
                    raise HTTPException(503, 'The configured LoRA GGUF file is missing or outside models/generative')
                if sha256(lora_path.read_bytes()) != lora_sha:
                    raise HTTPException(503, 'The configured LoRA GGUF checksum does not match its manifest')
            try:
                evidence, v3_source_input, messages, schema = qwen_selection_v3_service.prepare(body.question, evidence)
            except DraftProtocolError as error:
                raise HTTPException(503, str(error)) from error
        else:
            messages, schema = build_messages(body.question, evidence), response_schema(evidence)
        cache_key = sha256(json.dumps([body.model_dump(mode="json"), evidence, model_signature,
                                      model_info.get('models'), answer_protocol, synthesis_enabled,
                                      messages, schema], sort_keys=True).encode())
        with answer_cache_lock:
            saved = answer_cache.get(cache_key)
            if saved and time.monotonic() - saved['at'] > 1800:
                answer_cache.pop(cache_key)
                saved = None
        def stream():
            def event(value):
                return json.dumps(value, ensure_ascii=False) + "\n"
            base_sources_event = {
                "type": "sources",
                "sources": saved['sources'] if saved and saved.get('sources') else evidence,
                "prompt_protocol": answer_protocol,
                "prompt_sha256": sha256(json.dumps(messages, ensure_ascii=False).encode()),
                "model_manifest_sha256": model_signature,
                "model_aliases": model_info.get('models', []),
                "response_schema_sha256": sha256(json.dumps(schema, sort_keys=True).encode()),
                "notice": "AI-generated research draft. Check the cited text; citation identifiers do not prove legal correctness.",
            }
            yield event(base_sources_event)
            if saved:
                yield event({"type": "cache", "notice": "Reused the previous local draft for the same question and source excerpts."})
                yield event({"type": "token", "text": saved['content']})
                yield event(saved['done'])
                return
            content = ""
            generation = {}
            final_sources = evidence
            try:
                if cited_preview:
                    tokens = answer_model.stream_selection(messages, schema, stats=generation)
                elif selection_v3:
                    if synthesis_enabled:
                        yield event({"type": "stage", "stage": "selecting",
                                     "message": "Selecting verified legal sources with Qwen 4B LoRA…"})
                    tokens = (answer_model.stream_selection_v3(messages, schema, stats=generation, lora_scale=1.0)
                              if lora_active else answer_model.stream_selection_v3(messages, schema, stats=generation))
                else:
                    tokens = answer_model.stream(body.question, evidence, stats=generation)
                for token in tokens:
                    content += token
                    # Raw JSON is not displayed as a legal answer before validation.
                    yield event({"type": "progress", "characters": len(content)})
                if generation.get('finish_reason') == 'length':
                    raise DraftProtocolError('The model reached its output limit; its incomplete draft was withheld')
                if generation.get('finish_reason') != 'stop' or not generation.get('stream_completed'):
                    raise DraftProtocolError('The model did not confirm a complete response; its draft was withheld')

                synthesized = False
                synth_stats = None
                already_streamed = False
                if cited_preview:
                    content, checked = qwen_preview.render(content, evidence)
                    outside = False
                    insufficient = not checked['cited_identifiers']
                elif selection_v3:
                    extracted = qwen_selection_v3_service.extract_selection(content, evidence, v3_source_input)
                    v3_status = extracted["status"]
                    final_sources = extracted["annotated_sources"]
                    outside = v3_status == 'outside_collection'
                    insufficient = v3_status == 'insufficient_evidence'
                    yield event({**base_sources_event, "sources": final_sources})
                    if outside:
                        content = (qwen_selection_v3_service.render_outside_collection()
                                   if synthesis_enabled else extracted["fallback_markdown"])
                        checked = extracted["fallback_checked"]
                    elif synthesis_enabled:
                        synth_messages = qwen_selection_v3_service.build_synthesis_messages(
                            body.question, v3_status, extracted["selected_sources"], extracted["review_topics"],
                        )
                        yield event({"type": "stage", "stage": "synthesizing",
                                     "message": "Writing answer grounded in selected sources…"})
                        synth_stats = {}
                        prose_chunks = []
                        try:
                            prose_stream = answer_model.stream_prose(
                                synth_messages, max_tokens=450, stats=synth_stats,
                                lora_scale=(0.0 if lora_active else None),
                            )
                            for chunk in prose_stream:
                                prose_chunks.append(chunk)
                                yield event({"type": "token", "text": chunk})
                            already_streamed = True
                            raw_prose = "".join(prose_chunks)
                            if (synth_stats.get("finish_reason") not in ("stop", "length")
                                    or not synth_stats.get("stream_completed")):
                                raise AnswerUnavailable("Stage 2 synthesis did not complete cleanly")
                            content, checked, used_fallback = qwen_selection_v3_service.validate_synthesized_prose(
                                raw_prose, extracted["selected_sources"], v3_status,
                                extracted["fallback_markdown"], extracted["fallback_checked"],
                            )
                            if used_fallback:
                                yield event({"type": "replace", "text": content})
                            else:
                                synthesized = True
                                if content != raw_prose:
                                    yield event({"type": "replace", "text": content})
                        except AnswerUnavailable:
                            content = extracted["fallback_markdown"]
                            checked = extracted["fallback_checked"]
                            if prose_chunks:
                                yield event({"type": "replace", "text": content})
                                already_streamed = True
                    else:
                        content = extracted["fallback_markdown"]
                        checked = extracted["fallback_checked"]
                else:
                    content, structured = render_draft(content, evidence)
                    checked = citation_check(content, evidence)
                    outside = structured['status'] == 'outside_collection'
                    insufficient = structured['status'] == 'insufficient_evidence'
                unsupported = outside or insufficient
                if not unsupported and (not checked['identifiers_valid'] or not checked['section_numbers_anchored']):
                    raise DraftProtocolError('The draft failed citation or section-number checks and was withheld')
                done = {"type": "done", "citation_check": checked,
                             "outside_collection": outside, "insufficient_evidence": insufficient,
                             "protocol": answer_protocol, "quotations_match_excerpts": True,
                             "synthesized": synthesized,
                             "generation": generation,
                             **({"synthesis_generation": synth_stats} if synth_stats else {}),
                             "model": declared_alias if (selection_v3 and declared_alias) else (
                                 qwen_preview.MODEL_SOURCE if cited_preview else
                                 "Local Qwen; pretrained, not legally fine-tuned by this project")}
                if not already_streamed:
                    yield event({"type": "token", "text": content})
                if ((checked['identifiers_valid'] and checked['section_numbers_anchored']) or unsupported):
                    with answer_cache_lock:
                        answer_cache[cache_key] = {
                            'at': time.monotonic(), 'content': content,
                            'done': done, 'sources': final_sources,
                        }
                        while len(answer_cache) > 4:
                            answer_cache.popitem(last=False)
                yield event(done)
            except (AnswerUnavailable, DraftProtocolError) as error:
                yield event({"type": "error", "message": str(error)})
        return StreamingResponse(with_heartbeats(stream()), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store, no-transform", "X-Content-Type-Options": "nosniff",
                                          "X-Accel-Buffering": "no"})

    def require_document(identifier):
        document = store.document(identifier)
        if document is None:
            raise HTTPException(404, "Document not found")
        return document

    @app.get("/api/documents/{identifier}")
    def document(identifier: str):
        return require_document(identifier)

    @app.get("/api/documents/{identifier}/passages")
    def passages(identifier: str, page: int | None = Query(default=None, ge=1), role: str | None = None,
                 limit: int = Query(default=1000, ge=1, le=2000)):
        document = require_document(identifier)
        return {"document": document, "passages": store.passages(identifier, page, checked_role(role), limit)}

    @app.get("/api/documents/{identifier}/pages/{number}")
    def page(identifier: str, number: int):
        require_document(identifier)
        row = store.page(identifier, number)
        if row is None:
            raise HTTPException(404, "PDF page not found")
        return row

    @app.get("/api/documents/{identifier}/pdf")
    def pdf(identifier: str):
        document = require_document(identifier)
        path = (project_root / document["local_pdf"]).resolve()
        if not path.is_relative_to((project_root / "data/raw").resolve()):
            raise HTTPException(403, "Source file is outside the registered corpus directory")
        if not path.is_file():
            raise HTTPException(404, "Cached source PDF is missing")
        return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline")

    @app.get("/api/workspace")
    def workspace():
        return store.workspace()

    @app.patch("/api/workspace")
    def update_workspace(body: WorkspaceBody):
        return store.update_workspace(body.title, body.notes)

    @app.post("/api/workspace/pins")
    def pin(body: PinBody):
        try:
            return store.pin(body.passage_id)
        except KeyError as error:
            raise HTTPException(404, "Passage not found") from error

    @app.delete("/api/workspace/pins/{passage_id}")
    def unpin(passage_id: str):
        try:
            return store.pin(passage_id, remove=True)
        except KeyError as error:
            raise HTTPException(404, "Passage not found") from error

    @app.post("/api/corrections")
    def correction(body: CorrectionBody):
        try:
            return store.correct(body.passage_id, body.role)
        except KeyError as error:
            raise HTTPException(404, "Passage not found") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/compare")
    def compare(document_ids: str = Query(min_length=1, max_length=300)):
        identifiers = list(dict.fromkeys(value.strip() for value in document_ids.split(",") if value.strip()))
        if not 1 <= len(identifiers) <= 3:
            raise HTTPException(422, "Select between one and three documents")
        cases = []
        for identifier in identifiers:
            document = require_document(identifier)
            cases.append({"document": document, "roles": {role: store.passages(identifier, role=role, limit=3) for role in ROLES}})
        return {"cases": cases}

    @app.get("/api/export")
    def export(format: str = "pdf"):
        packet = store.workspace()
        if format == "html":
            return HTMLResponse(packet_html(packet), headers={"Content-Disposition": 'attachment; filename="bharat-research-packet.html"'})
        if format == "pdf":
            return Response(packet_pdf(packet), media_type="application/pdf",
                            headers={"Content-Disposition": 'attachment; filename="bharat-research-packet.pdf"'})
        raise HTTPException(422, "Export format must be pdf or html")

    @app.post("/api/export/render")
    def render_export(body: RenderPacketBody, format: str = "pdf"):
        """Stateless renderer for the Express/MongoDB workspace; never writes SQLite."""
        packet = {"title": body.title, "notes": body.notes, "pins": []}
        identifiers = set()
        for item in body.pins:
            if item.passage_id in identifiers:
                continue
            identifiers.add(item.passage_id)
            passage = store.passage(item.passage_id)
            if passage is None:
                raise HTTPException(404, "Passage not found")
            corrected = checked_role(item.corrected_role)
            if corrected and passage["region"] != "judgment":
                raise HTTPException(422, "Only judgment passages can have rhetorical-role reviews")
            # The new website uses Mongo reviews; legacy prototype edits do not apply.
            passage["corrected_role"] = corrected
            passage["role"] = corrected or passage["predicted_role"]
            packet["pins"].append(passage)
        if format == "html":
            return HTMLResponse(packet_html(packet), headers={"Content-Disposition": 'attachment; filename="consumer-research-packet.html"'})
        if format == "pdf":
            return Response(packet_pdf(packet), media_type="application/pdf",
                            headers={"Content-Disposition": 'attachment; filename="consumer-research-packet.pdf"'})
        raise HTTPException(422, "Export format must be pdf or html")

    @app.get("/api/model")
    def model_information():
        metrics = {}
        for key, relative in (
            ("v2", "reports/role_v2/summary.json"),
            ("baseline", "reports/baseline/test_results.json"),
            ("generative_v3", "reports/generative/v3_lora_summary.json"),
        ):
            path = project_root / relative
            metrics[key] = json.loads(path.read_text()) if path.exists() else None
        return {
            "name": manager.info()["name"],
            "model": manager.info(),
            "registry": manager.registry(),
            "reports": metrics,
            "roles": list(ROLES),
            "answer_protocol": answer_protocol,
            "two_stage_synthesis": synthesis_enabled,
        }

    frontend = project_root / "frontend"
    if frontend.is_dir():
        app.mount("/static", StaticFiles(directory=frontend), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        page = frontend / "index.html"
        if not page.is_file():
            raise HTTPException(503, "The frontend has not been built yet")
        return FileResponse(page, media_type="text/html")

    return app


app = create_app()
