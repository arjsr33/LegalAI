"""API, persistence and source-evidence checks using isolated fixture databases."""

import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from bharat_legal_ai.app import ModelManager, create_app
from bharat_legal_ai.database import ResearchStore
from bharat_legal_ai import qwen_preview


class ResearchAppTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.database = self.root / "data/app/test.db"
        raw = self.root / "data/raw/fixtures"
        raw.mkdir(parents=True)
        text_folder = self.root / "data/processed/corpus/text"
        text_folder.mkdir(parents=True)
        self.documents, self.pages, self.passages, predictions = [], [], [], []
        definitions = [
            ("housing", "Housing refund fixture", "2019-04-02", [
                ("REPORT SUMMARY: delayed possession and refund.", "report_material", None),
                ("The buyer paid the builder for an apartment.", "judgment", "FAC"),
                ("Possession was delayed and a refund was ordered.", "judgment", "RPC")]),
            ("goods_warranty", "Defective vehicle fixture", "2020-01-10", [
                ("The defective vehicle required repeated repairs.", "judgment", "FAC"),
                ("The manufacturer must replace defective goods.", "judgment", "RPC")]),
            ("insurance", "Insurance notification fixture", "2021-07-04", [
                ("The insurance claim was rejected after delayed notification.", "judgment", "FAC"),
                ("The insurer must reconsider the claim.", "judgment", "RPC")]),
            ("statute", "Historical statute fixture", "1986-12-24", [
                ("Consumer Protection Act 1986. Definition of consumer.", "statute", None)]),
        ]
        for category, title, decision_date, parts in definitions:
            buffer = io.BytesIO()
            pdf = canvas.Canvas(buffer)
            pdf.drawString(40, 780, title)
            pdf.save()
            content = buffer.getvalue()
            digest = hashlib.sha256(content).hexdigest()
            identifier = "doc_" + digest[:20]
            filename = raw / f"{identifier}.pdf"
            filename.write_bytes(content)
            source = "\n".join(part[0] for part in parts)
            text_path = text_folder / f"{identifier}.txt"
            text_path.write_text(source)
            document = {"id": identifier, "title": title, "category": category,
                        "kind": "statute" if category == "statute" else "judgment", "date": decision_date,
                        "source_url": "https://example.gov.in/case-record", "download_url": f"https://example.gov.in/{identifier}.pdf",
                        "local_pdf": str(filename.relative_to(self.root)), "sha256": digest,
                        "page_count": 1, "char_count": len(source), "extraction_status": "fixture",
                        "quality_flags": [], "terms": {}, "version_note": "Historical fixture reference" if category == "statute" else None,
                        "text_path": str(text_path.relative_to(self.root))}
            self.documents.append(document)
            self.pages.append({"id": identifier + ":p0001", "document_id": identifier, "page_number": 1,
                               "text": source, "start": 0, "end": len(source)})
            start = 0
            for ordinal, (text, region, role) in enumerate(parts):
                passage = {"id": f"{identifier}:p0001:s{ordinal + 1:06}", "document_id": identifier,
                           "page_number": 1, "start": start, "end": start + len(text),
                           "page_start": start, "page_end": start + len(text), "text": text,
                           "search_text": text, "region": region, "ordinal": ordinal}
                self.passages.append(passage)
                if role:
                    predictions.append((passage["id"], role))
                start += len(text) + 1
        self.store = ResearchStore(self.database)
        self.store.import_corpus(self.documents, self.pages, self.passages, "fixture-v1", {"warnings": []})
        self.store.set_predictions(predictions, "fixture-model-hash", "fixture-model")
        self.client = TestClient(create_app(self.database, self.root))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.housing = self.documents[0]
        self.order = self.passages[2]

    def test_answer_stream_resolves_context_and_marks_citation_scope(self):
        source = self.store.passage(self.order['id'])
        source.update(citation='S1', purpose='fixture', context_excerpt=source['text'])
        with patch('bharat_legal_ai.app.LocalAnswerModel.info', return_value={'available':True}), \
             patch('bharat_legal_ai.app.choose_evidence', return_value=[source]), \
             patch('bharat_legal_ai.app.LocalAnswerModel.stream', side_effect=lambda *a,**k:self.completed_stream(source,k)):
            response = self.client.post('/api/answer', json={'question':'My flat is unfinished','category':'housing'})
        self.assertEqual(response.status_code,200)
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual([event['type'] for event in events],['sources','progress','token','done'])
        self.assertEqual(events[0]['sources'][0]['text'],self.order['text'])
        self.assertTrue(events[-1]['citation_check']['identifiers_valid'])
        self.assertIn('not verify claim support',events[-1]['citation_check']['scope'])
        self.assertEqual(response.headers['cache-control'],'no-store, no-transform')
        self.assertTrue(events[-1]['quotations_match_excerpts'])

    def test_private_preview_uses_the_pinned_model_and_renders_literal_citations(self):
        source = self.store.passage(self.order['id'])
        source.update(citation='S1', purpose='fixture', context_excerpt=source['text'])
        manifest = self.root / 'models/generative/source_manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            'source_model': qwen_preview.MODEL_SOURCE, 'sha256': qwen_preview.MODEL_SHA256,
            'server': {'model_alias': qwen_preview.MODEL_ALIAS},
        }))

        def select(messages, schema, stats):
            self.assertEqual(json.loads(messages[1]['content'])['evidence'][0]['excerpt'], source['text'])
            self.assertEqual(schema['properties']['citations']['items']['enum'], ['S1'])
            stats.update(finish_reason='stop', stream_completed=True)
            return iter(['{"citations":["S1","S1"]}'])

        with patch.dict('os.environ', {'LOCAL_LLM_PROTOCOL': qwen_preview.PROTOCOL,
                                      'LOCAL_LLM_MANIFEST': str(manifest.relative_to(self.root))}), \
             TestClient(create_app(self.database, self.root)) as client, \
             patch('bharat_legal_ai.app.choose_evidence', return_value=[source]), \
             patch('bharat_legal_ai.app.LocalAnswerModel.stream_selection', side_effect=select), \
             patch('bharat_legal_ai.app.LocalAnswerModel.info', return_value={
                 'available': True, 'models': [qwen_preview.MODEL_ALIAS]}) as info:
            reply = client.post('/api/answer', json={'question': 'What did the court order?'})
            self.assertEqual(reply.status_code, 200)
            events = [json.loads(line) for line in reply.text.splitlines()]
            self.assertEqual([item['type'] for item in events], ['sources', 'progress', 'token', 'done'])
            self.assertIn(f'“{source["text"]}” [S1]', events[2]['text'])
            self.assertEqual(events[-1]['protocol'], qwen_preview.PROTOCOL)
            self.assertEqual(events[-1]['citation_check']['cited_identifiers'], ['S1'])
            self.assertTrue(events[-1]['quotations_match_excerpts'])
            info.return_value = {'available': True, 'models': ['unverified-alias']}
            self.assertEqual(client.post('/api/answer', json={'question': 'What was ordered?'}).status_code, 503)

    def test_private_preview_refuses_unknown_citations_and_model_written_prose(self):
        source = self.store.passage(self.order['id'])
        source.update(citation='S1', context_excerpt=source['text'])
        for raw in ('{"citations":["S2"]}', '{"citations":["S1"],"answer":"Invented"}',
                    '{"citations":[],"citations":["S1"]}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                qwen_preview.render(raw, [source])
        _, checks = qwen_preview.render('{"citations":[]}', [source])
        self.assertFalse(checks['identifiers_valid'])

    def test_preview_retrieval_stays_within_an_explicitly_named_judgment(self):
        title = "Pioneer Urban Land and Infrastructure Ltd. v. Govindan Raghavan"
        hyundai = "HYUNDAI MOTOR INDIA LIMITED versus SHAILENDRA BHATNAGAR"
        isnar = "M/S. ISNAR AQUA FARMS versus UNITED INDIA INSURANCE CO. LTD."
        docs = [
            {'kind': 'judgment', 'id': self.housing['id'], 'title': title},
            {'kind': 'judgment', 'id': 'doc_hyundai', 'title': hyundai},
            {'kind': 'judgment', 'id': 'doc_isnar', 'title': isnar},
        ]
        with patch.object(self.store, 'documents', return_value=docs), \
             patch('bharat_legal_ai.app.SemanticSearch.search', return_value={
                 'results': [self.store.passage(self.order['id'])]}) as search:
            from bharat_legal_ai.app import SemanticSearch
            semantic = SemanticSearch(root=self.root)
            result = qwen_preview.named_case_evidence(
                self.store, semantic, f'What did {title} say about possession?', 'housing', None, None)
            self.assertEqual(search.call_args.kwargs['document_ids'], [self.housing['id']])
            self.assertEqual(result[0]['context_excerpt'], self.order['text'])
            # Ordinary shortened citations with v./vs. also resolve unambiguously.
            qwen_preview.named_case_evidence(
                self.store, semantic, 'What did Pioneer Urban v. Govindan Raghavan hold?', 'housing', None, None)
            self.assertEqual(search.call_args.kwargs['document_ids'], [self.housing['id']])
            qwen_preview.named_case_evidence(
                self.store, semantic, 'Why did Hyundai v. Shailendra Bhatnagar uphold replacement?', 'goods_warranty', None, None)
            self.assertEqual(search.call_args.kwargs['document_ids'], ['doc_hyundai'])
            qwen_preview.named_case_evidence(
                self.store, semantic, 'In Isnar Aqua Farms vs. United India Insurance, what interest applied?', 'insurance', None, None)
            self.assertEqual(search.call_args.kwargs['document_ids'], ['doc_isnar'])
            # Generic questions without a matched opposing-party case citation return None.
            self.assertIsNone(qwen_preview.named_case_evidence(
                self.store, semantic, 'What evidence supports a claim?', None, None, None))
            self.assertIsNone(qwen_preview.named_case_evidence(
                self.store, semantic, 'My insurer United India Insurance repudiated my claim.', 'insurance', None, None))

    @staticmethod
    def structured_answer(source):
        return json.dumps({'status':'draft','situation':'The user reports a consumer dispute.',
            'observations':[{'source_id':'S1','quote':source['context_excerpt'][:40],
                'source_point':'This source describes the decision in its own dispute.',
                'comparison':'The supplied facts do not establish the same circumstances.'}],
            'not_established':'The exact issue needs further evidence.', 'missing_facts':[], 'next_steps':[]})

    def completed_stream(self, source, options):
        options['stats'].update(finish_reason='stop', stream_completed=True)
        return iter([self.structured_answer(source)])

    def test_answer_cache_is_labelled_and_invalidated_by_changed_evidence(self):
        source = self.store.passage(self.order['id'])
        source.update(citation='S1', purpose='fixture', context_excerpt=source['text'])
        with patch('bharat_legal_ai.app.LocalAnswerModel.info', return_value={'available':True}), \
             patch('bharat_legal_ai.app.choose_evidence', return_value=[source]), \
             patch('bharat_legal_ai.app.LocalAnswerModel.stream', side_effect=lambda *a,**k:self.completed_stream(source,k)) as model:
            payload={'question':'My flat is unfinished'}
            first=self.client.post('/api/answer',json=payload)
            second=self.client.post('/api/answer',json=payload)
            self.assertEqual(model.call_count,1)
            self.assertNotIn('"type": "cache"',first.text)
            self.assertIn('"type": "cache"',second.text)
            source['context_excerpt']='The source excerpt changed.'
            third=self.client.post('/api/answer',json=payload)
            self.assertEqual(model.call_count,2)
            self.assertNotIn('"type": "cache"',third.text)

    def test_invented_quotes_and_truncated_json_are_withheld_without_visible_tokens(self):
        source = self.store.passage(self.order['id'])
        source.update(citation='S1', purpose='fixture', context_excerpt=source['text'])
        raw=json.loads(self.structured_answer(source)); raw['observations'][0]['quote']='An invented legal quotation'
        with patch('bharat_legal_ai.app.LocalAnswerModel.info', return_value={'available':True}), \
             patch('bharat_legal_ai.app.choose_evidence', return_value=[source]), \
             patch('bharat_legal_ai.app.LocalAnswerModel.stream', side_effect=lambda *a,**k:(k['stats'].update(finish_reason='stop',stream_completed=True) or iter([json.dumps(raw)]))):
            events=[json.loads(line) for line in self.client.post('/api/answer',json={'question':'My warranty issue'}).text.splitlines()]
        self.assertEqual(events[-1]['type'],'error')
        self.assertNotIn('token',[event['type'] for event in events])

    def test_complete_looking_json_without_confirmed_upstream_completion_is_not_cached(self):
        source = self.store.passage(self.order['id'])
        source.update(citation='S1', purpose='fixture', context_excerpt=source['text'])
        with patch('bharat_legal_ai.app.LocalAnswerModel.info', return_value={'available':True}), \
             patch('bharat_legal_ai.app.choose_evidence', return_value=[source]), \
             patch('bharat_legal_ai.app.LocalAnswerModel.stream', side_effect=lambda *a,**k:iter([self.structured_answer(source)])) as model:
            for _ in range(2):
                events=[json.loads(line) for line in self.client.post('/api/answer',json={'question':'My warranty issue'}).text.splitlines()]
                self.assertEqual(events[-1]['type'],'error')
                self.assertNotIn('token',[event['type'] for event in events])
            self.assertEqual(model.call_count,2)

    def test_answer_service_failure_is_explicit_and_body_is_bounded(self):
        with patch('bharat_legal_ai.app.LocalAnswerModel.info', return_value={'available':False}):
            response=self.client.post('/api/answer',json={'question':'My flat is unfinished'})
            self.assertEqual(response.status_code,503)
            self.assertIn('start:llm',response.json()['detail'])
        for body in ({'question':' '},{'question':'q'*2001},{'question':'My flat is unfinished','sources':['invented']}):
            self.assertEqual(self.client.post('/api/answer',json=body).status_code,422)

    def test_scenario_endpoint_uses_semantic_service_and_validates_input(self):
        expected = {"query": "my home is still unfinished", "total": 1,
                    "results": [self.store.passage(self.order["id"])],
                    "retrieval": {"method": "semantic", "fine_tuned_on_this_corpus": False}}
        with patch("bharat_legal_ai.app.SemanticSearch.search", return_value=expected) as semantic:
            response = self.client.get("/api/scenario", params={"q": expected["query"], "category": "housing",
                                                              "date_from": "2019-01-01", "limit": 7, "offset": 2})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), expected)
            args = semantic.call_args.args
            self.assertEqual(args[1:], (expected["query"], "housing", "2019-01-01", None, 7, 2))
            for params in ({"q": "  "}, {"q": "a" * 2001}, {"q": "issue", "category": "criminal"},
                           {"q": "issue", "date_from": "2022-01-01", "date_to": "2021-01-01"}):
                self.assertEqual(self.client.get("/api/scenario", params=params).status_code, 422)
            self.assertEqual(semantic.call_count, 1)
        with patch("bharat_legal_ai.app.SemanticSearch.search", side_effect=FileNotFoundError("Prepare the semantic index first")):
            unavailable = self.client.get("/api/scenario", params={"q": "my home is unfinished"})
            self.assertEqual(unavailable.status_code, 503)
            self.assertIn("semantic index", unavailable.json()["detail"])

    def test_stats_and_real_zero_result_search(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ready")
        stats = self.client.get("/api/stats").json()
        self.assertEqual((stats["documents"], stats["judgments"], stats["statutes"]), (4, 3, 1))
        response = self.client.get("/api/search", params={"q": "possession refund", "category": "housing"})
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json()["total"], 0)
        self.assertTrue(all(row["document"]["category"] == "housing" for row in response.json()["results"]))
        self.assertEqual(self.client.get("/api/search", params={"q": "zzzznonexistentunique"}).json()["total"], 0)
        self.assertEqual(self.client.get("/api/search", params={"q": '" OR * )'}).status_code, 200)

    def test_filters_and_page_source_offsets(self):
        response = self.client.get("/api/search", params={"q": "defective", "category": "goods_warranty", "date_from": "2020-01-01", "role": "RPC"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 1)
        self.assertEqual(response.json()["results"][0]["role"], "RPC")
        reader = self.client.get(f"/api/documents/{self.housing['id']}/passages", params={"page": 1}).json()
        page = self.client.get(f"/api/documents/{self.housing['id']}/pages/1").json()
        for passage in reader["passages"]:
            self.assertEqual(page["text"][passage["page_start"]:passage["page_end"]], passage["text"])
            self.assertEqual(passage["start"], page["start"] + passage["page_start"])
            self.assertIn("local_pdf", passage["document"])
        self.assertEqual(self.client.get("/api/search", params={"role": "INVALID"}).status_code, 422)
        self.assertEqual(self.client.get("/api/search", params={"date_from": "2022-01-01", "date_to": "2020-01-01"}).status_code, 422)

    def test_human_override_preserves_prediction_and_can_be_cleared(self):
        response = self.client.post("/api/corrections", json={"passage_id": self.order["id"], "role": "RATIO"})
        self.assertEqual(response.status_code, 200)
        row = response.json()
        self.assertEqual((row["role"], row["corrected_role"], row["predicted_role"]), ("RATIO", "RATIO", "RPC"))
        self.assertEqual(self.client.get("/api/search", params={"q": "refund", "role": "RATIO"}).json()["total"], 1)
        response = self.client.post("/api/corrections", json={"passage_id": self.order["id"], "role": None})
        self.assertEqual((response.json()["role"], response.json()["corrected_role"]), ("RPC", None))
        with self.store.connection() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM correction_events").fetchone()[0], 2)

    def test_report_material_and_statutes_cannot_become_court_reasoning(self):
        for passage in (self.passages[0], self.passages[-1]):
            response = self.client.post("/api/corrections", json={"passage_id": passage["id"], "role": "ANALYSIS"})
            self.assertEqual(response.status_code, 422)
            self.assertIsNone(self.store.passage(passage["id"])["predicted_role"])

    def test_workspace_persists_and_pinning_is_idempotent(self):
        self.client.patch("/api/workspace", json={"title": "Refund comparison", "notes": "Read the original order."})
        for _ in range(2):
            response = self.client.post("/api/workspace/pins", json={"passage_id": self.order["id"]})
            self.assertEqual(response.status_code, 200)
        with TestClient(create_app(self.database, self.root)) as restarted:
            workspace = restarted.get("/api/workspace").json()
            self.assertEqual(workspace["notes"], "Read the original order.")
            self.assertEqual(len(workspace["pins"]), 1)
            self.assertEqual(workspace["pins"][0]["text"], self.order["text"])
        self.assertEqual(len(self.client.delete(f"/api/workspace/pins/{self.order['id']}").json()["pins"]), 0)

    def test_changed_index_cannot_destroy_research_edits(self):
        self.client.patch("/api/workspace", json={"notes": "Keep these notes."})
        self.assertFalse(self.store.import_corpus(self.documents, self.pages, self.passages, "fixture-v1", {}))
        with self.assertRaisesRegex(ValueError, "research edits"):
            self.store.import_corpus(self.documents, self.pages, self.passages, "changed-fixture", {})
        self.assertEqual(ResearchStore(self.database).workspace()["notes"], "Keep these notes.")
        self.assertEqual(self.store.stats()["documents"], 4)

    def test_compare_and_safe_source_pdf_route(self):
        identifiers = self.housing["id"] + "," + self.documents[2]["id"]
        comparison = self.client.get("/api/compare", params={"document_ids": identifiers}).json()
        self.assertEqual(len(comparison["cases"]), 2)
        self.assertTrue(comparison["cases"][0]["roles"]["RPC"])
        pdf = self.client.get(f"/api/documents/{self.housing['id']}/pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        tampered = {**self.housing, "local_pdf": "../private.pdf"}
        with self.store.connection() as connection:
            connection.execute("UPDATE documents SET metadata_json=? WHERE id=?", (json.dumps(tampered), self.housing["id"]))
        self.assertEqual(self.client.get(f"/api/documents/{self.housing['id']}/pdf").status_code, 403)

    def test_export_preserves_citations_and_escapes_notes(self):
        self.client.patch("/api/workspace", json={"title": "Evidence packet", "notes": '<script>alert("x")</script>'})
        self.client.post("/api/workspace/pins", json={"passage_id": self.order["id"]})
        html = self.client.get("/api/export", params={"format": "html"})
        self.assertEqual(html.status_code, 200)
        self.assertIn("&lt;script&gt;", html.text)
        self.assertNotIn('<script>alert("x")', html.text)
        self.assertIn(self.order["text"], html.text)
        self.assertIn("PDF page 1", html.text)
        self.assertIn(self.housing["download_url"], html.text)
        pdf = self.client.get("/api/export", params={"format": "pdf"})
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        extracted = subprocess.run(["/usr/bin/pdftotext", "-", "-"], input=pdf.content,
                                   capture_output=True, check=True).stdout.decode()
        self.assertIn("Evidence packet", extracted)
        self.assertIn("refund was ordered", extracted)
        self.assertIn("example.gov.in", extracted)

    def test_model_checksum_is_checked_before_deserialization(self):
        path = self.root / "models/fixture.joblib"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not trusted model bytes")
        registry = {"model_path": "models/fixture.joblib", "sha256": "incorrect"}
        (path.parent / "current_model.json").write_text(json.dumps(registry))
        with self.assertRaisesRegex(ValueError, "checksum"):
            ModelManager(self.root).load()

    def test_stateless_export_resolves_quotes_and_ignores_legacy_reviews(self):
        self.store.correct(self.order["id"], "RATIO")
        payload = {"title": "Mongo packet", "notes": "<script>untrusted</script>",
                   "pins": [{"passage_id": self.order["id"], "corrected_role": None}]}
        response = self.client.post("/api/export/render?format=html", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(self.order["text"], response.text)
        self.assertIn("RPC (model prediction)", response.text)
        self.assertIn("&lt;script&gt;", response.text)
        self.assertEqual(self.store.passage(self.order["id"])["corrected_role"], "RATIO")
        self.assertEqual(self.store.workspace()["pins"], [])
        payload["pins"][0]["text"] = "Invented quote"
        self.assertEqual(self.client.post("/api/export/render", json=payload).status_code, 422)
        payload["pins"] = [{"passage_id": self.passages[0]["id"], "corrected_role": "ANALYSIS"}]
        self.assertEqual(self.client.post("/api/export/render", json=payload).status_code, 422)


if __name__ == "__main__":
    unittest.main()
