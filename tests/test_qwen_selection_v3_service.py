import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from bharat_legal_ai import qwen_preview, qwen_selection_v3_service
from bharat_legal_ai.app import create_app
from bharat_legal_ai.database import ResearchStore
import scripts.setup_llm as setup_llm


class QwenSelectionV3ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "research.db"
        self.store = ResearchStore(self.db_path)
        self.store.initialize()
        self.doc = {
            "id": "doc_inv_v3_1",
            "title": "Beta Homes v. Kiran",
            "date": "2024-03-01",
            "category": "housing",
            "kind": "judgment",
            "source_file": "beta.pdf",
            "version_note": "Invented fixture",
        }
        self.passage = {
            "id": "doc_inv_v3_1:p0004:s000001",
            "passage_id": "doc_inv_v3_1:p0004:s000001",
            "document_id": "doc_inv_v3_1",
            "page_number": 4,
            "page_start": 0,
            "page_end": 95,
            "region": "judgment",
            "predicted_role": "RPC",
            "text": "12. We direct the builder to refund Rs. 10,00,000/- with 9% simple interest within two months.",
            "context_excerpt": "12. We direct the builder to refund Rs. 10,00,000/- with 9% simple interest within two months.",
            "citation": "S1",
            "purpose": "fixture",
            "document": self.doc,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_v3_service_renders_draft_abstention_and_outside_collection(self):
        sources, src_input, messages, schema = qwen_selection_v3_service.prepare(
            "What refund and interest did the court direct?", [self.passage],
        )
        self.assertEqual(len(sources), 1)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("oneOf", schema)

        md_draft, chk_draft, st_draft = qwen_selection_v3_service.render(
            json.dumps({"status": "draft", "passages": ["S1.1"], "review_topics": ["order"]}),
            sources, src_input,
        )
        self.assertEqual(st_draft, "draft")
        self.assertTrue(chk_draft["identifiers_valid"])
        self.assertEqual(chk_draft["cited_identifiers"], ["S1"])
        self.assertIn("Rs. 10,00,000/-", md_draft)
        self.assertIn("[S1]", md_draft)

        md_abst, chk_abst, st_abst = qwen_selection_v3_service.render(
            json.dumps({
                "status": "insufficient_evidence",
                "passages": [],
                "context_passages": ["S1.1"],
                "review_topics": ["contract", "payments"],
            }),
            sources, src_input,
        )
        self.assertEqual(st_abst, "insufficient_evidence")
        self.assertIn("Historical context", md_abst)
        self.assertEqual(chk_abst["status"], "insufficient_evidence")

        md_out, _, st_out = qwen_selection_v3_service.render(
            json.dumps({"status": "outside_collection", "passages": [], "review_topics": []}),
            sources, src_input,
        )
        self.assertEqual(st_out, "outside_collection")
        self.assertIn("Outside collection scope", md_out)

    def test_clean_prose_strips_non_source_tags_and_italics(self):
        raw = "<think>drafting</think>\n[Points]\nIn *Beta Homes v. Kiran*, the court ordered a refund [S1] and **9% interest** [Note]."
        cleaned = qwen_selection_v3_service.clean_prose(raw)
        self.assertNotIn("<think>", cleaned)
        self.assertNotIn("[Points]", cleaned)
        self.assertNotIn("[Note]", cleaned)
        self.assertIn("In Beta Homes v. Kiran,", cleaned)
        self.assertIn("**9% interest**", cleaned)
        self.assertIn("[S1]", cleaned)

    def test_validate_synthesized_prose_attaches_selected_section_anchor_and_rejects_invented_section(self):
        s1 = {
            **self.passage,
            "citation": "S1",
            "text": "The insurance cover was obtained solely to protect against theft or natural calamity, with no direct nexus to profit generation.",
            "context_excerpt": "The insurance cover was obtained solely to protect against theft or natural calamity, with no direct nexus to profit generation.",
        }
        s2 = {
            **self.passage,
            "id": "doc_inv_v3_1:p0005:s000001",
            "passage_id": "doc_inv_v3_1:p0005:s000001",
            "page_number": 5,
            "citation": "S2",
            "text": "The National Commission held that the commercial enterprise is a consumer in terms of Section 2(1)(d) of the Act, 1986.",
            "context_excerpt": "The National Commission held that the commercial enterprise is a consumer in terms of Section 2(1)(d) of the Act, 1986.",
        }
        fallback_checked = {"verified_spans_count": 2, "identifiers_valid": True, "section_numbers_anchored": True}
        # Cross-source section reference anchored in LoRA-selected S2 should be repaired cleanly.
        prose = (
            "The insurance cover protected against theft or natural calamity without a direct profit nexus [S1].\n\n"
            "Accordingly, the enterprise qualifies as a consumer under Section 2(1)(d) of the Act [S1]."
        )
        out, checked, used_fallback = qwen_selection_v3_service.validate_synthesized_prose(
            prose, [s1, s2], "draft", "FALLBACK", fallback_checked,
        )
        self.assertFalse(used_fallback)
        self.assertTrue(checked["synthesized"])
        self.assertTrue(checked["identifiers_valid"])
        self.assertTrue(checked["section_numbers_anchored"])
        self.assertIn("[S1, S2]", out)

        # Genuinely invented Section 99 absent from all LoRA-selected sources must still fall back.
        bad_prose = "The court awarded relief under Section 99 of the Act based on the insurance policy [S1]."
        out_bad, _, used_fallback_bad = qwen_selection_v3_service.validate_synthesized_prose(
            bad_prose, [s1, s2], "draft", "FALLBACK", fallback_checked,
        )
        self.assertTrue(used_fallback_bad)
        self.assertEqual(out_bad, "FALLBACK")

    def test_app_v3_protocol_enforces_lora_manifest_checksum_and_streams_exact_quotes(self):
        gen_dir = self.root / "models/generative"
        gen_dir.mkdir(parents=True)
        lora_file = gen_dir / "bharat_legal_v3_lora_f16.gguf"
        lora_bytes = b"GGUF-FICTIONAL-TEST-LORA-BYTES"
        lora_file.write_bytes(lora_bytes)
        lora_sha = hashlib.sha256(lora_bytes).hexdigest()

        manifest_path = gen_dir / "v3_lora_manifest.json"
        manifest_path.write_text(json.dumps({
            "source_model": qwen_preview.MODEL_SOURCE,
            "sha256": qwen_preview.MODEL_SHA256,
            "server": {"model_alias": "qwen3.5-4b-v3-lora"},
            "lora": {"file": "models/generative/bharat_legal_v3_lora_f16.gguf", "sha256": lora_sha},
        }), encoding="utf-8")

        def fake_stream(messages, schema, stats, *, lora_scale=None):
            self.assertEqual(lora_scale, 1.0)
            stats.update(finish_reason="stop", stream_completed=True)
            return iter(['{"status":"draft","passages":["S1.1"],"review_topics":[]}'])

        env = {
            "LOCAL_LLM_PROTOCOL": qwen_selection_v3_service.PROTOCOL,
            "LOCAL_LLM_MANIFEST": "models/generative/v3_lora_manifest.json",
            "LOCAL_LLM_SYNTHESIS": "0",
        }
        with patch.dict("os.environ", env), \
             TestClient(create_app(self.db_path, self.root)) as client, \
             patch("bharat_legal_ai.app.qwen_preview.named_case_evidence", return_value=None), \
             patch("bharat_legal_ai.app.choose_evidence", return_value=[self.passage]), \
             patch("bharat_legal_ai.app.LocalAnswerModel.stream_selection_v3", side_effect=fake_stream), \
             patch("bharat_legal_ai.app.LocalAnswerModel.info", return_value={"available": True, "models": ["qwen3.5-4b-v3-lora"]}):
            resp = client.post("/api/answer", json={"question": "What did Beta Homes order?"})
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(ln) for ln in resp.text.splitlines()]
            self.assertEqual([e["type"] for e in events], ["sources", "progress", "sources", "token", "done"])
            self.assertTrue(events[2]["sources"][0]["selected_by_model"])
            self.assertIn("Rs. 10,00,000/-", events[3]["text"])
            self.assertEqual(events[-1]["protocol"], qwen_selection_v3_service.PROTOCOL)
            self.assertTrue(events[-1]["quotations_match_excerpts"])

            # Tampering with the LoRA file fails closed with 503
            lora_file.write_bytes(b"TAMPERED")
            resp_bad = client.post("/api/answer", json={"question": "What did Beta Homes order?"})
            self.assertEqual(resp_bad.status_code, 503)

    def test_app_v3_two_stage_synthesis_streams_prose_and_falls_back_on_bad_citation(self):
        gen_dir = self.root / "models/generative"
        gen_dir.mkdir(parents=True)
        lora_file = gen_dir / "bharat_legal_v3_lora_f16.gguf"
        lora_bytes = b"GGUF-FICTIONAL-TEST-LORA-BYTES"
        lora_file.write_bytes(lora_bytes)
        lora_sha = hashlib.sha256(lora_bytes).hexdigest()

        manifest_path = gen_dir / "v3_lora_manifest.json"
        manifest_path.write_text(json.dumps({
            "source_model": qwen_preview.MODEL_SOURCE,
            "sha256": qwen_preview.MODEL_SHA256,
            "server": {"model_alias": "qwen3.5-4b-v3-lora"},
            "lora": {"file": "models/generative/bharat_legal_v3_lora_f16.gguf", "sha256": lora_sha},
        }), encoding="utf-8")

        def fake_stage1(messages, schema, stats, *, lora_scale=None):
            self.assertEqual(lora_scale, 1.0)
            stats.update(finish_reason="stop", stream_completed=True)
            return iter(['{"status":"draft","passages":["S1.1"],"review_topics":["order"]}'])

        def fake_stage2_good(messages, max_tokens=450, stats=None, *, temperature=0.15, lora_scale=None):
            self.assertEqual(lora_scale, 0.0)
            stats.update(finish_reason="stop", stream_completed=True)
            return iter([
                "In Beta Homes v. Kiran, the court directed the builder to refund ",
                "Rs. 10,00,000/- with 9% simple interest within two months [S1].",
            ])

        def fake_stage2_bad(messages, max_tokens=450, stats=None, *, temperature=0.15, lora_scale=None):
            stats.update(finish_reason="stop", stream_completed=True)
            return iter(["The court ordered a refund with interest under an invented citation [S99]."])

        env = {
            "LOCAL_LLM_PROTOCOL": qwen_selection_v3_service.PROTOCOL,
            "LOCAL_LLM_MANIFEST": "models/generative/v3_lora_manifest.json",
        }
        with patch.dict("os.environ", env), \
             TestClient(create_app(self.db_path, self.root)) as client, \
             patch("bharat_legal_ai.app.qwen_preview.named_case_evidence", return_value=None), \
             patch("bharat_legal_ai.app.choose_evidence", return_value=[self.passage]), \
             patch("bharat_legal_ai.app.LocalAnswerModel.stream_selection_v3", side_effect=fake_stage1), \
             patch("bharat_legal_ai.app.LocalAnswerModel.stream_prose", side_effect=fake_stage2_good), \
             patch("bharat_legal_ai.app.LocalAnswerModel.info", return_value={"available": True, "models": ["qwen3.5-4b-v3-lora"]}):
            resp = client.post("/api/answer", json={"question": "What refund did Beta Homes order?"})
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(ln) for ln in resp.text.splitlines()]
            tokens = "".join(e["text"] for e in events if e["type"] == "token")
            self.assertIn("Beta Homes v. Kiran", tokens)
            self.assertIn("[S1]", tokens)
            self.assertTrue(events[-1]["synthesized"])
            self.assertTrue(events[-1]["citation_check"]["identifiers_valid"])
            annotated = [e for e in events if e["type"] == "sources"][-1]["sources"]
            self.assertTrue(annotated[0]["selected_by_model"])
            self.assertIn("Rs. 10,00,000/-", annotated[0]["selected_quotes"][0])

        with patch.dict("os.environ", env), \
             TestClient(create_app(self.db_path, self.root)) as client, \
             patch("bharat_legal_ai.app.qwen_preview.named_case_evidence", return_value=None), \
             patch("bharat_legal_ai.app.choose_evidence", return_value=[self.passage]), \
             patch("bharat_legal_ai.app.LocalAnswerModel.stream_selection_v3", side_effect=fake_stage1), \
             patch("bharat_legal_ai.app.LocalAnswerModel.stream_prose", side_effect=fake_stage2_bad), \
             patch("bharat_legal_ai.app.LocalAnswerModel.info", return_value={"available": True, "models": ["qwen3.5-4b-v3-lora"]}):
            resp = client.post("/api/answer", json={"question": "What did the builder have to refund?"})
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(ln) for ln in resp.text.splitlines()]
            self.assertTrue(any(e["type"] == "replace" for e in events))
            self.assertFalse(events[-1]["synthesized"])
            self.assertTrue(events[-1]["citation_check"]["identifiers_valid"])

    def test_setup_llm_server_command_verifies_lora_path_and_sha256(self):
        fake_dest = self.root / "models/generative"
        fake_runtime = fake_dest / "runtime/llama-b12810"
        fake_runtime.mkdir(parents=True)
        (fake_runtime / "llama-server").write_bytes(b"bin")
        fake_4b_dir = fake_dest / "candidates/qwen3.5-4b"
        fake_4b_dir.mkdir(parents=True)
        fake_4b = fake_4b_dir / "Qwen3.5-4B-Q4_K_M.gguf"
        fake_4b.write_bytes(b"0" * 16)
        lora = fake_dest / "bharat_legal_v3_lora_f16.gguf"
        lora.write_bytes(b"lora-payload")
        lora_sha = hashlib.sha256(b"lora-payload").hexdigest()
        outside = self.root / "outside.gguf"
        outside.write_bytes(b"outside")

        fake_cfg = dict(setup_llm.MODEL_CONFIGS["4b"], bytes=16)
        with patch.object(setup_llm, "DEST", fake_dest), \
             patch.object(setup_llm, "RUNTIME", fake_runtime), \
             patch.dict(setup_llm.MODEL_CONFIGS, {"4b": fake_cfg}):
            cmd_plain = setup_llm.server_command(model_key="4b")
            self.assertNotIn("--lora", cmd_plain)

            cmd_lora = setup_llm.server_command(
                model_key="4b", lora_path=lora, lora_sha256=lora_sha, alias="qwen3.5-4b-v3-lora",
            )
            self.assertIn("--lora", cmd_lora)
            self.assertEqual(cmd_lora[cmd_lora.index("--lora") + 1], str(lora.resolve()))
            self.assertEqual(cmd_lora[cmd_lora.index("--alias") + 1], "qwen3.5-4b-v3-lora")

            with self.assertRaises(ValueError):
                setup_llm.server_command(model_key="4b", lora_path=lora, lora_sha256="0" * 64)
            with self.assertRaises(ValueError):
                setup_llm.server_command(model_key="4b", lora_path=outside, lora_sha256=hashlib.sha256(b"outside").hexdigest())


if __name__ == "__main__":
    unittest.main()
