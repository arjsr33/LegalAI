"""Nonlegal fixtures verify cloud packaging; no upload, model install or fit."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

from bharat_legal_ai.sft_data import canonical_json, digest, prepare_dataset, record_digest


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("consumer_sft_bundle", REPO / "scripts/package_consumer_sft.py")
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class ConsumerSFTBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data/raw/fixtures").mkdir(parents=True)
        (self.root / "data/processed/fixtures").mkdir(parents=True)
        (self.root / "bharat_legal_ai").mkdir()
        for name in ("sft_data.py", "grounded_protocol.py", "answers.py"):
            shutil.copyfile(REPO / "bharat_legal_ai" / name, self.root / "bharat_legal_ai" / name)
        source = self.root / "data/raw/fixtures/source.pdf"
        source.write_bytes(b"%PDF-UNIT-TEST-NONLEGAL-NOT-A-REAL-INSTRUMENT")
        text = self.root / "data/processed/fixtures/source.txt"
        text.write_text("Nonlegal fixture requests documents before review. This is not law.")
        self.registry = self.root / "data/raw/fixtures/sources.json"
        self.registry.write_text(json.dumps({"schema_version": "consumer_sft_sources_v1", "sources": [{
            "source_id": "fixture_source", "title": "Nonlegal test fixture", "kind": "statute",
            "path": str(source.relative_to(self.root)), "sha256": digest(source.read_bytes()),
            "text_path": str(text.relative_to(self.root)), "text_sha256": digest(text.read_bytes()),
            "url": "https://example.invalid/nonlegal-fixture", "date": "2026-01-01",
            "effective_from": None, "effective_to": None,
            "pages": [{"page_number": 1, "start": 0, "end": len(text.read_text())}]}]}))
        self.records = []
        for letter in "ABC":
            row = {"schema_version": "consumer_sft_v1", "id": "fixture_" + letter,
                   "category": "goods_warranty", "task": "grounded_explanation", "as_of_date": "2026-11-28",
                   "scenario": "NONLEGAL_TEST_SCENARIO_" + letter, "group_ids": ["fixture_case_" + letter],
                   "source_registry_sha256": digest(self.registry.read_bytes()),
                   "origin": {"dataset": "UNIT_TEST_FIXTURES_NOT_LEGAL_TRAINING", "record_id": letter, "original_split": "unknown"},
                   "rights": {"status": "allowed", "basis": "Authored nonlegal unit-test fixture", "reviewer": "UNIT_TEST_ONLY"},
                   "review": {"status": "pending"}, "source_check": {"status": "pending"},
                   "evaluation_history": {"published_test": False, "previously_inspected": False, "used_for_tuning": False},
                   "evidence": [{"source_id": "fixture_source", "source_sha256": digest(source.read_bytes()),
                                 "citation": "S1", "start": 0, "end": len(text.read_text()), "page_number": 1}],
                   "answer": {"status": "draft", "situation": "Nonlegal fixture only.",
                              "observations": [{"source_id": "S1", "quote": "requests documents before review.",
                                                "source_point": "The fixture requests documents.", "comparison": "No legal conclusion follows."}],
                              "not_established": "No legal truth is asserted.", "missing_facts": [], "next_steps": []}}
            self.approve(row)
            self.records.append(row)
        # An unrelated pending record must not be present in the archive.
        self.records.append({"candidate_id": "raw_pending", "rights_status": "unknown", "review_status": "pending",
                             "training_eligible": False, "question": "SECRET_QUARANTINE_MARKER", "answer_candidate": "Not reviewed"})
        self.candidates = self.root / "data/raw/fixtures/candidates.jsonl"
        self.candidates.write_text("".join(canonical_json(row) + "\n" for row in self.records))
        self.export = self.root / "data/processed/export_v1"
        self.policy = {"schema_version": "consumer_sft_split_policy_v1", "seed": "nonlegal-fixture",
                       "fractions": {"train": .7, "dev": .15, "evaluation": .15},
                       "assignments": {"fixture_case_A": "train", "fixture_case_B": "dev", "fixture_case_C": "evaluation"},
                       "minimum_counts": {"train": 1, "dev": 1, "evaluation": 1}}
        prepare_dataset(root=self.root, candidate_paths=[self.candidates], source_registry=self.registry,
                        output=self.export, policy=self.policy)
        self.manifest = self.export / "manifest.json"
        self.output = self.root / "data/processed/cloud/training_v1.zip"

    @staticmethod
    def approve(row):
        for field in ("review", "source_check"):
            row[field] = {"status": "approved", "reviewer": "UNIT_TEST_ONLY", "checked_at": "2026-11-28",
                          "content_sha256": record_digest(row)}

    def manifest_data(self):
        return json.loads(self.manifest.read_text())

    def save_manifest(self, manifest):
        self.manifest.write_text(json.dumps(manifest))

    def replace_export(self, name, rows):
        payload = ("".join(canonical_json(row) + "\n" for row in rows)).encode()
        (self.export / name).write_bytes(payload)
        manifest = self.manifest_data()
        entry = next(item for item in manifest["files"] if item["path"] == name)
        entry.update({"bytes": len(payload), "sha256": digest(payload)})
        split = name.removesuffix(".jsonl")
        if split in manifest["splits"]:
            manifest["splits"][split].update({"sha256": digest(payload), "rows": len(rows)})
            manifest["counts"][split] = len(rows)
        self.save_manifest(manifest)

    def rows(self, split):
        return bundle.parse_rows((self.export / (split + ".jsonl")).read_bytes())

    def run_package(self):
        return bundle.package_dataset(root=self.root, manifest_path=self.manifest, output=self.output)

    def test_ready_bundle_whitelists_only_train_dev_and_minimal_manifest(self):
        report = self.run_package()
        self.assertEqual(report["counts"], {"train": 1, "dev": 1})
        self.assertFalse(report["training_performed"])
        with zipfile.ZipFile(self.output) as archive:
            self.assertEqual(set(archive.namelist()), {"train.jsonl", "dev.jsonl", "bundle_manifest.json"})
            contents = b"\n".join(archive.read(name) for name in archive.namelist())
            self.assertNotIn(b"NONLEGAL_TEST_SCENARIO_C", contents)
            self.assertNotIn(b"SECRET_QUARANTINE_MARKER", contents)
            manifest = json.loads(archive.read("bundle_manifest.json"))
            self.assertEqual(manifest["schema_version"], "consumer_sft_training_bundle_v1")
            self.assertFalse(manifest["checks"]["evaluation_included"])
            self.assertFalse(manifest["checks"]["actual_token_masking_implemented_by_packager"])
            self.assertEqual(manifest["source_export_manifest_sha256"], digest(self.manifest.read_bytes()))

    def test_not_ready_source_is_refused_with_no_output(self):
        manifest = self.manifest_data(); manifest["training_ready"] = False
        self.save_manifest(manifest)
        with self.assertRaises(bundle.DatasetNotReady):
            self.run_package()
        self.assertFalse(self.output.exists())
        with mock.patch.object(bundle, "ROOT", self.root), mock.patch("builtins.print"):
            self.assertEqual(bundle.main(["--manifest", str(self.manifest.relative_to(self.root)),
                                          "--output", str(self.output.relative_to(self.root))]), 2)

    def test_changed_split_hash_is_rejected(self):
        (self.export / "train.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(bundle.BundleError, "checksum"):
            self.run_package()
        self.assertFalse(self.output.exists())

    def test_forged_count_is_rejected_even_with_ready_flag(self):
        manifest = self.manifest_data(); manifest["counts"]["train"] = 2; manifest["splits"]["train"]["rows"] = 2
        self.save_manifest(manifest)
        with self.assertRaisesRegex(bundle.BundleError, "actual rows"):
            self.run_package()

    def test_boolean_split_count_is_not_an_integer_count(self):
        manifest = self.manifest_data(); manifest["counts"]["train"] = True
        self.save_manifest(manifest)
        with self.assertRaisesRegex(bundle.BundleError, "nonnegative integers"):
            self.run_package()

    def test_cross_split_group_leakage_is_rejected_even_after_rehash(self):
        rows = self.rows("dev"); rows[0]["group_ids"] = self.rows("train")[0]["group_ids"]
        self.replace_export("dev.jsonl", rows)
        with self.assertRaisesRegex(bundle.BundleError, "groups overlap"):
            self.run_package()

    def test_final_assistant_index_must_identify_actual_final_turn(self):
        rows = self.rows("train"); rows[0]["trainable_assistant_index"] = 0
        self.replace_export("train.jsonl", rows)
        with self.assertRaisesRegex(bundle.BundleError, "final assistant"):
            self.run_package()

    def test_protocol_contract_is_checked_at_manifest_and_row(self):
        manifest = self.manifest_data(); manifest["response_protocol"] = "unknown"
        self.save_manifest(manifest)
        with self.assertRaisesRegex(bundle.BundleError, "protocol"):
            self.run_package()
        manifest["response_protocol"] = "grounded_json_v4"; self.save_manifest(manifest)
        rows = self.rows("train"); rows[0]["loss_scope"] = "all_messages"
        self.replace_export("train.jsonl", rows)
        with self.assertRaisesRegex(bundle.BundleError, "loss scope"):
            self.run_package()

    def test_rehashed_answer_edit_cannot_reuse_original_review(self):
        rows = self.rows("train")
        answer = json.loads(rows[0]["messages"][-1]["content"])
        answer["observations"][0]["quote"] = "An invented quotation"
        rows[0]["messages"][-1]["content"] = canonical_json(answer)
        self.replace_export("train.jsonl", rows)
        with self.assertRaisesRegex(bundle.BundleError, "currently approved"):
            self.run_package()

    def test_current_raw_approval_is_revalidated_not_only_export_hashes(self):
        self.records[0]["review"]["status"] = "pending"
        payload = "".join(canonical_json(row) + "\n" for row in self.records).encode()
        self.candidates.write_bytes(payload)
        manifest = self.manifest_data()
        manifest["provenance"]["candidates"][0]["sha256"] = digest(payload)
        manifest["input_fingerprint_sha256"] = digest(canonical_json(manifest["provenance"]).encode())
        self.save_manifest(manifest)
        with self.assertRaisesRegex(bundle.BundleError, "currently approved"):
            self.run_package()

    def test_source_inventory_provenance_must_match_actual_registry(self):
        manifest = self.manifest_data()
        manifest["provenance"]["source_files"] = []
        manifest["input_fingerprint_sha256"] = digest(canonical_json(manifest["provenance"]).encode())
        self.save_manifest(manifest)
        with self.assertRaisesRegex(bundle.BundleError, "source inventory"):
            self.run_package()

    def test_unsafe_inventory_path_is_not_followed(self):
        manifest = self.manifest_data(); manifest["files"][0]["path"] = "../outside.jsonl"
        self.save_manifest(manifest)
        with self.assertRaisesRegex(bundle.BundleError, "unsafe"):
            self.run_package()

    def test_input_symlink_and_output_parent_symlink_are_refused(self):
        link = self.root / "data/processed/manifest-link.json"; link.symlink_to(self.manifest)
        with self.assertRaisesRegex(bundle.BundleError, "Symbolic"):
            bundle.package_dataset(root=self.root, manifest_path=link, output=self.output)
        directory_link = self.root / "data/processed/linked"
        directory_link.symlink_to(self.export, target_is_directory=True)
        with self.assertRaisesRegex(bundle.BundleError, "Symbolic"):
            bundle.package_dataset(root=self.root, manifest_path=self.manifest, output=directory_link / "test.zip")

    def test_existing_output_and_outside_destination_are_refused(self):
        self.output.parent.mkdir(); self.output.write_bytes(b"existing checkpoint")
        with self.assertRaisesRegex(bundle.BundleError, "never overwritten"):
            self.run_package()
        self.assertEqual(self.output.read_bytes(), b"existing checkpoint")
        with self.assertRaisesRegex(bundle.BundleError, "outside"):
            bundle.package_dataset(root=self.root, manifest_path=self.manifest, output=self.root / "outside.zip")

    def test_changed_source_text_and_preparation_code_are_refused(self):
        source = self.root / "data/processed/fixtures/source.txt"
        source.write_text("changed source")
        with self.assertRaisesRegex(Exception, "checksum"):
            self.run_package()
        (self.root / "bharat_legal_ai/sft_data.py").write_text("changed code")
        with self.assertRaisesRegex(bundle.BundleError, "checksum"):
            self.run_package()


if __name__ == "__main__":
    unittest.main()
