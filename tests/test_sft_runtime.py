"""Nonlegal fixtures verify bounded portable input loading; no GPU or model fit."""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import unittest
import warnings
import zipfile

from bharat_legal_ai.sft_runtime import (BundleLimits, BundleValidationError,
                                       load_training_bundle)


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runtime_packager_fixture", REPO / "tests/test_sft_bundle.py")
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)


class ConsumerSFTRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.ConsumerSFTBundleTests(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.receipt = self.fixture.run_package()
        self.path = self.fixture.output
        with zipfile.ZipFile(self.path) as archive:
            self.contents = {name: archive.read(name) for name in archive.namelist()}

    def write_archive(self, contents=None, *, extra=None, duplicate=None, mode=None):
        contents = self.contents if contents is None else contents
        with zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in contents.items():
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (mode if mode is not None and name == "train.jsonl" else stat.S_IFREG | 0o600) << 16
                archive.writestr(info, payload)
            if extra:
                archive.writestr(*extra)
            if duplicate:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive.writestr(duplicate, contents[duplicate])

    def manifest(self):
        return json.loads(self.contents["bundle_manifest.json"])

    def edit_manifest(self, edit):
        manifest = self.manifest()
        edit(manifest)
        self.contents["bundle_manifest.json"] = json.dumps(manifest).encode()
        self.write_archive()

    def edit_row(self, split, edit):
        row = json.loads(self.contents[split + ".jsonl"])
        edit(row)
        content = (json.dumps(row) + "\n").encode()
        self.contents[split + ".jsonl"] = content
        manifest = self.manifest()
        manifest["splits"][split]["sha256"] = hashlib.sha256(content).hexdigest()
        self.contents["bundle_manifest.json"] = json.dumps(manifest).encode()
        self.write_archive()

    def test_real_packager_output_loads_without_source_or_evaluation_access(self):
        # Only the ZIP needs to be copied to a GPU runtime.
        loaded = load_training_bundle(self.path, expected_sha256=self.receipt["sha256"])
        self.assertEqual(set(loaded), {"train", "dev", "manifest", "identity"})
        self.assertEqual([row["id"] for row in loaded["train"]], ["fixture_A"])
        self.assertEqual([row["id"] for row in loaded["dev"]], ["fixture_B"])
        self.assertNotIn("fixture_C", json.dumps(loaded))
        self.assertNotIn("SECRET_QUARANTINE_MARKER", json.dumps(loaded))
        identity = loaded["identity"]
        self.assertEqual(identity["bundle_sha256"], self.receipt["sha256"])
        self.assertEqual(identity["splits"]["train"]["bytes"], len(self.contents["train.jsonl"]))
        self.assertEqual(identity["input_fingerprint_sha256"], self.manifest()["input_fingerprint_sha256"])
        self.assertEqual(loaded, load_training_bundle(self.path))

    def test_expected_zip_hash_binds_even_internally_consistent_changes(self):
        self.edit_row("train", lambda row: row.update({"as_of_date": "2026-11-29"}))
        with self.assertRaisesRegex(BundleValidationError, "recorded receipt"):
            load_training_bundle(self.path, expected_sha256=self.receipt["sha256"])

    def test_invalid_expected_hash_is_rejected(self):
        with self.assertRaisesRegex(BundleValidationError, "Expected bundle"):
            load_training_bundle(self.path, expected_sha256="not-a-hash")

    def test_extra_evaluation_pending_and_unsafe_names_are_not_read(self):
        for name in ("evaluation.jsonl", "pending.jsonl", "../train.jsonl", "/absolute", "nested/train.jsonl"):
            with self.subTest(name=name):
                self.write_archive(extra=(name, b"{}"))
                with self.assertRaisesRegex(BundleValidationError, "exactly"):
                    load_training_bundle(self.path)

    def test_duplicate_zip_member_is_refused(self):
        self.write_archive(duplicate="train.jsonl")
        with self.assertRaisesRegex(BundleValidationError, "duplicate"):
            load_training_bundle(self.path)

    def test_symlink_zip_entry_is_refused(self):
        self.write_archive(mode=stat.S_IFLNK | 0o777)
        with self.assertRaisesRegex(BundleValidationError, "regular files"):
            load_training_bundle(self.path)

    def test_hidden_nul_suffix_in_original_zip_filename_is_refused(self):
        renamed = {("train.jsonlZZ" if name == "train.jsonl" else name): payload
                   for name, payload in self.contents.items()}
        self.write_archive(renamed)
        self.path.write_bytes(self.path.read_bytes().replace(b"train.jsonlZZ", b"train.jsonl\0X"))
        with self.assertRaisesRegex(BundleValidationError, "hidden NUL"):
            load_training_bundle(self.path)

    def test_archive_file_symlink_is_refused(self):
        linked = self.path.with_name("linked.zip")
        linked.symlink_to(self.path)
        with self.assertRaisesRegex(BundleValidationError, "symbolic link"):
            load_training_bundle(linked)

    def test_corrupt_archive_is_refused(self):
        self.path.write_bytes(b"NOT-A-ZIP")
        with self.assertRaisesRegex(BundleValidationError, "training ZIP"):
            load_training_bundle(self.path)

    def test_archive_manifest_member_and_total_bounds_are_enforced(self):
        cases = [replace(BundleLimits(), max_archive_bytes=1),
                 replace(BundleLimits(), max_manifest_bytes=1),
                 replace(BundleLimits(), max_entry_bytes=1),
                 replace(BundleLimits(), max_total_uncompressed_bytes=1)]
        for limits in cases:
            with self.subTest(limits=limits), self.assertRaisesRegex(BundleValidationError, "bound"):
                load_training_bundle(self.path, limits=limits)

    def test_row_byte_and_message_bounds_are_enforced(self):
        with self.assertRaisesRegex(BundleValidationError, "JSONL row"):
            load_training_bundle(self.path, limits=replace(BundleLimits(), max_row_bytes=10))
        with self.assertRaisesRegex(BundleValidationError, "message count"):
            load_training_bundle(self.path, limits=replace(BundleLimits(), max_messages=1))
        with self.assertRaises(BundleValidationError):
            BundleLimits(max_rows_per_split=True)

    def test_missing_provenance_hash_and_false_ready_are_refused(self):
        original = dict(self.contents)
        for mutate in (lambda m: m.pop("protocol_sha256"),
                       lambda m: m.update({"input_fingerprint_sha256": "?" * 64}),
                       lambda m: m.update({"training_ready": False}),
                       lambda m: m["checks"].update({"evaluation_included": True})):
            self.contents = dict(original)
            self.edit_manifest(mutate)
            with self.assertRaisesRegex(BundleValidationError, "manifest"):
                load_training_bundle(self.path)

    def test_manifest_duplicate_keys_and_nonfinite_numbers_are_refused(self):
        original = dict(self.contents)
        for malformed in (b'{"training_ready":true,"training_ready":false}',
                          b'{"number":NaN}', b'{"number":1e99999}', b'{"text":"\\ud800"}',
                          b'{"number":' + b'9' * 5000 + b'}'):
            self.contents = {**original, "bundle_manifest.json": malformed}
            self.write_archive()
            with self.assertRaises(BundleValidationError):
                load_training_bundle(self.path)

    def test_split_checksums_counts_and_paths_are_checked(self):
        original = dict(self.contents)
        for mutate in (lambda m: m["splits"]["train"].update({"sha256": "0" * 64}),
                       lambda m: m["splits"]["train"].update({"rows": 2}),
                       lambda m: m["splits"]["train"].update({"rows": True}),
                       lambda m: m["splits"]["train"].update({"path": "evaluation.jsonl"}),
                       lambda m: m["splits"].update({"evaluation": {}})):
            self.contents = dict(original)
            self.edit_manifest(mutate)
            with self.assertRaisesRegex(BundleValidationError, "split|train and dev"):
                load_training_bundle(self.path)

    def test_rehashed_train_dev_group_overlap_is_refused(self):
        self.edit_row("dev", lambda row: row.update({"group_ids": ["fixture_case_A"]}))
        with self.assertRaisesRegex(BundleValidationError, "groups overlap"):
            load_training_bundle(self.path)

    def test_rehashed_duplicate_id_is_refused(self):
        self.edit_row("dev", lambda row: row.update({"id": "fixture_A"}))
        with self.assertRaisesRegex(BundleValidationError, "identifiers must be unique"):
            load_training_bundle(self.path)

    def test_rehashed_duplicate_question_across_groups_is_refused(self):
        def change(row):
            prompt = json.loads(row["messages"][-2]["content"])
            prompt["scenario"] = "  nonlegal_test_scenario_a  "
            row["messages"][-2]["content"] = json.dumps(prompt)
        self.edit_row("dev", change)
        with self.assertRaisesRegex(BundleValidationError, "questions overlap"):
            load_training_bundle(self.path)

    def test_loss_target_index_and_malformed_roles_are_refused(self):
        original = dict(self.contents)
        for mutate in (lambda r: r.update({"loss_scope": "all_messages"}),
                       lambda r: r.update({"trainable_assistant_index": 0}),
                       lambda r: r["messages"][0].update({"role": "user"}),
                       lambda r: r.update({"category": []})):
            self.contents = dict(original)
            self.edit_row("train", mutate)
            with self.assertRaises(BundleValidationError):
                load_training_bundle(self.path)

    def test_unmatched_quote_is_refused_after_rehash(self):
        def change(row):
            target = json.loads(row["messages"][-1]["content"])
            target["observations"][0]["quote"] = "An invented source quotation"
            row["messages"][-1]["content"] = json.dumps(target)
        self.edit_row("train", change)
        with self.assertRaisesRegex(BundleValidationError, "unmatched literal quotation"):
            load_training_bundle(self.path)

    def test_source_list_and_prompt_metadata_must_agree(self):
        self.edit_row("train", lambda row: row.update({"source_ids": ["different_source"]}))
        with self.assertRaisesRegex(BundleValidationError, "source metadata"):
            load_training_bundle(self.path)

    def test_original_test_dev_build_and_inspected_kettle_are_not_train(self):
        original = dict(self.contents)
        for mutate in (lambda r: r["origin"].update({"original_split": "test"}),
                       lambda r: r["origin"].update({"original_split": "dev"}),
                       lambda r: r["origin"].update({"dataset": "InRhetoricalRoles"}),
                       lambda r: r.update({"id": "inspected_kettle_case"})):
            self.contents = dict(original)
            self.edit_row("train", mutate)
            with self.assertRaises(BundleValidationError):
                load_training_bundle(self.path)

    def test_multiturn_keeps_final_target_index_without_supervising_history(self):
        def change(row):
            row["messages"][1:1] = [{"role": "user", "content": "Earlier nonlegal question"},
                                      {"role": "assistant", "content": "Earlier answer not a supervised target"}]
            row["trainable_assistant_index"] = 4
        self.edit_row("train", change)
        result = load_training_bundle(self.path)
        self.assertEqual(result["train"][0]["trainable_assistant_index"], 4)
        self.assertEqual(result["train"][0]["loss_scope"], "final_assistant_only")


if __name__ == "__main__":
    unittest.main()
