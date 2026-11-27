"""Frozen experiments must reject drift before loading any test examples."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


PROJECT = Path(__file__).resolve().parents[1]


class ReachedTestBoundary(RuntimeError):
    """Stop a valid fixture at the dataset-loading boundary, without reading data."""


class ExperimentSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        specification = importlib.util.spec_from_file_location(
            "iteration_safety_under_test", PROJECT / "scripts/train_iterations.py"
        )
        cls.harness = importlib.util.module_from_spec(specification)
        # Import only definitions. Restore import paths and thread settings after
        # the script adds its project root and initializes numerical libraries.
        with mock.patch.object(sys, "path", [str(PROJECT / "scripts"), str(PROJECT), *sys.path]):
            with mock.patch.dict(os.environ, {}, clear=False):
                specification.loader.exec_module(cls.harness)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = self.root / "reports/role_v2"
        self.prepared = self.root / "data/processed/build"
        self.plan = self.root / "experiments/role_v2_plan.json"
        self.artifact = self.root / "models/role_v2/role_classifier.joblib"
        self.code = [self.root / name for name in (
            "scripts/train_iterations.py", "bharat_legal_ai/features.py",
            "bharat_legal_ai/model.py", "bharat_legal_ai/sequence.py",
        )]
        self.reports.mkdir(parents=True)
        self.prepared.mkdir(parents=True)
        self.plan.parent.mkdir(parents=True)
        self.artifact.parent.mkdir(parents=True)
        self.plan.write_text('{"bounded_experiment": true}\n')
        self.artifact.write_bytes(b"fixture model bytes; never deserialized")
        for path in self.code:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fixture code retained at selection time\n")
        sources = {split: self.harness.sha(f"fixture {split}".encode())
                   for split in ("train", "dev", "test")}
        self.preparation = {"source_sha256": sources}
        self.write_json(self.prepared / "preparation_report.json", self.preparation)
        selection = {
            "plan_sha256": self.harness.sha(self.plan.read_bytes()),
            "code_sha256": {str(path.relative_to(self.root)): self.harness.sha(path.read_bytes())
                            for path in self.code},
            "source_sha256": sources,
            "model_path": str(self.artifact.relative_to(self.root)),
            "model_sha256": self.harness.sha(self.artifact.read_bytes()),
        }
        self.write_json(self.reports / "selection.json", selection)
        patcher = mock.patch.multiple(
            self.harness, ROOT=self.root, REPORTS=self.reports,
            PREPARED=self.prepared, PLAN=self.plan,
            MODELS=self.artifact.parent, CACHE=self.root / "data/processed/role_v2",
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")

    def assert_blocked_before_test_read(self, message):
        with mock.patch.object(self.harness, "inputs") as inputs:
            with mock.patch.object(self.harness.joblib, "load") as load_model:
                with self.assertRaisesRegex(ValueError, message):
                    self.harness.exploratory_test()
                inputs.assert_not_called()
                load_model.assert_not_called()
        self.assertFalse((self.reports / "exploratory_test_results.json").exists())

    def test_unchanged_fixture_reaches_only_mocked_test_boundary(self):
        with mock.patch.object(self.harness, "inputs", side_effect=ReachedTestBoundary) as inputs:
            with mock.patch.object(self.harness.joblib, "load") as load_model:
                with self.assertRaises(ReachedTestBoundary):
                    self.harness.exploratory_test()
                inputs.assert_called_once_with("test")
                load_model.assert_not_called()
        self.assertFalse((self.reports / "exploratory_test_results.json").exists())

    def test_changed_plan_is_rejected_before_test_read(self):
        self.plan.write_text('{"bounded_experiment": false}\n')
        self.assert_blocked_before_test_read("Frozen experiment plan changed")

    def test_each_changed_code_component_is_rejected_before_test_read(self):
        for path in self.code:
            with self.subTest(component=str(path.relative_to(self.root))):
                original = path.read_bytes()
                path.write_bytes(original + b"# changed after selection\n")
                try:
                    self.assert_blocked_before_test_read("Frozen inference or experiment code changed")
                finally:
                    path.write_bytes(original)

    def test_changed_source_provenance_is_rejected_before_test_read(self):
        changed = {"source_sha256": dict(self.preparation["source_sha256"])}
        changed["source_sha256"]["test"] = self.harness.sha(b"changed test fixture")
        self.write_json(self.prepared / "preparation_report.json", changed)
        self.assert_blocked_before_test_read("Frozen raw data provenance changed")

    def test_changed_model_is_rejected_before_test_read(self):
        self.artifact.write_bytes(b"different fixture model bytes")
        self.assert_blocked_before_test_read("Frozen selected model changed")

    def test_existing_exploratory_report_cannot_be_overwritten(self):
        output = self.reports / "exploratory_test_results.json"
        original = b'{"fixture": "existing completed comparison"}\n'
        output.write_bytes(original)
        with mock.patch.object(self.harness, "inputs") as inputs:
            with mock.patch.object(self.harness.joblib, "load") as load_model:
                with self.assertRaisesRegex(ValueError, "already recorded"):
                    self.harness.exploratory_test()
                inputs.assert_not_called()
                load_model.assert_not_called()
        self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
