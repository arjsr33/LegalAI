"""Pinned candidate isolation and loopback-only CPU launch configuration."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("setup_llm", Path(__file__).resolve().parents[1] / "scripts/setup_llm.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class PinnedLlmSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        configs = copy.deepcopy(setup.MODEL_CONFIGS)
        for config in configs.values():
            config["bytes"] = 1
        patches = [patch.object(setup, "ROOT", root),
                   patch.object(setup, "DEST", root / "models/generative"),
                   patch.object(setup, "RUNTIME", root / "runtime"),
                   patch.object(setup, "MODEL_CONFIGS", configs)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        setup.RUNTIME.mkdir()
        (setup.RUNTIME / "llama-server").write_bytes(b"x")
        for key in configs:
            model = setup.model_config(key)["path"]
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(b"x")

    def test_default_stays_2b_and_candidate_uses_distinct_storage(self):
        command = setup.server_command()
        self.assertEqual(command[command.index("--alias") + 1], "qwen3.5-2b-local")
        self.assertEqual(command[command.index("--ctx-size") + 1], "6144")
        self.assertNotEqual(setup.model_config("2b")["directory"], setup.model_config("4b")["directory"])

    def test_candidate_stays_on_loopback_with_bounded_cpu_and_memory_settings(self):
        command = setup.server_command(port=8082, model_key="4b")
        values = {flag: command[command.index(flag) + 1] for flag in
                  ("--host", "--port", "--alias", "--ctx-size", "--ubatch-size", "--gpu-layers", "--parallel")}
        self.assertEqual(values, {"--host": "127.0.0.1", "--port": "8082",
                                 "--alias": "qwen3.5-4b-candidate", "--ctx-size": "4096",
                                 "--ubatch-size": "64", "--gpu-layers": "0", "--parallel": "1"})
        for arguments in ({"port": 80}, {"context": 100000}, {"threads": 64}, {"ubatch": 16384}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                setup.server_command(**arguments)

    def test_existing_matching_manifest_keeps_provenance_timestamp_and_bytes(self):
        config = setup.model_config()
        manifest = {"installed_at_utc": "original timestamp", "source_model": config["source_model"],
                    "model_repo": config["repo"], "revision": config["revision"],
                    "sha256": config["sha256"], "bytes": config["bytes"]}
        path = config["directory"] / "source_manifest.json"
        setup.save_json(path, manifest)
        before = path.read_bytes()
        with patch.object(setup, "download"), patch.object(setup.subprocess, "run", return_value=SimpleNamespace(stdout="pinned runtime", stderr="")):
            setup.install()
        self.assertEqual(path.read_bytes(), before)

    def test_benchmark_never_overwrites_saved_measurement(self):
        report = setup.DEST / "cpu_benchmark.json"
        setup.save_json(report, {"original": True})
        with self.assertRaisesRegex(ValueError, "already exists"):
            setup.benchmark(report_path=report)
        self.assertEqual(json.loads(report.read_text()), {"original": True})

    def test_corrupt_existing_download_is_preserved_for_inspection(self):
        path = setup.DEST / "suspect.gguf"
        path.write_bytes(b"wrong bytes")
        with self.assertRaisesRegex(ValueError, "differs from its published checksum"):
            setup.download("https://example.invalid/unused", path, "0" * 64, 1)
        self.assertEqual(path.read_bytes(), b"wrong bytes")


if __name__ == "__main__":
    unittest.main()
