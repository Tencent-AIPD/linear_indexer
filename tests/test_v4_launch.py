# SPDX-License-Identifier: Apache-2.0
"""Exercise service launchers without starting a model or using a GPU."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        stub = self.dir / "python"
        stub.write_text('#!/bin/sh\necho "$DSV4_TWOSTAGE $*"\n')
        stub.chmod(0o755)
        self.env = dict(PATH=f"{self.dir}:{os.environ['PATH']}", LOG_DIR=tmp.name,
                        MODEL="model's path", RESULT_DIR=tmp.name)

    def run_script(self, script, **env):
        return subprocess.run(["bash", ROOT / "scripts" / script], cwd=self.dir,
                              env={**self.env, **env}, capture_output=True, text=True,
                              timeout=15)

    def launch(self, mode, **env):
        result = self.run_script(f"serve_{mode}.sh", **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads(next(self.dir.glob("*.manifest.json")).read_text())
        self.assertIn("--served-model-name " + manifest["served_model_name"], result.stdout)
        self.assertIn("--no-enable-prefix-caching", result.stdout)
        return manifest

    def test_uniform(self):
        m = self.launch("linear", DSV4_TWOSTAGE_DEFAULT_B="512")
        self.assertEqual((m["arm_id"], m["effective_B"]), ("B512", 512))
        self.assertNotIn("budget_json", m)

    def test_default(self):
        self.assertEqual(self.launch("linear")["effective_B"], 2048)

    def test_exact_ignores_linear_config(self):
        m = self.launch("exact", DSV4_TWOSTAGE_BUDGET_JSON="missing.json")
        self.assertEqual(m["arm_id"], "exact")
        self.assertEqual(m["dsv4_env"]["DSV4_TWOSTAGE"], "0")

    def test_mixed(self):
        path = self.dir / "mixed layers.json"
        path.write_text('{"default":512,"per_layer":{"2":1024,"4":2048}}')
        m = self.launch("linear", DSV4_TWOSTAGE_BUDGET_JSON=str(path))
        self.assertTrue(m["arm_id"].startswith("mixed-"))
        self.assertIsNone(m["effective_B"])
        self.assertEqual(m["default_B"], 512)
        self.assertEqual(m["per_layer"], {"2": 1024, "4": 2048})

    def test_invalid_sweep_fails_before_baseline(self):
        for budgets in ("512 4096", "512 512"):
            result = self.run_script("run_ttft.sh", BUDGETS=budgets)
            self.assertIn("Unsupported or duplicate budget", result.stderr)
            self.assertNotEqual(result.returncode, 0)
