"""CPU-only tests of stable launcher; no private data or network."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import launch_practical as launch


class StableLauncherTests(unittest.TestCase):
    def test_bundle_pin(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = ("GPT-s1v3.ckpt", "SoVITS-v5dev-r32-075.pth")
            for file in files:
                (root / file).touch()
            manifest = {"git_commit": launch.V1_SHA, "sha256": {f: "test" for f in files}}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(launch.validate_bundle(root), root.resolve())
            manifest["git_commit"] = "0" * 40
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                launch.validate_bundle(root)

    def test_existing_checkout(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(launch, "git", side_effect=[launch.V1_SHA, ""]):
                self.assertEqual(launch.prepare_runtime(td), Path(td).resolve())
            with patch.object(launch, "git", return_value="0" * 40):
                with self.assertRaises(ValueError):
                    launch.prepare_runtime(td)
            with patch.object(launch, "git", side_effect=[launch.V1_SHA, " M tracked.py"]):
                with self.assertRaises(ValueError):
                    launch.prepare_runtime(td)


if __name__ == "__main__":
    unittest.main()
