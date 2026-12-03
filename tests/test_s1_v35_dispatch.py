import subprocess
import sys
import unittest
from tools.kaggle_s1_paired_v33 import study_switches


class V35Dispatch(unittest.TestCase):
    def test_launch_selects_exactly_one_intervention(self):
        self.assertEqual(study_switches("public-ko-paired-v33"), [])
        self.assertEqual(study_switches("public-ko-oracle-gain-v34"), ["--gain-study"])
        self.assertEqual(study_switches("public-ko-reference-speaker-v35"), ["--prompt-study"])
        with self.assertRaisesRegex(ValueError, "profile"):
            study_switches("public-ko-v35-feasibility-recover")

    def test_worker_rejects_both_interventions_before_loading_model(self):
        worker = [sys.executable, "-m", "tools.s1_v33_worker", ".", "unused", "sha"]
        p = subprocess.run(worker + ["--gain-study","--prompt-study"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("not allowed with argument",p.stderr)
