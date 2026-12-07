import unittest
from unittest.mock import patch
from tools.s1_pilot_registry import pilot, validate

class CpuRoute(unittest.TestCase):
    def test_v35_cannot_launch_gpu(self):
        req = dict(profile="public-ko-v35-feasibility-recover", code_sha="a"*40,
                   source_kernel="pymood1/gpt-sovits-s1-next-46639424243",
                   expected_result_sha="d77f2f4971c3e72f98707b14cb4aa35416c8382c")
        with patch("tools.s1_pilot_registry.load", return_value={}):
            self.assertEqual(validate(req, "a"*40), (True, True))
            with self.assertRaisesRegex(ValueError, "Read-only"):
                pilot(req)
            for invalid in (dict(req, expected_result_sha="b"*40),dict(req, source_kernel="pymood1/gpt-sovits-s1-next-1")):
                with self.assertRaises(ValueError):
                    validate(invalid, "a"*40)
