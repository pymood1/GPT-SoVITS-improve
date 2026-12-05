import unittest
from unittest.mock import patch
from tools.s1_pilot_registry import pilot, validate


class Route(unittest.TestCase):
    def test_v36_uses_pinned_read_only_recovery(self):
        req=dict(code_sha="a"*40, profile="public-ko-v36-feasibility-recover",
                 source_kernel="pymood1/gpt-sovits-s1-next-46639424243",
                 expected_result_sha="d77f2f4971c3e72f98707b14cb4aa35416c8382c")
        with patch("tools.s1_pilot_registry.load",return_value={}):
            self.assertEqual(validate(req,"a"*40),(True,True))
            with self.assertRaisesRegex(ValueError,"Read-only"):
                pilot(req)
            with self.assertRaises(ValueError):
                validate(dict(req,expected_result_sha="b"*40),"a"*40)
