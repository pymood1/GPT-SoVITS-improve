import unittest
from tools.s1_pilot_registry import pilot, validate


class ReadOnlyRoute(unittest.TestCase):
    def test_pinned_route_stays_off_gpu(self):
        parent = "a" * 40
        req = dict(code_sha=parent, profile="public-ko-v37-feasibility-recover",
                   source_kernel="pymood1/gpt-sovits-s1-next-46639424243",
                   expected_result_sha="d77f2f4971c3e72f98707b14cb4aa35416c8382c")
        self.assertEqual(validate(req, parent), (True, True))
        for patch in (dict(expected_result_sha="b"*40), dict(source_kernel="pymood1/gpt-sovits-s1-next-1")):
            with self.assertRaises(ValueError):
                validate(req | patch, parent)
        with self.assertRaises(ValueError):
            pilot(req)
