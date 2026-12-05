import unittest

from tools.s1_pilot_registry import validate,pilot
from tools.s1_v39_seoul_feasibility import guard_inputs, verify_catalog_from_candidates


class ReadOnly(unittest.TestCase):
    def test_private_route_irrevocably_skips_gpu(self):
        req=dict(code_sha="a"*40, profile="public-ko-v39-seoul-feasibility-recover",
                 source_kernel="pymood1/gpt-sovits-s1-next-46639424243",
                 expected_result_sha="d77f2f4971c3e72f98707b14cb4aa35416c8382c")
        self.assertEqual(validate(req,"a"*40),(True,True))
        with self.assertRaises(ValueError):
            pilot(req)
        with self.assertRaises(ValueError):
            validate(req | {"expected_result_sha":"b"*40},"a"*40)

    def test_guard_requires_complete_older_audit_and_canonicalizes(self):
        rows=lambda n: [dict(id=str(i),speaker_id=str(i%17),text="한 글",
                            pcm_sha256=f"{i:064x}") for i in range(n)]
        old=[f"{500+i:064x}" for i in range(357)]
        t,pcm=guard_inputs({"가 나 다"},rows(260),rows(97),rows(329),old)
        self.assertEqual(t,{"가나다","한글"})
        self.assertEqual(len(pcm),686)
        with self.assertRaises(ValueError):
            guard_inputs({"가나다"},rows(260),rows(17),rows(329),old)

    def test_matching_older_clip_cannot_enter_panel_without_source(self):
        with self.assertRaises(ValueError):
            verify_catalog_from_candidates([{"source":"s11m20m1"}],{})
        self.assertEqual(verify_catalog_from_candidates([{"source":"s11m20m1"}],{"s11m20m1":object()}),
                         {"s11m20m1"})
