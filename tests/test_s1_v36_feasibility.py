import json
import unittest
from tools.s1_v36_feasibility import public_report
from test_s1_v36_reciprocal import rows


class FreshPanel(unittest.TestCase):
    def test_aggregate_hides_roster_and_counts_only_fresh_pairs(self):
        old=[{"speaker_id":"s0","text":"검증 대상 1"}]
        actual=public_report(rows(), old, set())
        self.assertEqual(actual["reciprocal_units"],7)
        self.assertEqual(actual["target_count"],14)
        self.assertEqual(actual["excluded_audit_speakers"],1)
        self.assertFalse(actual["enough_for_pilot"])
        self.assertFalse(actual["synthesis_performed"])
        self.assertNotIn("target-0",json.dumps(actual))
        self.assertNotIn("pairs",actual)
        self.assertTrue(public_report(rows(), [], set())["enough_for_pilot"])
