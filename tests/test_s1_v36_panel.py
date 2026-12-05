import unittest
from tools.s1_v33_waveforms import _locked_cases
from tools.s1_v36_feasibility import observed_lock
from tools.s1_v36_panel import materialized_panel, unit_map
from test_s1_v36_reciprocal import rows


class RenderingPanel(unittest.TestCase):
    def test_has_16_targets_with_pairing_and_fixed_seeds(self):
        observed = rows()
        lock = observed_lock(observed, [], set())
        p=materialized_panel(observed,lock,expected_pair=lock["pair_manifest_sha256"])
        cases=_locked_cases(p)
        self.assertEqual(len(cases),16)
        units=unit_map(p)
        self.assertEqual(len(units),8)
        for key,(a,b) in zip(units,zip(cases[::2],cases[1::2])):
            self.assertEqual(units[key],[a["case_id"], b["case_id"]])
            self.assertEqual(a["same_prompt"]["id"],b["cross_prompt"]["id"])
            self.assertEqual(b["same_prompt"]["id"],a["cross_prompt"]["id"])
            self.assertEqual(a["target"]["speaker_id"],a["same_prompt"]["speaker_id"])
            self.assertEqual(b["target"]["speaker_id"],b["same_prompt"]["speaker_id"])
        self.assertEqual(p,materialized_panel(observed[::-1],lock,
                                             expected_pair=lock["pair_manifest_sha256"]))

    def test_rejects_substituted_pair_before_synthesis(self):
        observed = rows()
        lock = observed_lock(observed,[],set())
        with self.assertRaisesRegex(ValueError,"CPU preflight"):
            materialized_panel(observed,lock)
        pinned=lock["pair_manifest_sha256"]
        lock["pairs"][0]["cases"][0]["same_prompt_id"]="bogus"
        with self.assertRaisesRegex(ValueError,"CPU preflight"):
            materialized_panel(observed,lock,expected_pair=pinned)

    def test_scorer_waveform_materialization_covers_all_48_arms(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from tools.s1_v33_waveforms import materialize, scoring_rows
        from tools.s1_v35_panel import ARMS
        v=rows()
        lock=observed_lock(v,[],set())
        panel=materialized_panel(v,lock,expected_pair=lock["pair_manifest_sha256"])
        wave=np.ones(2000,dtype=np.float32)*.1
        with tempfile.TemporaryDirectory() as d:
            req,m=materialize(panel,lambda row:(wave,16000),
                lambda case:{a:(wave,16000) for a in ARMS[1:]},
                Path(d)/"waves",arms=ARMS)
            self.assertEqual(len(req["samples"]),48)
            self.assertEqual(len(req["references"]),16)
            self.assertEqual(len(m),48)
            self.assertTrue(all(Path(row["path"]).is_file() for row in req["samples"]))
            scores=[dict(row,char_errors=0,char_count=12) for row in req["samples"]]
            public=scoring_rows(panel,scores,arms=ARMS)
            self.assertEqual(len(public),48)
            self.assertNotIn("path",public[0])
