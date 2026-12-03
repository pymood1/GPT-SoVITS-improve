import unittest
from tools.s1_prompt_match import plan_pairs
from tools.s1_v33_panel import freeze_panel
from tools.s1_v33_waveforms import _locked_cases
from tools.s1_v35_panel import freeze_prompt_panel
from test_s1_v35_feasibility import mock_rows


class LockedComparison(unittest.TestCase):
    def test_parent_and_matched_pairs_are_both_pinned(self):
        cal, aud = mock_rows(16)
        parent = freeze_panel(cal, aud)
        plan = plan_pairs([c["target"] for c in parent["cases"]], aud, cal)
        good = dict(expected_parent=parent["manifest_sha256"],
                    expected_pair=plan["pair_manifest_sha256"], expected_count=16)
        out = freeze_prompt_panel(cal, aud, **good)
        cases = _locked_cases(out)
        self.assertEqual(len(cases),16)
        for a,b in zip(parent["cases"],cases):
            self.assertEqual((a["target"],a["case_id"],a["render_seed"]),
                             (b["target"],b["case_id"],b["render_seed"]))
            self.assertEqual(b["same_prompt"]["speaker_id"],b["target"]["speaker_id"])
            self.assertNotEqual(b["cross_prompt"]["speaker_id"],b["target"]["speaker_id"])
            self.assertNotEqual(b["target"]["text"],b["same_prompt"]["text"])
        self.assertEqual(out, freeze_prompt_panel(cal[::-1],aud[::-1],**good))
        with self.assertRaisesRegex(ValueError,"pair manifest"):
            freeze_prompt_panel(cal,aud,**dict(good,expected_pair="bad"))
        with self.assertRaisesRegex(ValueError,"locked V33"):
            freeze_prompt_panel(cal,aud)

    def test_smaller_subset_keeps_original_case_ids(self):
        cal, aud = mock_rows(16)
        parent=freeze_panel(cal,aud)
        drop={c["case_id"] for c in parent["cases"][::3]}
        drop_speakers={c["target"]["speaker_id"] for c in parent["cases"] if c["case_id"] in drop}
        for a in aud:
            if a["speaker_id"] in drop_speakers:
                a["decoded_seconds"]=2.0
        plan=plan_pairs([c["target"] for c in parent["cases"]],aud,cal)
        p=freeze_prompt_panel(cal,aud,expected_parent=parent["manifest_sha256"],
                              expected_pair=plan["pair_manifest_sha256"],expected_count=10)
        self.assertEqual({c["case_id"] for c in _locked_cases(p)},
                         {c["case_id"] for c in parent["cases"]}-drop)


class RendererInputs(unittest.TestCase):
    def test_variation_is_reference_only(self):
        from tools.s1_v35_renderer import fixed_target_pairs
        rows = {k: {"id": k} for k in ("target","same","cross")}
        case=dict(target=rows["target"],same_prompt=rows["same"],cross_prompt=rows["cross"],render_seed=77)
        events=[]
        def fetch(row):
            return row["id"]+".wav", "phones:"+row["id"], "unused-bert"
        def extract(path):
            events.append(("extract",path))
            return "fixed semantic tokens"
        def render(ref, ids, phones, seed):
            events.append(("render",ref[:2],ids,phones,seed))
            return ref[0]
        self.assertEqual(fixed_target_pairs(case,fetch,extract,render),
                         {"oracle":"cross.wav","oracle_same_speaker":"same.wav"})
        self.assertEqual(events, [
            ("extract","target.wav"),
            ("render",("cross.wav","phones:cross"),"fixed semantic tokens","phones:target",77),
            ("render",("same.wav","phones:same"),"fixed semantic tokens","phones:target",77),
        ])
        with self.assertRaisesRegex(ValueError,"distinct"):
            fixed_target_pairs(dict(case,same_prompt=rows["target"]),fetch,extract,render)
