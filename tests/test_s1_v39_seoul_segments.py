import unittest
from tools.s1_v39_seoul_segments import bounded_plan, to_slice


def fake(age=26):
    r=[]
    for p in range(1,7):
        for j,d in enumerate([.9,1.2,2.5,3.3,3.5,4.1]):
            r.append(dict(speaker="s11",part=p,start=str(j*10),stop=str(j*10+d),
                          seconds=d,norm=f"phrase{p}-{j}",source=f"s11m{age}m{p}"))
    return r


class Windows(unittest.TestCase):
    def test_bounded_separate_roles_and_stable_hashes(self):
        rows=fake()
        result=bounded_plan(rows)
        self.assertEqual(result,bounded_plan(reversed(rows)))
        self.assertEqual(len(result),24)
        self.assertEqual(len({r["id"] for r in result}),24)
        for part in range(1,7):
            a=[x for x in result if x["part"]==part]
            self.assertEqual([x["pool_role"] for x in a],["reference","reference","target","target"])
            self.assertEqual(len({x["norm"] for x in a}),4)

    def test_minor_and_out_of_bounds_never_selected(self):
        with self.assertRaises(ValueError):
            bounded_plan(fake(16))
        with self.assertRaises(ValueError):
            to_slice("0","1.01",16000,16000)
        self.assertEqual(to_slice("1.0","4.25",16000,70000),(16000,68000))

    def test_locked_panel_requires_8_and_excludes_prior_pcm(self):
        from tools.s1_v39_seoul_segments import choose_pairs, key
        xs=[]
        for i in range(8):
            sp=f"s{i:02}"
            t=dict(id=f"{sp}-t",speaker_id=sp, pool_role="target", part=1,
                   pcm_sha256=f"p{i}t",norm=f"t{i}",decoded_seconds=2.,phone_ids=(1,2,3))
            ref=sorted([f"{sp}-a",f"{sp}-b"],key=lambda j:key("baseline",t["id"],j))
            xs.extend([t,dict(t,id=ref[0],pool_role="reference",part=2,decoded_seconds=3.2,
                               pcm_sha256=f"p{i}b",norm=f"b{i}",phone_ids=(7,8,9)),
                         dict(t,id=ref[1],pool_role="reference",part=3,decoded_seconds=3.25,
                              pcm_sha256=f"p{i}h",norm=f"h{i}")])
        a=choose_pairs(xs)
        self.assertEqual(a,choose_pairs(reversed(xs)))
        self.assertTrue(a["eligible"])
        self.assertFalse(choose_pairs(xs,forbidden_pcm={"p0h"})["eligible"])
        self.assertFalse(choose_pairs(xs,forbidden_norm={"b0"})["eligible"])
