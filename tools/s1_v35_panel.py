"""Lock the V35 conditioning comparison to the exact CPU-preflight pair set."""
from collections import Counter
from hashlib import sha256

from tools.s1_v33_panel import _encode
from tools.s1_v34_gain import V33_MANIFEST
from tools.s1_v35_feasibility import locked_plan

V35_PAIR_MANIFEST = "77f3cf9c9c57f159660b5a7146166f43666ab4c621e143d0040b46b971b61015"
V35_CASES = 10
ARMS = ("raw", "oracle", "oracle_same_speaker")


def freeze_prompt_panel(cal, aud, *, expected_parent=V33_MANIFEST,
                        expected_pair=V35_PAIR_MANIFEST, expected_count=V35_CASES):
    parent, plan, cal = locked_plan(cal, aud, expected_digest=expected_parent)
    if (plan["pair_manifest_sha256"] != expected_pair or not plan["enough_for_pilot"]
            or len(plan["pairs"]) != expected_count):
        raise ValueError("V35 pair manifest did not match CPU preflight")
    by_target = {p["target_id"]: p for p in plan["pairs"]}
    by_cal = {r["id"]: r for r in cal}
    by_aud = {r["id"]: r for r in aud}
    fields = ("id", "speaker_id", "text", "phone_count")
    def record(r):
        return {key: r[key] for key in fields}
    cases = []
    for c in parent["cases"]:
        p = by_target.get(c["target"]["id"])
        if p is None:
            continue
        c = {k: v for k, v in c.items() if k != "prompt"}
        c.update(same_prompt=record(by_aud[p["same_id"]]),
                 cross_prompt=record(by_cal[p["cross_id"]]))
        cases.append(c)
    if len(cases) != expected_count:
        raise ValueError("V35 matched cases did not align to target roster")
    report = dict(parent_manifest_sha256=expected_parent,
                  pair_manifest_sha256=expected_pair,
                  cases=cases, seed=parent["seed"], limit=expected_count,
                  phone_bands=dict(Counter(c["phone_band"] for c in cases)),
                  exclusions=plan["omissions"])
    report["manifest_sha256"] = sha256(_encode(report)).hexdigest()
    return report
